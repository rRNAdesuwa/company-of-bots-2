// coh2_frame_bridge.cpp
//
// 功能：
//   1) 在 D3D9/D3D11 Present 之前截取后备缓冲，写入命名共享内存；
//   2) 可选抑制 Present（headless 训练）；
//   3) hook QPC/GetTickCount/Sleep 实现离线对局加速；
//   4) 命名管道接收 Python 控制命令。
//
// 合规：仅用于你自己拥有的 COH2 离线自建房间研究训练。
// 不要注入多人匹配/排行榜，不要用于绕过 Steam 许可验证。

#include "hook_util.h"
#include "player_frame_history.h"
#ifdef COH2AILAB_PLAYER_UI_TRACE
#include "player_ui_trace.h"
#endif
#include "session_bootstrap.h"
#ifdef COH2_FASTSIM_ENABLE
#include "fastsim_burst.h"
#endif

#ifdef COH2AILAB_COMMAND_CAPTURE
#include "command_capture.h"
#endif

#include <windows.h>
#include <share.h>
#include <d3d9.h>
#include <d3d11.h>
#include <d3d11_1.h>
#include <dxgi.h>
#include <dxgi1_2.h>
#include <mmsystem.h>
#include <algorithm>
#include <atomic>
#include <deque>
#include <string>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <mutex>
#include <unordered_map>

#pragma comment(lib, "d3d9.lib")
#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "winmm.lib")

using namespace coh2hook;

#ifdef COH2AILAB_FAULT_TRACE
void InstallRuntimeFaultTrace(void (*logger)(const char*, ...));
#endif

#ifndef COH2AILAB_CONTROL_PIPE_PREFIX
#define COH2AILAB_CONTROL_PIPE_PREFIX "COH2AILAB_CTL_"
#endif

namespace {

// ---------------------------------------------------------------------------
// 全局控制
// ---------------------------------------------------------------------------
std::atomic<bool> g_running{true};
// Training is telemetry-only by default.  Frame capture is opt-in and its
// shared-memory buffer is allocated lazily only when a client explicitly asks
// for pixels.
std::atomic<bool> g_captureEnabled{false};
std::atomic<bool> g_suppressPresent{false};
std::atomic<bool> g_disableRendering{false};
std::atomic<bool> g_frameMappingCreated{false};
// Rendering-free training does not need a 60 Hz presentation loop.  The
// verified retail-network default keeps the virtual clock at 1x; the 30 Hz
// real-time cadence still cuts residual driver/compositor churn.
constexpr DWORD kHeadlessPresentPaceMs = 33;
uint32_t g_frameSlotBytes = kDefaultFrameBytes;
SRWLOCK g_timeLock = SRWLOCK_INIT;
char g_logPath[4096] = {};

void DebugLog(const char* fmt, ...) {
    if (g_logPath[0] == '\0') return;
    // session_backend takes a byte offset then slices universal-newline text.
    // Keep LF on disk so each earlier line does not hide one more byte of the
    // next bootstrap result on Windows.
    // The control and simulation threads can append at the same offset on Windows.
    // Serialize complete records, including the close that flushes the stream.
    static std::mutex logMutex;
    std::lock_guard<std::mutex> lock(logMutex);
    FILE* f = _fsopen(g_logPath, "ab", _SH_DENYNO);
    if (!f) return;
    fprintf(f, "[%llu] ", static_cast<unsigned long long>(GetTickCount64()));
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fprintf(f, "\n");
    fclose(f);
}

// ---------------------------------------------------------------------------
// 速度 hook 状态
// ---------------------------------------------------------------------------
using QpcFn = BOOL(WINAPI*)(LARGE_INTEGER*);
using Tick64Fn = ULONGLONG(WINAPI*)();
using TickFn = DWORD(WINAPI*)();
using TimeGetTimeFn = DWORD(WINAPI*)();
using SleepFn = void(WINAPI*)(DWORD);

QpcFn g_origQpc = &QueryPerformanceCounter;
Tick64Fn g_origTick64 = &GetTickCount64;
TickFn g_origTick = &GetTickCount;
TimeGetTimeFn g_origTimeGetTime = &timeGetTime;
SleepFn g_origSleep = &Sleep;

double g_speed = 1.0;
double g_qpcBaseReal = 0.0;
double g_qpcBaseVirtual = 0.0;
double g_tickBaseReal = 0.0;
double g_tickBaseVirtual = 0.0;
double g_timeBaseReal = 0.0;
double g_timeBaseVirtual = 0.0;
std::atomic<bool> g_timeInitialized{false};
std::atomic<bool> g_terminalSpeedReduced{false};

void TimeInitLocked() {
    if (g_timeInitialized.load()) return;
    LARGE_INTEGER q{};
    if (g_origQpc(&q)) {
        g_qpcBaseReal = static_cast<double>(q.QuadPart);
        g_qpcBaseVirtual = g_qpcBaseReal;
    }
    g_tickBaseReal = static_cast<double>(g_origTick64());
    g_tickBaseVirtual = g_tickBaseReal;
    // Use an unwrapped elapsed clock, while retaining timeGetTime's epoch.
    g_timeBaseReal = static_cast<double>(g_origTick64());
    g_timeBaseVirtual = static_cast<double>(g_origTimeGetTime());
    g_timeInitialized.store(true);
}

void SetSpeedInternal(double speed) {
    AcquireSRWLockExclusive(&g_timeLock);
    TimeInitLocked();

    LARGE_INTEGER q{};
    if (g_origQpc(&q)) {
        double real = static_cast<double>(q.QuadPart);
        double virt = g_qpcBaseVirtual + (real - g_qpcBaseReal) * g_speed;
        g_qpcBaseReal = real;
        g_qpcBaseVirtual = virt;
    }
    double realTick = static_cast<double>(g_origTick64());
    double virtTick = g_tickBaseVirtual + (realTick - g_tickBaseReal) * g_speed;
    g_tickBaseReal = realTick;
    g_tickBaseVirtual = virtTick;

    double realTime = static_cast<double>(g_origTick64());
    double virtTime = g_timeBaseVirtual + (realTime - g_timeBaseReal) * g_speed;
    g_timeBaseReal = realTime;
    g_timeBaseVirtual = virtTime;

    if (std::isfinite(speed)) g_speed = std::clamp(speed, 0.1, 200.0);
    ReleaseSRWLockExclusive(&g_timeLock);
}

void RelaxTerminalClock() {
#ifdef COH2AILAB_SESSION_LOOP
    // End-of-match SCAR rules can stop before Python sees a winner. Slow the
    // native terminal frame itself so UI/replay teardown gets real-time bounds.
    if (promoter_session::State() == promoter_session::BootstrapState::Completed) {
        const auto base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
        const auto state = *reinterpret_cast<volatile unsigned*>(base + 0x02DC7D30 + 0x190);
        if (state == 1) {
            if (!g_terminalSpeedReduced.exchange(true)) {
                SetSpeedInternal(1.0);
                DebugLog("native terminal clock restored to 1x without clock discontinuity");
            }
        } else {
            g_terminalSpeedReduced.store(false);
        }
    }
#endif
}

BOOL WINAPI Hook_Qpc(LARGE_INTEGER* lpPerformanceCount) {
    RelaxTerminalClock();
    promoter_session::TickBootstrapOnConfiguredThread();
#ifdef COH2AILAB_SESSION_LOOP
    // Runtime experiment: the simulation is paced by millisecond clocks,
    // while platform connection deadlines use QPC even inside the main EXE.
    return g_origQpc(lpPerformanceCount);
#endif
    if (!g_timeInitialized.load()) {
        return g_origQpc(lpPerformanceCount);
    }
    AcquireSRWLockShared(&g_timeLock);
    // Returning the physical clock at 1x would discard accumulated virtual
    // time and move every clock backwards after an accelerated match.
    LARGE_INTEGER real{};
    BOOL ok = g_origQpc(&real);
    if (ok && lpPerformanceCount) {
        double virt = g_qpcBaseVirtual + (static_cast<double>(real.QuadPart) - g_qpcBaseReal) * g_speed;
        lpPerformanceCount->QuadPart = static_cast<LONGLONG>(virt);
    }
    ReleaseSRWLockShared(&g_timeLock);
    return ok;
}

ULONGLONG WINAPI Hook_Tick64() {
    if (!g_timeInitialized.load()) {
        return g_origTick64();
    }
    AcquireSRWLockShared(&g_timeLock);
    ULONGLONG real = g_origTick64();
    double virt = g_tickBaseVirtual + (static_cast<double>(real) - g_tickBaseReal) * g_speed;
    ULONGLONG result = static_cast<ULONGLONG>(std::max(0.0, virt));
    ReleaseSRWLockShared(&g_timeLock);
    return result;
}

DWORD WINAPI Hook_Tick() {
    return static_cast<DWORD>(Hook_Tick64() & 0xFFFFFFFFull);
}

std::atomic<unsigned long long> g_watchdogPhysicalClockReads{0};

DWORD WINAPI Hook_TimeGetTime() {
#ifdef COH2AILAB_SESSION_LOOP
    // Native TimeOutThread and its native frame-boundary reset both read the
    // common elapsed-clock wrapper (0xB057E0 -> WINMM.timeGetTime). Scaling
    // their 90-second deadline makes it roughly 5.6 physical seconds at16x.
    // Select the actual physical clock for BOTH native watchdog consumers.
    // The native code alone updates its own counter on an actual frame boundary;
    // this hook does not synthesize frames or modify detector state/thresholds.
    // V3 proved that making all callers physical also slows simulation to1x.
    void* frames[4]{};
    const USHORT count = CaptureStackBackTrace(0, 4, frames, nullptr);
    const auto gameBase = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    for (USHORT i = 0; i < count; ++i) {
        const auto address = reinterpret_cast<uintptr_t>(frames[i]);
        const auto rva = address - gameBase;
        // Pinned constructor, native reset and watchdog thread only. These
        // boundaries were read from the unchanged retail executable.
        if (address >= gameBase && rva >= 0x00DABFB0 && rva < 0x00DAC3A4) {
            const auto physical = g_origTimeGetTime();
            const auto reads = ++g_watchdogPhysicalClockReads;
            if (reads <= 8 || reads % 10000 == 0) {
                DebugLog("physical watchdog clock read=%llu caller_rva=0x%llx physical_ms=%lu native_detector_unchanged=1",
                    reads, static_cast<unsigned long long>(rva), static_cast<unsigned long>(physical));
            }
            return physical;
        }
    }
#endif
    if (!g_timeInitialized.load()) {
        return g_origTimeGetTime();
    }
    AcquireSRWLockShared(&g_timeLock);
    ULONGLONG real = g_origTick64();
    double virt = g_timeBaseVirtual + (static_cast<double>(real) - g_timeBaseReal) * g_speed;
    DWORD result = static_cast<DWORD>(static_cast<ULONGLONG>(std::max(0.0, virt)) & 0xFFFFFFFFull);
    ReleaseSRWLockShared(&g_timeLock);
    return result;
}

void WINAPI Hook_Sleep(DWORD dwMilliseconds) {
#ifdef COH2_FASTSIM_ENABLE
    if (fastsim_burst::NoSleepEnabled() && dwMilliseconds != INFINITE && dwMilliseconds <= 100) {
        return;
    }
#endif
    AcquireSRWLockShared(&g_timeLock);
    double scale = g_speed;
    ReleaseSRWLockShared(&g_timeLock);
    DWORD ms = dwMilliseconds == 0 || dwMilliseconds == INFINITE ? dwMilliseconds :
        static_cast<DWORD>(std::max(1.0, static_cast<double>(dwMilliseconds) / std::max(0.1, scale)));
    g_origSleep(ms);
}

std::atomic<bool> g_blockQuit{false};

#ifdef COH2AILAB_SESSION_LOOP
// Local battle copies use the engine's offline session path. Isolate only
// their main-module network imports; Steam modules and real authorization
// remain untouched. Return real network errors, never simulated credentials.
using LoopConnectFn = int (WINAPI*)(UINT_PTR, const unsigned char*, int);
LoopConnectFn g_loopOrigConnect = nullptr;
int WINAPI LoopOfflineConnect(UINT_PTR socket, const unsigned char* address, int length) {
    if (address && length >= 8 && address[0] == 2 && address[4] == 127) {
        return g_loopOrigConnect ? g_loopOrigConnect(socket, address, length) : -1;
    }
    auto setError = reinterpret_cast<void (WINAPI*)(int)>(GetProcAddress(GetModuleHandleW(L"ws2_32.dll"), "WSASetLastError"));
    if (setError) setError(10050); // WSAENETDOWN
    return -1;
}
void* WINAPI LoopOfflineHttpConnect(void*, const wchar_t*, unsigned short, DWORD) {
    SetLastError(12029); // ERROR_WINHTTP_CANNOT_CONNECT
    return nullptr;
}
void InstallLoopOfflineBoundary() {
    HMODULE game = GetModuleHandleW(nullptr);
    const auto* base = reinterpret_cast<const unsigned char*>(game);
    const unsigned char localMode[] = {0x44, 0x8B, 0xF9, 0x90};
    const unsigned char rosterLoop[] = {0x72, 0xDC};
    const bool extractedLocal = std::memcmp(base + 0x51CE47, localMode, sizeof(localMode)) == 0 &&
        std::memcmp(base + 0x58080F, rosterLoop, sizeof(rosterLoop)) == 0;
    char enabled[8]{};
    const bool requestedOffline = extractedLocal || (GetEnvironmentVariableA("COH2_LOOP_OFFLINE", enabled, sizeof(enabled)) && enabled[0] == '1');
    char trialNetwork[8]{};
    const bool nativeNetwork = GetEnvironmentVariableA("COH2_TRIAL_NATIVE_NETWORK", trialNetwork, sizeof(trialNetwork)) == 1 && trialNetwork[0] == '1';
    const bool offline = requestedOffline && !nativeNetwork;
    const bool optionalHtml = GetEnvironmentVariableA("COH2_LOOP_OPTIONAL_HTML", enabled, sizeof(enabled)) && enabled[0] == '1';
    if (!requestedOffline && !optionalHtml) return;
    if (nativeNetwork) DebugLog("trial native network opt-in: original sockets/HTTP retained; optional HTML compatibility unchanged");
    // connect is imported by ordinal in the loaded image; the general named
    // import hook intentionally skips ordinal entries. Pin its reviewed slot.
    auto* connectSlot = reinterpret_cast<void**>(reinterpret_cast<uintptr_t>(game) + 0x01EB1680);
    void* expectedConnect = reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ws2_32.dll"), "connect"));
    bool sockets = false;
    DWORD old = 0;
    if (offline && expectedConnect && *connectSlot == expectedConnect && VirtualProtect(connectSlot, sizeof(void*), PAGE_READWRITE, &old)) {
        g_loopOrigConnect = reinterpret_cast<LoopConnectFn>(*connectSlot);
        *connectSlot = reinterpret_cast<void*>(&LoopOfflineConnect);
        VirtualProtect(connectSlot, sizeof(void*), old, &old);
        sockets = true;
    }
    void* originalHttp = nullptr;
    bool http = offline && coh2hook::PatchIat(game, "WINHTTP.dll", "WinHttpConnect", reinterpret_cast<void*>(&LoopOfflineHttpConnect), &originalHttp);
    DebugLog("local battle offline boundary sockets=%d http=%d extracted_entry=%d (game imports only)", sockets, http, extractedLocal);
    // The Steam HTML browser cannot initialize in the second test process.
    // Keep the manager's real failure and null state, but make this optional
    // web/news/video surface non-fatal to device initialization. SteamAPI's
    // platform and entitlement initialization are entirely unchanged.
    auto* htmlFailure = reinterpret_cast<unsigned char*>(game) + 0x00806D7A;
    const unsigned char expected[] = {0xB8, 0x02, 0x00, 0x00, 0x00};
    if (std::memcmp(htmlFailure, expected, sizeof(expected)) == 0 && VirtualProtect(htmlFailure, sizeof(expected), PAGE_EXECUTE_READWRITE, &old)) {
        htmlFailure[1] = 0x01;
        VirtualProtect(htmlFailure, sizeof(expected), old, &old);
        FlushInstructionCache(GetCurrentProcess(), htmlFailure, sizeof(expected));
        DebugLog("experimental optional HTML init failure made nonfatal rva=0x806D7A original=B802000000 replacement=B801000000");
    }
}
#endif

using PostQuitMessageFn = void (WINAPI*)(int);
PostQuitMessageFn g_origPostQuitMessage = nullptr;

void WINAPI Hook_PostQuitMessage(int exitCode) {
    if (g_blockQuit.load(std::memory_order_acquire)) {
        DebugLog("blocked PostQuitMessage code=%d", exitCode);
        return;
    }
    if (g_origPostQuitMessage) g_origPostQuitMessage(exitCode);
}

using DestroyWindowFn = BOOL (WINAPI*)(HWND);
DestroyWindowFn g_origDestroyWindow = nullptr;

BOOL WINAPI Hook_DestroyWindow(HWND window) {
    if (g_blockQuit.load(std::memory_order_acquire)) {
        DebugLog("blocked DestroyWindow hwnd=%p", reinterpret_cast<void*>(window));
        return TRUE;
    }
    return g_origDestroyWindow ? g_origDestroyWindow(window) : TRUE;
}

using ExitProcessFn = void (WINAPI*)(UINT);
ExitProcessFn g_origExitProcess = nullptr;

void WINAPI Hook_ExitProcess(UINT exitCode) {
    if (g_blockQuit.load(std::memory_order_acquire)) {
        DebugLog("blocked ExitProcess code=%u", static_cast<unsigned>(exitCode));
        return;
    }
    if (g_origExitProcess) g_origExitProcess(exitCode);
}

void InstallQuitHooks() {
    int n = PatchIatAllModules(
        "user32.dll", "PostQuitMessage",
        reinterpret_cast<void*>(&Hook_PostQuitMessage),
        reinterpret_cast<void**>(&g_origPostQuitMessage));
    DebugLog("PostQuitMessage iat patches=%d orig=%p", n,
             reinterpret_cast<void*>(g_origPostQuitMessage));
    n = PatchIatAllModules(
        "user32.dll", "DestroyWindow",
        reinterpret_cast<void*>(&Hook_DestroyWindow),
        reinterpret_cast<void**>(&g_origDestroyWindow));
    DebugLog("DestroyWindow iat patches=%d orig=%p", n,
             reinterpret_cast<void*>(g_origDestroyWindow));
    n = PatchIatAllModules(
        "kernel32.dll", "ExitProcess",
        reinterpret_cast<void*>(&Hook_ExitProcess),
        reinterpret_cast<void**>(&g_origExitProcess));
    DebugLog("ExitProcess iat patches=%d orig=%p", n,
             reinterpret_cast<void*>(g_origExitProcess));
}

int PatchTimeIat(const char* dll, const char* function, void* hook, void** original) {
#ifdef COH2AILAB_SESSION_LOOP
    // Steam/network/device runtimes must retain their physical clock. Scaling
    // their connection watchdogs can invalidate the account during a match.
    return PatchIat(GetModuleHandleW(nullptr), dll, function, hook, original) ? 1 : 0;
#else
    return PatchIatAllModules(dll, function, hook, original);
#endif
}

void InstallSpeedHooks() {
    int n = PatchTimeIat("kernel32.dll", "QueryPerformanceCounter", reinterpret_cast<void*>(&Hook_Qpc),
                               reinterpret_cast<void**>(&g_origQpc));
    DebugLog("QPC iat patches=%d orig=%p", n, reinterpret_cast<void*>(g_origQpc));
    n = PatchTimeIat("kernel32.dll", "GetTickCount64", reinterpret_cast<void*>(&Hook_Tick64),
                           reinterpret_cast<void**>(&g_origTick64));
    DebugLog("GetTickCount64 iat patches=%d", n);
    n = PatchTimeIat("kernel32.dll", "GetTickCount", reinterpret_cast<void*>(&Hook_Tick),
                           reinterpret_cast<void**>(&g_origTick));
    DebugLog("GetTickCount iat patches=%d", n);
    n = PatchTimeIat("winmm.dll", "timeGetTime", reinterpret_cast<void*>(&Hook_TimeGetTime),
                           reinterpret_cast<void**>(&g_origTimeGetTime));
    DebugLog("timeGetTime iat patches=%d", n);
    n = PatchTimeIat("kernel32.dll", "Sleep", reinterpret_cast<void*>(&Hook_Sleep),
                           reinterpret_cast<void**>(&g_origSleep));
    DebugLog("Sleep iat patches=%d", n);
}

// ---------------------------------------------------------------------------
// D3D9 截帧
// ---------------------------------------------------------------------------
int PatchGraphicsIat(const char* dllName, const char* functionName, void* hook, void** original) {
#ifdef COH2AILAB_MAIN_MODULE_GRAPHICS_IAT
    HMODULE game = GetModuleHandleW(nullptr);
    return game && PatchIat(game, dllName, functionName, hook, original) ? 1 : 0;
#else
    return PatchIatAllModules(dllName, functionName, hook, original);
#endif
}

using D3D9CreateFn = IDirect3D9*(WINAPI*)(UINT SDKVersion);
using D3D9CreateExFn = HRESULT(WINAPI*)(UINT SDKVersion, IDirect3D9Ex** ppD3D);
using D3D9CreateDeviceFn = HRESULT(WINAPI*)(IDirect3D9*, UINT, D3DDEVTYPE, HWND, DWORD,
                                           D3DPRESENT_PARAMETERS*, IDirect3DDevice9**);
using D3D9PresentFn = HRESULT(WINAPI*)(IDirect3DDevice9*, const RECT*, const RECT*, HWND,
                                      const RGNDATA*);

D3D9CreateFn g_origD3D9Create = nullptr;
D3D9CreateExFn g_origD3D9CreateEx = nullptr;
D3D9CreateDeviceFn g_origD3D9CreateDevice = nullptr;
D3D9PresentFn g_origD3D9Present = nullptr;
using D3D9DrawPrimitiveFn = HRESULT(WINAPI*)(IDirect3DDevice9*, D3DPRIMITIVETYPE, UINT, UINT);
using D3D9DrawIndexedPrimitiveFn = HRESULT(WINAPI*)(IDirect3DDevice9*, D3DPRIMITIVETYPE,
                                                    INT, UINT, UINT, UINT, UINT);
D3D9DrawPrimitiveFn g_origD3D9DrawPrimitive = nullptr;
D3D9DrawIndexedPrimitiveFn g_origD3D9DrawIndexedPrimitive = nullptr;

HRESULT WINAPI Hook_D3D9DrawPrimitive(IDirect3DDevice9* device, D3DPRIMITIVETYPE type,
                                      UINT startVertex, UINT primitiveCount) {
    if (g_disableRendering.load()) return S_OK;
    return g_origD3D9DrawPrimitive
        ? g_origD3D9DrawPrimitive(device, type, startVertex, primitiveCount)
        : S_OK;
}

HRESULT WINAPI Hook_D3D9DrawIndexedPrimitive(IDirect3DDevice9* device, D3DPRIMITIVETYPE type,
                                             INT baseVertex, UINT minVertex, UINT vertexCount,
                                             UINT startIndex, UINT primitiveCount) {
    if (g_disableRendering.load()) return S_OK;
    return g_origD3D9DrawIndexedPrimitive
        ? g_origD3D9DrawIndexedPrimitive(device, type, baseVertex, minVertex, vertexCount,
                                         startIndex, primitiveCount)
        : S_OK;
}

void CaptureD3D9(IDirect3DDevice9* device) {
    if (!g_captureEnabled.load() || !device) return;
    PlayerCaptureAttempt captureAttempt;
    IDirect3DSurface9* back = nullptr;
    HRESULT hr = device->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &back);
    if (FAILED(hr) || !back) {
        DebugLog("D3D9 GetBackBuffer failed hr=0x%08X back=%p", static_cast<unsigned>(hr), reinterpret_cast<void*>(back));
        return;
    }
    D3DSURFACE_DESC desc{};
    hr = back->GetDesc(&desc);
    if (FAILED(hr)) {
        DebugLog("D3D9 backbuffer GetDesc failed hr=0x%08X", static_cast<unsigned>(hr));
        back->Release();
        return;
    }

    IDirect3DSurface9* sys = nullptr;
    hr = device->CreateOffscreenPlainSurface(desc.Width, desc.Height, desc.Format,
                                             D3DPOOL_SYSTEMMEM, &sys, nullptr);
    if (FAILED(hr)) {
        DebugLog("D3D9 CreateOffscreenPlainSurface failed hr=0x%08X fmt=%u %ux%u",
                 static_cast<unsigned>(hr), desc.Format, desc.Width, desc.Height);
        back->Release();
        return;
    }
    hr = device->GetRenderTargetData(back, sys);
    if (SUCCEEDED(hr)) {
        D3DLOCKED_RECT lr{};
        HRESULT lockHr = sys->LockRect(&lr, nullptr, D3DLOCK_READONLY);
        if (SUCCEEDED(lockHr)) {
            bool ok = WriteFrame(static_cast<const uint8_t*>(lr.pBits), desc.Width, desc.Height, lr.Pitch, 0);
            captureAttempt.succeeded=ok;
            static unsigned frameCount = 0;
            if ((frameCount++ % 300) == 0 || !ok) {
                DebugLog("D3D9 frame written=%d %ux%u pitch=%d", ok ? 1 : 0, desc.Width, desc.Height, static_cast<int>(lr.Pitch));
            }
            sys->UnlockRect();
        } else {
            DebugLog("D3D9 sysmem LockRect failed hr=0x%08X", static_cast<unsigned>(lockHr));
        }
    } else {
        DebugLog("D3D9 GetRenderTargetData failed hr=0x%08X fmt=%u %ux%u",
                 static_cast<unsigned>(hr), desc.Format, desc.Width, desc.Height);
    }
    sys->Release();
    back->Release();
}

HRESULT WINAPI Hook_D3D9Present(IDirect3DDevice9* device, const RECT* src, const RECT* dst,
                                HWND window, const RGNDATA* dirty) {
    static unsigned presentCalls = 0;
    if ((presentCalls++ % 600) == 0) {
        DebugLog("D3D9 Present hook called, calls=%u device=%p", presentCalls, reinterpret_cast<void*>(device));
    }
    promoter_session::TickBootstrapOnConfiguredThread();
    CaptureD3D9(device);
    if (g_suppressPresent.load()) {
        if (g_disableRendering.load()) g_origSleep(16);
        return S_OK;
    }
    if (g_origD3D9Present) {
        return g_origD3D9Present(device, src, dst, window, dirty);
    }
    return S_OK;
}

HRESULT WINAPI Hook_D3D9CreateDevice(IDirect3D9* d3d, UINT adapter, D3DDEVTYPE type, HWND window,
                                     DWORD flags, D3DPRESENT_PARAMETERS* params,
                                     IDirect3DDevice9** outDevice) {
    HRESULT hr = E_FAIL;
    if (g_origD3D9CreateDevice) {
        hr = g_origD3D9CreateDevice(d3d, adapter, type, window, flags, params, outDevice);
    }
    DebugLog("D3D9 CreateDevice called hr=0x%08X device=%p origPresent=%p",
             static_cast<unsigned>(hr),
             reinterpret_cast<void*>(outDevice && *outDevice ? *outDevice : nullptr),
             reinterpret_cast<void*>(g_origD3D9Present));
    if (SUCCEEDED(hr) && outDevice && *outDevice) {
        if (!g_origD3D9Present) {
            bool ok = PatchVtable(*outDevice, 17, reinterpret_cast<void*>(&Hook_D3D9Present),
                                  reinterpret_cast<void**>(&g_origD3D9Present));
            DebugLog("D3D9 Present vtable patch ok=%d orig=%p", ok ? 1 : 0,
                     reinterpret_cast<void*>(g_origD3D9Present));
        }
        if (!g_origD3D9DrawPrimitive) {
            PatchVtable(*outDevice, 81, reinterpret_cast<void*>(&Hook_D3D9DrawPrimitive),
                        reinterpret_cast<void**>(&g_origD3D9DrawPrimitive));
        }
        if (!g_origD3D9DrawIndexedPrimitive) {
            PatchVtable(*outDevice, 82,
                        reinterpret_cast<void*>(&Hook_D3D9DrawIndexedPrimitive),
                        reinterpret_cast<void**>(&g_origD3D9DrawIndexedPrimitive));
        }
    }
    return hr;
}

IDirect3D9* WINAPI Hook_Direct3DCreate9(UINT sdk) {
    if (!g_origD3D9Create) {
        HMODULE h = GetModuleHandleA("d3d9.dll");
        if (h) {
            g_origD3D9Create = reinterpret_cast<D3D9CreateFn>(
                static_cast<void*>(GetProcAddress(h, "Direct3DCreate9")));
        }
    }
    IDirect3D9* d3d = g_origD3D9Create ? g_origD3D9Create(sdk) : nullptr;
    DebugLog("Direct3DCreate9 called sdk=%u d3d=%p", sdk, reinterpret_cast<void*>(d3d));
    if (d3d && !g_origD3D9CreateDevice) {
        bool ok = PatchVtable(d3d, 16, reinterpret_cast<void*>(&Hook_D3D9CreateDevice),
                              reinterpret_cast<void**>(&g_origD3D9CreateDevice));
        DebugLog("D3D9 CreateDevice vtable patch ok=%d orig=%p", ok ? 1 : 0,
                 reinterpret_cast<void*>(g_origD3D9CreateDevice));
    }
    return d3d;
}

HRESULT WINAPI Hook_Direct3DCreate9Ex(UINT sdk, IDirect3D9Ex** ppD3D) {
    if (!g_origD3D9CreateEx) {
        HMODULE h = GetModuleHandleA("d3d9.dll");
        if (h) {
            g_origD3D9CreateEx = reinterpret_cast<D3D9CreateExFn>(
                static_cast<void*>(GetProcAddress(h, "Direct3DCreate9Ex")));
        }
    }
    HRESULT hr = E_FAIL;
    if (g_origD3D9CreateEx) {
        hr = g_origD3D9CreateEx(sdk, ppD3D);
    }
    DebugLog("Direct3DCreate9Ex called sdk=%u hr=0x%08X d3d9ex=%p",
             sdk, static_cast<unsigned>(hr),
             reinterpret_cast<void*>(ppD3D && *ppD3D ? static_cast<IDirect3D9*>(*ppD3D) : nullptr));
    if (SUCCEEDED(hr) && ppD3D && *ppD3D && !g_origD3D9CreateDevice) {
        bool ok = PatchVtable(*ppD3D, 16, reinterpret_cast<void*>(&Hook_D3D9CreateDevice),
                              reinterpret_cast<void**>(&g_origD3D9CreateDevice));
        DebugLog("D3D9Ex CreateDevice vtable patch ok=%d orig=%p", ok ? 1 : 0,
                 reinterpret_cast<void*>(g_origD3D9CreateDevice));
    }
    return hr;
}



void InstallD3D9Hook() {
    int n = PatchGraphicsIat("d3d9.dll", "Direct3DCreate9", reinterpret_cast<void*>(&Hook_Direct3DCreate9),
                             reinterpret_cast<void**>(&g_origD3D9Create));
    DebugLog("Direct3DCreate9 iat patches=%d orig=%p", n, reinterpret_cast<void*>(g_origD3D9Create));
    n = PatchGraphicsIat("d3d9.dll", "Direct3DCreate9Ex", reinterpret_cast<void*>(&Hook_Direct3DCreate9Ex),
                         reinterpret_cast<void**>(&g_origD3D9CreateEx));
    DebugLog("Direct3DCreate9Ex iat patches=%d orig=%p", n, reinterpret_cast<void*>(g_origD3D9CreateEx));
}

// ---------------------------------------------------------------------------
// D3D11 截帧
// ---------------------------------------------------------------------------
using D3D11CreateDeviceAndSwapChainFn = HRESULT(WINAPI*)(
    IDXGIAdapter*, D3D_DRIVER_TYPE, HMODULE, UINT, const D3D_FEATURE_LEVEL*, UINT, UINT,
    const DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**, ID3D11Device**, D3D_FEATURE_LEVEL*,
    ID3D11DeviceContext**);
using D3D11CreateDeviceFn = HRESULT(WINAPI*)(
    IDXGIAdapter*, D3D_DRIVER_TYPE, HMODULE, UINT, const D3D_FEATURE_LEVEL*, UINT, UINT,
    ID3D11Device**, D3D_FEATURE_LEVEL*, ID3D11DeviceContext**);
using D3D11CreateDeferredContextFn = HRESULT(STDMETHODCALLTYPE*)(
    ID3D11Device*, UINT, ID3D11DeviceContext**);
using D3D11CreateDeferredContext1Fn = HRESULT(STDMETHODCALLTYPE*)(
    ID3D11Device1*, UINT, ID3D11DeviceContext1**);
using DXGIPresentFn = HRESULT(WINAPI*)(IDXGISwapChain*, UINT, UINT);
using CreateDxgiFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
using CreateDxgiFactory2Fn = HRESULT(WINAPI*)(UINT, REFIID, void**);
using FactoryCreateSwapChainFn = HRESULT(WINAPI*)(IDXGIFactory*, IUnknown*, DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**);
using FactoryCreateSwapChainForHwndFn = HRESULT(WINAPI*)(IDXGIFactory2*, IUnknown*, HWND,
                                                         const DXGI_SWAP_CHAIN_DESC1*,
                                                         const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*,
                                                         IDXGIOutput*, IDXGISwapChain1**);

// DXGI COM vtable indices. These are COM interface vtable slots, not array indexes:
// IDXGIFactory: IUnknown(0-2) + IDXGIObject(3-6) + EnumAdapters(7) +
//               MakeWindowAssociation(8) + GetWindowAssociation(9) +
//               CreateSwapChain(10) + CreateSoftwareAdapter(11)
constexpr unsigned kDxgiFactoryCreateSwapChainVtableIndex = 10;
// IDXGIFactory2: inherits IDXGIFactory1; after IsWindowedStereoEnabled(14)
//                CreateSwapChainForHwnd is slot 15.
constexpr unsigned kDxgiFactory2CreateSwapChainForHwndVtableIndex = 15;
// IDXGISwapChain: IUnknown(0-2) + IDXGIObject(3-6) +
//                 IDXGIDeviceSubObject(7) + Present(8)
constexpr unsigned kDxgiSwapChainPresentVtableIndex = 8;

D3D11CreateDeviceAndSwapChainFn g_origD3D11Create = nullptr;
D3D11CreateDeviceFn g_origD3D11CreateDevice = nullptr;
D3D11CreateDeferredContextFn g_origD3D11CreateDeferredContext = nullptr;
D3D11CreateDeferredContext1Fn g_origD3D11CreateDeferredContext1 = nullptr;
DXGIPresentFn g_origDxgiPresent = nullptr;
CreateDxgiFactoryFn g_origCreateDxgiFactory = nullptr;
CreateDxgiFactoryFn g_origCreateDxgiFactory1 = nullptr;
CreateDxgiFactory2Fn g_origCreateDxgiFactory2 = nullptr;
FactoryCreateSwapChainFn g_origFactoryCreateSwapChain = nullptr;
FactoryCreateSwapChainForHwndFn g_origFactoryCreateSwapChainForHwnd = nullptr;

HRESULT WINAPI Hook_FactoryCreateSwapChain(IDXGIFactory*, IUnknown*, DXGI_SWAP_CHAIN_DESC*,
                                           IDXGISwapChain**);
HRESULT WINAPI Hook_FactoryCreateSwapChainForHwnd(IDXGIFactory2*, IUnknown*, HWND,
                                                   const DXGI_SWAP_CHAIN_DESC1*,
                                                   const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*,
                                                   IDXGIOutput*, IDXGISwapChain1**);
void PatchDxgiFactoryFromDevice(ID3D11Device* device);

ID3D11Device* g_d3d11Device = nullptr;
ID3D11DeviceContext* g_d3d11Context = nullptr;
ID3D11Texture2D* g_d3d11Staging = nullptr;
UINT g_d3d11StagingW = 0;
UINT g_d3d11StagingH = 0;
DXGI_FORMAT g_d3d11StagingFormat = DXGI_FORMAT_UNKNOWN;
SRWLOCK g_d3d11Lock = SRWLOCK_INIT;

// ID3D11DeviceContext GPU-work slots.  COH2 simulation/SCAR/telemetry are CPU
// side.  Once the token-matched observer is ready, training needs no pixels,
// so raster, compute, render-target maintenance and deferred command lists are
// all dropped before they reach the driver.
using D3D11DrawIndexedFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, INT);
using D3D11DrawFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT);
using D3D11DrawIndexedInstancedFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT,
                                                             UINT, INT, UINT);
using D3D11DrawInstancedFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, UINT, UINT);
using D3D11DrawAutoFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*);
using D3D11DrawIndexedInstancedIndirectFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*,
                                                                     ID3D11Buffer*, UINT);
using D3D11DrawInstancedIndirectFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*,
                                                              ID3D11Buffer*, UINT);
using D3D11DispatchFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, UINT, UINT, UINT);
using D3D11DispatchIndirectFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11Buffer*, UINT);
using D3D11CopySubresourceRegionFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11Resource*,
                                                              UINT, UINT, UINT, UINT, ID3D11Resource*,
                                                              UINT, const D3D11_BOX*);
using D3D11CopyResourceFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11Resource*,
                                                     ID3D11Resource*);
using D3D11UpdateSubresourceFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11Resource*,
                                                          UINT, const D3D11_BOX*, const void*, UINT,
                                                          UINT);
using D3D11CopyStructureCountFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11Buffer*,
                                                           UINT, ID3D11UnorderedAccessView*);
using D3D11ClearRenderTargetViewFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*,
                                                              ID3D11RenderTargetView*, const FLOAT[4]);
using D3D11ClearUnorderedAccessViewUintFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*,
                                                                     ID3D11UnorderedAccessView*,
                                                                     const UINT[4]);
using D3D11ClearUnorderedAccessViewFloatFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*,
                                                                      ID3D11UnorderedAccessView*,
                                                                      const FLOAT[4]);
using D3D11ClearDepthStencilViewFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*,
                                                              ID3D11DepthStencilView*, UINT, FLOAT,
                                                              UINT8);
using D3D11GenerateMipsFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*,
                                                     ID3D11ShaderResourceView*);
using D3D11ResolveSubresourceFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*, ID3D11Resource*,
                                                           UINT, ID3D11Resource*, UINT, DXGI_FORMAT);
using D3D11ExecuteCommandListFn = void(STDMETHODCALLTYPE*)(ID3D11DeviceContext*,
                                                           ID3D11CommandList*, BOOL);
D3D11DrawIndexedFn g_origD3D11DrawIndexed = nullptr;
D3D11DrawFn g_origD3D11Draw = nullptr;
D3D11DrawIndexedInstancedFn g_origD3D11DrawIndexedInstanced = nullptr;
D3D11DrawInstancedFn g_origD3D11DrawInstanced = nullptr;
D3D11DrawAutoFn g_origD3D11DrawAuto = nullptr;
D3D11DrawIndexedInstancedIndirectFn g_origD3D11DrawIndexedInstancedIndirect = nullptr;
D3D11DrawInstancedIndirectFn g_origD3D11DrawInstancedIndirect = nullptr;
D3D11DispatchFn g_origD3D11Dispatch = nullptr;
D3D11DispatchIndirectFn g_origD3D11DispatchIndirect = nullptr;
D3D11CopySubresourceRegionFn g_origD3D11CopySubresourceRegion = nullptr;
D3D11CopyResourceFn g_origD3D11CopyResource = nullptr;
D3D11UpdateSubresourceFn g_origD3D11UpdateSubresource = nullptr;
D3D11CopyStructureCountFn g_origD3D11CopyStructureCount = nullptr;
D3D11ClearRenderTargetViewFn g_origD3D11ClearRenderTargetView = nullptr;
D3D11ClearUnorderedAccessViewUintFn g_origD3D11ClearUnorderedAccessViewUint = nullptr;
D3D11ClearUnorderedAccessViewFloatFn g_origD3D11ClearUnorderedAccessViewFloat = nullptr;
D3D11ClearDepthStencilViewFn g_origD3D11ClearDepthStencilView = nullptr;
D3D11GenerateMipsFn g_origD3D11GenerateMips = nullptr;
D3D11ResolveSubresourceFn g_origD3D11ResolveSubresource = nullptr;
D3D11ExecuteCommandListFn g_origD3D11ExecuteCommandList = nullptr;
std::atomic<bool> g_d3d11DrawHooksInstalled{false};
std::atomic<unsigned long long> g_suppressedRasterCalls{0};
std::atomic<unsigned long long> g_suppressedComputeCalls{0};
std::atomic<unsigned long long> g_suppressedResourceCalls{0};

void PatchD3D11DrawCalls(ID3D11DeviceContext* context);
std::mutex g_d3d11OriginalMutex;
std::unordered_map<void**,std::unordered_map<unsigned,void*>> g_d3d11OriginalByVtable;
void* D3D11Original(void* object,unsigned index) {
    void** table=*reinterpret_cast<void***>(object);
    std::lock_guard<std::mutex> lock(g_d3d11OriginalMutex);
    auto it=g_d3d11OriginalByVtable.find(table);
    if(it==g_d3d11OriginalByVtable.end()||!it->second.count(index)){
        DebugLog("GPU_V64_ORIGINAL_MISSING table=%p slot=%u",table,index);
        RaiseFailFastException(nullptr,nullptr,0);return nullptr;
    }
    return it->second.at(index);
}
bool PatchD3D11OwnedSlot(void* object,unsigned index,void* hook,void** firstOriginal) {
    if(!object)return false;
    void** table=*reinterpret_cast<void***>(object);if(!table)return false;
    std::lock_guard<std::mutex> lock(g_d3d11OriginalMutex);
    auto& slots=g_d3d11OriginalByVtable[table];
    if(table[index]==hook)return slots.count(index)!=0;
    void* previous=table[index];if(!previous||previous==hook)return false;
    // Publish the exact immutable original before the atomic vtable patch.
    slots[index]=previous;void* observed=nullptr;
    if(!PatchVtable(object,index,hook,&observed)){slots.erase(index);return false;}
    if(observed!=previous){DebugLog("GPU_V64_PATCH_RACE table=%p slot=%u",table,index);
        RaiseFailFastException(nullptr,nullptr,0);return false;}
    if(firstOriginal&&!*firstOriginal)*firstOriginal=previous;
    // Initial layout is sufficient for diagnostics. Repeated device contexts
    // otherwise open/close the log tens of thousands of times per worker.
    static unsigned loggedSlots = 0;  // protected by g_d3d11OriginalMutex
    if (loggedSlots < 64) {
        ++loggedSlots;
        DebugLog("GPU_V64_CONTEXT_SLOT object=%p table=%p slot=%u original=%p",object,table,index,previous);
    }
    return true;
}


HRESULT STDMETHODCALLTYPE Hook_D3D11CreateDeferredContext(
        ID3D11Device* device, UINT flags, ID3D11DeviceContext** context) {
    auto original=reinterpret_cast<D3D11CreateDeferredContextFn>(D3D11Original(device,27));
    const HRESULT result = original(device,flags,context);
    if (SUCCEEDED(result) && context && *context) {
        PatchD3D11DrawCalls(*context);
        DebugLog("D3D11 deferred context hooked context=%p", reinterpret_cast<void*>(*context));
    }
    return result;
}

HRESULT STDMETHODCALLTYPE Hook_D3D11CreateDeferredContext1(
        ID3D11Device1* device, UINT flags, ID3D11DeviceContext1** context) {
    auto original=reinterpret_cast<D3D11CreateDeferredContext1Fn>(D3D11Original(device,44));
    const HRESULT result = original(device,flags,context);
    if (SUCCEEDED(result) && context && *context) {
        PatchD3D11DrawCalls(*context);
        DebugLog("D3D11.1 deferred context hooked context=%p", reinterpret_cast<void*>(*context));
    }
    return result;
}

using D3D11CreateVertexShaderFn=HRESULT(STDMETHODCALLTYPE*)(ID3D11Device*,const void*,SIZE_T,ID3D11ClassLinkage*,ID3D11VertexShader**);
HRESULT STDMETHODCALLTYPE Hook_D3D11CreateVertexShader(ID3D11Device* device,const void* code,SIZE_T size,ID3D11ClassLinkage* linkage,ID3D11VertexShader** shader) {
    auto original=reinterpret_cast<D3D11CreateVertexShaderFn>(D3D11Original(device,12));
    HRESULT hr=original(device,code,size,linkage,shader);
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(SUCCEEDED(hr)&&shader&&*shader)ObservePlayerShaderCreated(*shader,0,code,size);
#endif
    return hr;
}
using D3D11CreatePixelShaderFn=HRESULT(STDMETHODCALLTYPE*)(ID3D11Device*,const void*,SIZE_T,ID3D11ClassLinkage*,ID3D11PixelShader**);
HRESULT STDMETHODCALLTYPE Hook_D3D11CreatePixelShader(ID3D11Device* device,const void* code,SIZE_T size,ID3D11ClassLinkage* linkage,ID3D11PixelShader** shader) {
    auto original=reinterpret_cast<D3D11CreatePixelShaderFn>(D3D11Original(device,15));
    HRESULT hr=original(device,code,size,linkage,shader);
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(SUCCEEDED(hr)&&shader&&*shader)ObservePlayerShaderCreated(*shader,1,code,size);
#endif
    return hr;
}
void PatchD3D11ShaderCreation(void* device) {
    PatchD3D11OwnedSlot(device,12,reinterpret_cast<void*>(&Hook_D3D11CreateVertexShader),nullptr);
    PatchD3D11OwnedSlot(device,15,reinterpret_cast<void*>(&Hook_D3D11CreatePixelShader),nullptr);
}
void PatchD3D11Device(ID3D11Device* device) {
    if (!device) return;
    PatchD3D11ShaderCreation(device);
    if (PatchD3D11OwnedSlot(device, 27, reinterpret_cast<void*>(&Hook_D3D11CreateDeferredContext),
                       reinterpret_cast<void**>(&g_origD3D11CreateDeferredContext))) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) DebugLog("D3D11 CreateDeferredContext hook installed");
    }
    ID3D11Device1* device1 = nullptr;
    if (SUCCEEDED(device->QueryInterface(__uuidof(ID3D11Device1),
                                         reinterpret_cast<void**>(&device1))) && device1) {
        PatchD3D11ShaderCreation(device1);
        ID3D11DeviceContext1* immediate1 = nullptr;
        device1->GetImmediateContext1(&immediate1);
        PatchD3D11DrawCalls(immediate1);
        if (immediate1) immediate1->Release();
        if (PatchD3D11OwnedSlot(device1, 44,
                           reinterpret_cast<void*>(&Hook_D3D11CreateDeferredContext1),
                           reinterpret_cast<void**>(&g_origD3D11CreateDeferredContext1))) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) DebugLog("D3D11.1 CreateDeferredContext1 hook installed");
        }
        device1->Release();
    }
}

bool DropGpuWork(std::atomic<unsigned long long>& counter) {
    if (!g_disableRendering.load()) return false;
    counter.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void STDMETHODCALLTYPE Hook_D3D11DrawIndexed(ID3D11DeviceContext* context, UINT count,
                                             UINT start, INT base) {
    auto original=reinterpret_cast<D3D11DrawIndexedFn>(D3D11Original(context,12));
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(!g_disableRendering.load())ObservePlayerGpuDraw(context,0,count,start,0,base,0);
#endif
    if (!DropGpuWork(g_suppressedRasterCalls) && original)
        original(context, count, start, base);
}
void STDMETHODCALLTYPE Hook_D3D11Draw(ID3D11DeviceContext* context, UINT count, UINT start) {
    auto original=reinterpret_cast<D3D11DrawFn>(D3D11Original(context,13));
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(!g_disableRendering.load())ObservePlayerGpuDraw(context,1,count,start,0,0,0);
#endif
    if (!DropGpuWork(g_suppressedRasterCalls) && original)
        original(context, count, start);
}
void STDMETHODCALLTYPE Hook_D3D11DrawIndexedInstanced(ID3D11DeviceContext* context, UINT a,
                                                       UINT b, UINT c, INT d, UINT e) {
    auto original=reinterpret_cast<D3D11DrawIndexedInstancedFn>(D3D11Original(context,20));
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(!g_disableRendering.load())ObservePlayerGpuDraw(context,2,a,b,c,d,e);
#endif
    if (!DropGpuWork(g_suppressedRasterCalls) && original)
        original(context, a, b, c, d, e);
}
void STDMETHODCALLTYPE Hook_D3D11DrawInstanced(ID3D11DeviceContext* context, UINT a, UINT b,
                                                UINT c, UINT d) {
    auto original=reinterpret_cast<D3D11DrawInstancedFn>(D3D11Original(context,21));
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(!g_disableRendering.load())ObservePlayerGpuDraw(context,3,a,b,c,0,d);
#endif
    if (!DropGpuWork(g_suppressedRasterCalls) && original)
        original(context, a, b, c, d);
}
void STDMETHODCALLTYPE Hook_D3D11DrawAuto(ID3D11DeviceContext* context) {
    auto original=reinterpret_cast<D3D11DrawAutoFn>(D3D11Original(context,38));
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(!g_disableRendering.load())ObservePlayerGpuDraw(context,4,0,0,0,0,0);
#endif
    if (!DropGpuWork(g_suppressedRasterCalls) && original)
        original(context);
}
void STDMETHODCALLTYPE Hook_D3D11DrawIndexedInstancedIndirect(ID3D11DeviceContext* context,
                                                               ID3D11Buffer* buffer,
                                                               UINT offset) {
    auto original=reinterpret_cast<D3D11DrawIndexedInstancedIndirectFn>(D3D11Original(context,39));
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(!g_disableRendering.load())ObservePlayerGpuDraw(context,5,offset,0,0,0,0);
#endif
    if (!DropGpuWork(g_suppressedRasterCalls) && original)
        original(context, buffer, offset);
}
void STDMETHODCALLTYPE Hook_D3D11DrawInstancedIndirect(ID3D11DeviceContext* context,
                                                        ID3D11Buffer* buffer, UINT offset) {
    auto original=reinterpret_cast<D3D11DrawInstancedIndirectFn>(D3D11Original(context,40));
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(!g_disableRendering.load())ObservePlayerGpuDraw(context,6,offset,0,0,0,0);
#endif
    if (!DropGpuWork(g_suppressedRasterCalls) && original)
        original(context, buffer, offset);
}
void STDMETHODCALLTYPE Hook_D3D11Dispatch(ID3D11DeviceContext* context, UINT x, UINT y, UINT z) {
    auto original=reinterpret_cast<D3D11DispatchFn>(D3D11Original(context,41));
    if (!DropGpuWork(g_suppressedComputeCalls) && original)
        original(context, x, y, z);
}
void STDMETHODCALLTYPE Hook_D3D11DispatchIndirect(ID3D11DeviceContext* context,
                                                   ID3D11Buffer* buffer, UINT offset) {
    auto original=reinterpret_cast<D3D11DispatchIndirectFn>(D3D11Original(context,42));
    if (!DropGpuWork(g_suppressedComputeCalls) && original)
        original(context, buffer, offset);
}
void STDMETHODCALLTYPE Hook_D3D11CopySubresourceRegion(
        ID3D11DeviceContext* context, ID3D11Resource* destination, UINT destinationSubresource,
        UINT x, UINT y, UINT z, ID3D11Resource* source, UINT sourceSubresource,
        const D3D11_BOX* sourceBox) {
    auto original=reinterpret_cast<D3D11CopySubresourceRegionFn>(D3D11Original(context,46));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, destination, destinationSubresource, x, y, z,
                                         source, sourceSubresource, sourceBox);
}
void STDMETHODCALLTYPE Hook_D3D11CopyResource(ID3D11DeviceContext* context,
                                               ID3D11Resource* destination,
                                               ID3D11Resource* source) {
    auto original=reinterpret_cast<D3D11CopyResourceFn>(D3D11Original(context,47));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, destination, source);
}
void STDMETHODCALLTYPE Hook_D3D11UpdateSubresource(
        ID3D11DeviceContext* context, ID3D11Resource* destination, UINT destinationSubresource,
        const D3D11_BOX* destinationBox, const void* source, UINT rowPitch, UINT depthPitch) {
    auto original=reinterpret_cast<D3D11UpdateSubresourceFn>(D3D11Original(context,48));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, destination, destinationSubresource, destinationBox,
                                     source, rowPitch, depthPitch);
}
void STDMETHODCALLTYPE Hook_D3D11CopyStructureCount(ID3D11DeviceContext* context,
                                                     ID3D11Buffer* destination, UINT offset,
                                                     ID3D11UnorderedAccessView* source) {
    auto original=reinterpret_cast<D3D11CopyStructureCountFn>(D3D11Original(context,49));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, destination, offset, source);
}
void STDMETHODCALLTYPE Hook_D3D11ClearRenderTargetView(ID3D11DeviceContext* context,
                                                        ID3D11RenderTargetView* view,
                                                        const FLOAT color[4]) {
    auto original=reinterpret_cast<D3D11ClearRenderTargetViewFn>(D3D11Original(context,50));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, view, color);
}
void STDMETHODCALLTYPE Hook_D3D11ClearUnorderedAccessViewUint(
        ID3D11DeviceContext* context, ID3D11UnorderedAccessView* view, const UINT values[4]) {
    auto original=reinterpret_cast<D3D11ClearUnorderedAccessViewUintFn>(D3D11Original(context,51));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, view, values);
}
void STDMETHODCALLTYPE Hook_D3D11ClearUnorderedAccessViewFloat(
        ID3D11DeviceContext* context, ID3D11UnorderedAccessView* view, const FLOAT values[4]) {
    auto original=reinterpret_cast<D3D11ClearUnorderedAccessViewFloatFn>(D3D11Original(context,52));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, view, values);
}
void STDMETHODCALLTYPE Hook_D3D11ClearDepthStencilView(ID3D11DeviceContext* context,
                                                        ID3D11DepthStencilView* view, UINT flags,
                                                        FLOAT depth, UINT8 stencil) {
    auto original=reinterpret_cast<D3D11ClearDepthStencilViewFn>(D3D11Original(context,53));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, view, flags, depth, stencil);
}
void STDMETHODCALLTYPE Hook_D3D11GenerateMips(ID3D11DeviceContext* context,
                                               ID3D11ShaderResourceView* view) {
    auto original=reinterpret_cast<D3D11GenerateMipsFn>(D3D11Original(context,54));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, view);
}
void STDMETHODCALLTYPE Hook_D3D11ResolveSubresource(
        ID3D11DeviceContext* context, ID3D11Resource* destination, UINT destinationSubresource,
        ID3D11Resource* source, UINT sourceSubresource, DXGI_FORMAT format) {
    auto original=reinterpret_cast<D3D11ResolveSubresourceFn>(D3D11Original(context,57));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, destination, destinationSubresource, source,
                                      sourceSubresource, format);
}
void STDMETHODCALLTYPE Hook_D3D11ExecuteCommandList(ID3D11DeviceContext* context,
                                                     ID3D11CommandList* commands,
                                                     BOOL restoreState) {
    auto original=reinterpret_cast<D3D11ExecuteCommandListFn>(D3D11Original(context,58));
    if (!DropGpuWork(g_suppressedResourceCalls) && original)
        original(context, commands, restoreState);
}

// Every encountered context vtable keeps its own original implementations.
// No global original is forwarded through a different COM implementation.
void PatchD3D11ContextSlot(ID3D11DeviceContext* context,unsigned index,void* hook,void** original) {
    PatchD3D11OwnedSlot(context,index,hook,original);
}

void PatchD3D11DrawCalls(ID3D11DeviceContext* context) {
    if (!context) return;
    PatchD3D11ContextSlot(context, 12, reinterpret_cast<void*>(&Hook_D3D11DrawIndexed),
                          reinterpret_cast<void**>(&g_origD3D11DrawIndexed));
    PatchD3D11ContextSlot(context, 13, reinterpret_cast<void*>(&Hook_D3D11Draw),
                          reinterpret_cast<void**>(&g_origD3D11Draw));
    PatchD3D11ContextSlot(context, 20, reinterpret_cast<void*>(&Hook_D3D11DrawIndexedInstanced),
                          reinterpret_cast<void**>(&g_origD3D11DrawIndexedInstanced));
    PatchD3D11ContextSlot(context, 21, reinterpret_cast<void*>(&Hook_D3D11DrawInstanced),
                          reinterpret_cast<void**>(&g_origD3D11DrawInstanced));
    PatchD3D11ContextSlot(context, 38, reinterpret_cast<void*>(&Hook_D3D11DrawAuto),
                          reinterpret_cast<void**>(&g_origD3D11DrawAuto));
    PatchD3D11ContextSlot(context, 39,
                          reinterpret_cast<void*>(&Hook_D3D11DrawIndexedInstancedIndirect),
                          reinterpret_cast<void**>(&g_origD3D11DrawIndexedInstancedIndirect));
    PatchD3D11ContextSlot(context, 40,
                          reinterpret_cast<void*>(&Hook_D3D11DrawInstancedIndirect),
                          reinterpret_cast<void**>(&g_origD3D11DrawInstancedIndirect));
    PatchD3D11ContextSlot(context, 41, reinterpret_cast<void*>(&Hook_D3D11Dispatch),
                          reinterpret_cast<void**>(&g_origD3D11Dispatch));
    PatchD3D11ContextSlot(context, 42, reinterpret_cast<void*>(&Hook_D3D11DispatchIndirect),
                          reinterpret_cast<void**>(&g_origD3D11DispatchIndirect));
    PatchD3D11ContextSlot(context, 46,
                          reinterpret_cast<void*>(&Hook_D3D11CopySubresourceRegion),
                          reinterpret_cast<void**>(&g_origD3D11CopySubresourceRegion));
    PatchD3D11ContextSlot(context, 47, reinterpret_cast<void*>(&Hook_D3D11CopyResource),
                          reinterpret_cast<void**>(&g_origD3D11CopyResource));
    PatchD3D11ContextSlot(context, 48, reinterpret_cast<void*>(&Hook_D3D11UpdateSubresource),
                          reinterpret_cast<void**>(&g_origD3D11UpdateSubresource));
    PatchD3D11ContextSlot(context, 49, reinterpret_cast<void*>(&Hook_D3D11CopyStructureCount),
                          reinterpret_cast<void**>(&g_origD3D11CopyStructureCount));
    PatchD3D11ContextSlot(context, 50, reinterpret_cast<void*>(&Hook_D3D11ClearRenderTargetView),
                          reinterpret_cast<void**>(&g_origD3D11ClearRenderTargetView));
    PatchD3D11ContextSlot(context, 51,
                          reinterpret_cast<void*>(&Hook_D3D11ClearUnorderedAccessViewUint),
                          reinterpret_cast<void**>(&g_origD3D11ClearUnorderedAccessViewUint));
    PatchD3D11ContextSlot(context, 52,
                          reinterpret_cast<void*>(&Hook_D3D11ClearUnorderedAccessViewFloat),
                          reinterpret_cast<void**>(&g_origD3D11ClearUnorderedAccessViewFloat));
    PatchD3D11ContextSlot(context, 53,
                          reinterpret_cast<void*>(&Hook_D3D11ClearDepthStencilView),
                          reinterpret_cast<void**>(&g_origD3D11ClearDepthStencilView));
    PatchD3D11ContextSlot(context, 54, reinterpret_cast<void*>(&Hook_D3D11GenerateMips),
                          reinterpret_cast<void**>(&g_origD3D11GenerateMips));
    PatchD3D11ContextSlot(context, 57, reinterpret_cast<void*>(&Hook_D3D11ResolveSubresource),
                          reinterpret_cast<void**>(&g_origD3D11ResolveSubresource));
    PatchD3D11ContextSlot(context, 58, reinterpret_cast<void*>(&Hook_D3D11ExecuteCommandList),
                          reinterpret_cast<void**>(&g_origD3D11ExecuteCommandList));
    const bool installed = g_origD3D11DrawIndexed && g_origD3D11Draw
        && g_origD3D11DrawIndexedInstanced && g_origD3D11DrawInstanced
        && g_origD3D11DrawAuto && g_origD3D11DrawIndexedInstancedIndirect
        && g_origD3D11DrawInstancedIndirect && g_origD3D11Dispatch
        && g_origD3D11DispatchIndirect && g_origD3D11CopySubresourceRegion
        && g_origD3D11CopyResource && g_origD3D11UpdateSubresource
        && g_origD3D11CopyStructureCount && g_origD3D11ClearRenderTargetView
        && g_origD3D11ClearUnorderedAccessViewUint
        && g_origD3D11ClearUnorderedAccessViewFloat
        && g_origD3D11ClearDepthStencilView && g_origD3D11GenerateMips
        && g_origD3D11ResolveSubresource && g_origD3D11ExecuteCommandList;
    if (installed && !g_d3d11DrawHooksInstalled.exchange(true)) {
        DebugLog("D3D11 raster/compute/resource hooks installed; GPU work can be disabled");
    }
}

void EnsureD3D11DrawHooks(IDXGISwapChain* swapChain) {
    if (!swapChain) return;
    ID3D11Device* device = nullptr;
    if (FAILED(swapChain->GetDevice(__uuidof(ID3D11Device),
                                    reinterpret_cast<void**>(&device))) || !device) {
        return;
    }
    ID3D11DeviceContext* context = nullptr;
    PatchD3D11Device(device);
    device->GetImmediateContext(&context);
    PatchD3D11DrawCalls(context);
    if (context) context->Release();
    device->Release();
}

void ReleaseD3D11Cache() {
    if (g_d3d11Staging) { g_d3d11Staging->Release(); g_d3d11Staging = nullptr; }
    if (g_d3d11Context) { g_d3d11Context->Release(); g_d3d11Context = nullptr; }
    if (g_d3d11Device) { g_d3d11Device->Release(); g_d3d11Device = nullptr; }
    g_d3d11StagingW = g_d3d11StagingH = 0;
    g_d3d11StagingFormat = DXGI_FORMAT_UNKNOWN;
}

uint32_t DxgiFormatToBridge(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_B8G8R8A8_UNORM:
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return 0;
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return 1;
        case DXGI_FORMAT_R10G10B10A2_UNORM: return 2;
        default: return static_cast<uint32_t>(fmt);
    }
}

void CaptureD3D11(IDXGISwapChain* swapChain) {
    if (!g_captureEnabled.load() || !swapChain) return;
    PlayerCaptureAttempt captureAttempt;
    static unsigned captureCalls = 0;
    static unsigned writtenFrames = 0;
    unsigned callIndex = captureCalls++;
    bool logNow = (callIndex % 300) == 0;
    AcquireSRWLockExclusive(&g_d3d11Lock);

    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    HRESULT hr = swapChain->GetDevice(__uuidof(ID3D11Device), reinterpret_cast<void**>(&device));
    if (FAILED(hr) || !device) {
        if (logNow) {
            DebugLog("D3D11 GetDevice failed hr=0x%08X device=%p",
                     static_cast<unsigned>(hr), reinterpret_cast<void*>(device));
        }
        ReleaseSRWLockExclusive(&g_d3d11Lock);
        return;
    }
    device->GetImmediateContext(&context);
    PatchD3D11DrawCalls(context);

    ID3D11Texture2D* back = nullptr;
    hr = swapChain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&back));
    if (FAILED(hr) || !back) {
        if (logNow) {
            DebugLog("D3D11 GetBuffer failed hr=0x%08X back=%p",
                     static_cast<unsigned>(hr), reinterpret_cast<void*>(back));
        }
        if (context) context->Release();
        device->Release();
        ReleaseSRWLockExclusive(&g_d3d11Lock);
        return;
    }

    D3D11_TEXTURE2D_DESC desc{};
    back->GetDesc(&desc);
    if (g_d3d11Staging && (g_d3d11StagingW != desc.Width || g_d3d11StagingH != desc.Height ||
                           g_d3d11StagingFormat != desc.Format)) {
        g_d3d11Staging->Release();
        g_d3d11Staging = nullptr;
    }
    if (!g_d3d11Staging) {
        D3D11_TEXTURE2D_DESC sdesc{};
        sdesc.Width = desc.Width;
        sdesc.Height = desc.Height;
        sdesc.MipLevels = 1;
        sdesc.ArraySize = 1;
        sdesc.Format = desc.Format;
        sdesc.SampleDesc.Count = 1;
        sdesc.Usage = D3D11_USAGE_STAGING;
        sdesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        HRESULT createHr = device->CreateTexture2D(&sdesc, nullptr, &g_d3d11Staging);
        if (FAILED(createHr) || !g_d3d11Staging) {
            if (logNow) {
                DebugLog("D3D11 CreateTexture2D staging failed hr=0x%08X %ux%u fmt=%u",
                         static_cast<unsigned>(createHr), desc.Width, desc.Height,
                         static_cast<unsigned>(desc.Format));
            }
        } else {
            g_d3d11StagingW = desc.Width;
            g_d3d11StagingH = desc.Height;
            g_d3d11StagingFormat = desc.Format;
        }
    }

    if (context && g_d3d11Staging) {
        context->CopyResource(g_d3d11Staging, back);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        hr = context->Map(g_d3d11Staging, 0, D3D11_MAP_READ, 0, &mapped);
        if (SUCCEEDED(hr)) {
            bool ok = WriteFrame(static_cast<const uint8_t*>(mapped.pData), desc.Width, desc.Height,
                                 mapped.RowPitch, DxgiFormatToBridge(desc.Format));
            captureAttempt.succeeded=ok;
            if ((writtenFrames++ % 300) == 0 || !ok) {
                DebugLog("D3D11 frame written=%d %ux%u stride=%d fmt=%u",
                         ok ? 1 : 0, desc.Width, desc.Height,
                         static_cast<int>(mapped.RowPitch),
                         static_cast<unsigned>(desc.Format));
            }
            context->Unmap(g_d3d11Staging, 0);
        } else if (logNow) {
            DebugLog("D3D11 Map staging failed hr=0x%08X", static_cast<unsigned>(hr));
        }
    } else if (logNow) {
        DebugLog("D3D11 capture skipped context=%p staging=%p",
                 reinterpret_cast<void*>(context), reinterpret_cast<void*>(g_d3d11Staging));
    }

    back->Release();
    if (context) context->Release();
    device->Release();
    ReleaseSRWLockExclusive(&g_d3d11Lock);
}

HRESULT WINAPI Hook_DxgiPresent(IDXGISwapChain* swapChain, UINT sync, UINT flags) {
    static unsigned presentCalls = 0;
    if ((presentCalls++ % 600) == 0) {
        DebugLog("DXGI Present hook called, calls=%u swapChain=%p suppressed=%llu/%llu/%llu",
                 presentCalls, reinterpret_cast<void*>(swapChain),
                 g_suppressedRasterCalls.load(std::memory_order_relaxed),
                 g_suppressedComputeCalls.load(std::memory_order_relaxed),
                 g_suppressedResourceCalls.load(std::memory_order_relaxed));
    }
    promoter_session::TickBootstrapOnConfiguredThread();
    // The draw hooks exist to drop GPU work for a headless run.  Install them
    // only while that is actually wanted.  An unattended run sends
    // suppress_present from its first control command, while a run meant to be
    // watched never sets it and must keep a working render pipeline: patching
    // the draw path for a run nobody suppresses leaves every frame black,
    // because a swallowed draw is not counted and Present keeps being called.
    if (g_suppressPresent.load() || g_disableRendering.load()) {
        EnsureD3D11DrawHooks(swapChain);
    }
    // DXGI_PRESENT_TEST asks about occlusion; it does not present a new frame.
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if(!(flags & DXGI_PRESENT_TEST))ObservePlayerGpuPresent();
#endif
    if(!(flags & DXGI_PRESENT_TEST))CaptureD3D11(swapChain);
    if (g_suppressPresent.load()) {
        if (g_disableRendering.load()) {
#ifdef COH2_FASTSIM_ENABLE
            if (!fastsim_burst::NoSleepEnabled()) {
                g_origSleep(1);
            }
#elif defined(COH2AILAB_SESSION_LOOP)
            // A 33ms wall-clock delay capped the accelerated simulation at
            // about three times real time. Yield briefly without tying the
            // battle engine to a human display refresh rate.
            g_origSleep(1);
#else
            // SCAR sim_multiplier controls native simulation independently of
            // the bridge virtual clock (which stays at 1x). The same short
            // physical yield as SESSION_LOOP avoids a 33 ms presentation cap.
            g_origSleep(1);
#endif
        }
        return S_OK;
    }
    if (g_origDxgiPresent) {
#ifdef COH2_FASTSIM_ENABLE
        if ((flags & DXGI_PRESENT_TEST) && fastsim_burst::g_noSleep.load(std::memory_order_relaxed)) {
            return S_OK;
        }
#endif
        const HRESULT result=g_origDxgiPresent(swapChain,sync,flags);
        if(flags & DXGI_PRESENT_TEST) {
            static unsigned traceCount=0;
            static ULONGLONG last=0;
            const auto now=GetTickCount64();
            if(traceCount<64 && (!last || now-last>=2000 || result!=S_OK)) {
                ++traceCount;last=now;
                DebugLog("dxgi_test_result_v1 sample=%u pid=%lu tid=%lu swapchain=%p sync=%u flags=%u suppress_present=%u result=0x%08X",
                    traceCount,GetCurrentProcessId(),GetCurrentThreadId(),swapChain,sync,flags,g_suppressPresent.load()?1u:0u,static_cast<unsigned>(result));
            }
        }
        return result;
    }
    return S_OK;
}

HRESULT WINAPI Hook_D3D11Create(IDXGIAdapter* adapter, D3D_DRIVER_TYPE driverType, HMODULE software,
                                UINT flags, const D3D_FEATURE_LEVEL* levels, UINT numLevels,
                                UINT sdk, const DXGI_SWAP_CHAIN_DESC* desc, IDXGISwapChain** swapChain,
                                ID3D11Device** device, D3D_FEATURE_LEVEL* featureLevel,
                                ID3D11DeviceContext** immediateContext) {
    if (!g_origD3D11Create) {
        HMODULE h = GetModuleHandleA("d3d11.dll");
        if (h) {
            g_origD3D11Create = reinterpret_cast<D3D11CreateDeviceAndSwapChainFn>(
                static_cast<void*>(GetProcAddress(h, "D3D11CreateDeviceAndSwapChain")));
        }
    }
    HRESULT hr = E_FAIL;
    if (g_origD3D11Create) {
        hr = g_origD3D11Create(adapter, driverType, software, flags, levels, numLevels, sdk, desc,
                               swapChain, device, featureLevel, immediateContext);
    }
    DebugLog("D3D11CreateDeviceAndSwapChain called hr=0x%08X swapChain=%p",
             static_cast<unsigned>(hr),
             reinterpret_cast<void*>(swapChain && *swapChain ? *swapChain : nullptr));
    if (SUCCEEDED(hr) && swapChain && *swapChain && !g_origDxgiPresent) {
        bool ok = PatchVtable(*swapChain, kDxgiSwapChainPresentVtableIndex,
                              reinterpret_cast<void*>(&Hook_DxgiPresent),
                              reinterpret_cast<void**>(&g_origDxgiPresent));
        DebugLog("DXGI Present vtable patch ok=%d orig=%p", ok ? 1 : 0,
                 reinterpret_cast<void*>(g_origDxgiPresent));
    }
    if (SUCCEEDED(hr) && device && *device) {
        PatchD3D11Device(*device);
    }
    if (SUCCEEDED(hr) && immediateContext && *immediateContext) {
        PatchD3D11DrawCalls(*immediateContext);
    }
    return hr;
}

HRESULT WINAPI Hook_D3D11CreateDevice(
    IDXGIAdapter* adapter, D3D_DRIVER_TYPE driverType, HMODULE software,
    UINT flags, const D3D_FEATURE_LEVEL* levels, UINT numLevels,
    UINT sdkVersion, ID3D11Device** device, D3D_FEATURE_LEVEL* featureLevel,
    ID3D11DeviceContext** immediateContext) {
    if (!g_origD3D11CreateDevice) {
        HMODULE h = GetModuleHandleA("d3d11.dll");
        if (h) {
            g_origD3D11CreateDevice = reinterpret_cast<D3D11CreateDeviceFn>(
                static_cast<void*>(GetProcAddress(h, "D3D11CreateDevice")));
        }
    }
    HRESULT hr = E_FAIL;
    if (g_origD3D11CreateDevice) {
        hr = g_origD3D11CreateDevice(adapter, driverType, software, flags, levels, numLevels,
                                     sdkVersion, device, featureLevel, immediateContext);
    }
    DebugLog("D3D11CreateDevice called hr=0x%08X device=%p context=%p",
             static_cast<unsigned>(hr),
             reinterpret_cast<void*>(device && *device ? *device : nullptr),
             reinterpret_cast<void*>(immediateContext && *immediateContext ? *immediateContext : nullptr));
    if (SUCCEEDED(hr) && device && *device) {
        PatchD3D11Device(*device);
        PatchDxgiFactoryFromDevice(*device);
    }
    if (SUCCEEDED(hr) && immediateContext && *immediateContext) {
        PatchD3D11DrawCalls(*immediateContext);
    }
    return hr;
}

void PatchSwapChainPresent(IDXGISwapChain* swapChain) {
    if (swapChain && !g_origDxgiPresent) {
        bool ok = PatchVtable(swapChain, kDxgiSwapChainPresentVtableIndex,
                              reinterpret_cast<void*>(&Hook_DxgiPresent),
                              reinterpret_cast<void**>(&g_origDxgiPresent));
        DebugLog("Factory path: DXGI Present vtable patch ok=%d orig=%p", ok ? 1 : 0,
                 reinterpret_cast<void*>(g_origDxgiPresent));
    }
}

void PatchFactoryCreateSwapChain(void* factoryObject) {
    if (!factoryObject || g_origFactoryCreateSwapChain) return;
    bool ok = PatchVtable(factoryObject, kDxgiFactoryCreateSwapChainVtableIndex,
                          reinterpret_cast<void*>(&Hook_FactoryCreateSwapChain),
                          reinterpret_cast<void**>(&g_origFactoryCreateSwapChain));
    DebugLog("IDXGIFactory CreateSwapChain vtable patch ok=%d orig=%p", ok ? 1 : 0,
             reinterpret_cast<void*>(g_origFactoryCreateSwapChain));
}

void PatchFactory2ForHwnd(void* factoryObject) {
    if (!factoryObject || g_origFactoryCreateSwapChainForHwnd) return;
    IUnknown* unk = reinterpret_cast<IUnknown*>(factoryObject);
    IDXGIFactory2* factory2 = nullptr;
    HRESULT hr = unk->QueryInterface(__uuidof(IDXGIFactory2), reinterpret_cast<void**>(&factory2));
    if (SUCCEEDED(hr) && factory2) {
        bool ok = PatchVtable(factory2, kDxgiFactory2CreateSwapChainForHwndVtableIndex,
                              reinterpret_cast<void*>(&Hook_FactoryCreateSwapChainForHwnd),
                              reinterpret_cast<void**>(&g_origFactoryCreateSwapChainForHwnd));
        DebugLog("IDXGIFactory2 QI CreateSwapChainForHwnd vtable patch ok=%d orig=%p",
                 ok ? 1 : 0, reinterpret_cast<void*>(g_origFactoryCreateSwapChainForHwnd));
        factory2->Release();
    }
}

void PatchDxgiFactoryFromDevice(ID3D11Device* device) {
    if (!device) return;
    IDXGIDevice* dxgiDevice = nullptr;
    HRESULT hr = device->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void**>(&dxgiDevice));
    if (FAILED(hr) || !dxgiDevice) {
        DebugLog("D3D11 device QI IDXGIDevice failed hr=0x%08X", static_cast<unsigned>(hr));
        return;
    }
    IDXGIAdapter* adapter = nullptr;
    hr = dxgiDevice->GetAdapter(&adapter);
    if (FAILED(hr) || !adapter) {
        DebugLog("IDXGIDevice GetAdapter failed hr=0x%08X", static_cast<unsigned>(hr));
        dxgiDevice->Release();
        return;
    }
    IDXGIFactory* factory = nullptr;
    hr = adapter->GetParent(__uuidof(IDXGIFactory), reinterpret_cast<void**>(&factory));
    if (SUCCEEDED(hr) && factory) {
        DebugLog("D3D11 device adapter parent factory=%p", reinterpret_cast<void*>(factory));
        PatchFactoryCreateSwapChain(factory);
        PatchFactory2ForHwnd(factory);
        factory->Release();
    } else {
        DebugLog("IDXGIAdapter GetParent(IDXGIFactory) failed hr=0x%08X", static_cast<unsigned>(hr));
    }
    adapter->Release();
    dxgiDevice->Release();
}

HRESULT WINAPI Hook_FactoryCreateSwapChain(IDXGIFactory* factory, IUnknown* device,
                                           DXGI_SWAP_CHAIN_DESC* desc, IDXGISwapChain** swapChain) {
    HRESULT hr = E_FAIL;
    if (g_origFactoryCreateSwapChain) {
        hr = g_origFactoryCreateSwapChain(factory, device, desc, swapChain);
    }
    DebugLog("Factory CreateSwapChain called hr=0x%08X swapChain=%p",
             static_cast<unsigned>(hr),
             reinterpret_cast<void*>(swapChain && *swapChain ? *swapChain : nullptr));
    if (SUCCEEDED(hr)) {
        PatchSwapChainPresent(swapChain ? *swapChain : nullptr);
    }
    return hr;
}

HRESULT WINAPI Hook_CreateDxgiFactory(REFIID riid, void** ppFactory) {
    if (!g_origCreateDxgiFactory) {
        HMODULE h = GetModuleHandleA("dxgi.dll");
        if (h) {
            g_origCreateDxgiFactory = reinterpret_cast<CreateDxgiFactoryFn>(
                static_cast<void*>(GetProcAddress(h, "CreateDXGIFactory")));
        }
    }
    HRESULT hr = E_FAIL;
    if (g_origCreateDxgiFactory) {
        hr = g_origCreateDxgiFactory(riid, ppFactory);
    }
    DebugLog("CreateDXGIFactory called hr=0x%08X factory=%p",
             static_cast<unsigned>(hr),
             reinterpret_cast<void*>(ppFactory && *ppFactory ? *ppFactory : nullptr));
    if (SUCCEEDED(hr) && ppFactory && *ppFactory) {
        PatchFactoryCreateSwapChain(*ppFactory);
        PatchFactory2ForHwnd(*ppFactory);
    }
    return hr;
}

HRESULT WINAPI Hook_CreateDxgiFactory1(REFIID riid, void** ppFactory) {
    if (!g_origCreateDxgiFactory1) {
        HMODULE h = GetModuleHandleA("dxgi.dll");
        if (h) {
            g_origCreateDxgiFactory1 = reinterpret_cast<CreateDxgiFactoryFn>(
                static_cast<void*>(GetProcAddress(h, "CreateDXGIFactory1")));
        }
    }
    HRESULT hr = E_FAIL;
    if (g_origCreateDxgiFactory1) {
        hr = g_origCreateDxgiFactory1(riid, ppFactory);
    }
    DebugLog("CreateDXGIFactory1 called hr=0x%08X factory=%p",
             static_cast<unsigned>(hr),
             reinterpret_cast<void*>(ppFactory && *ppFactory ? *ppFactory : nullptr));
    if (SUCCEEDED(hr) && ppFactory && *ppFactory) {
        PatchFactoryCreateSwapChain(*ppFactory);
        PatchFactory2ForHwnd(*ppFactory);
    }
    return hr;
}




HRESULT WINAPI Hook_CreateDxgiFactory2(UINT flags, REFIID riid, void** ppFactory) {
    if (!g_origCreateDxgiFactory2) {
        HMODULE h = GetModuleHandleA("dxgi.dll");
        if (h) {
            g_origCreateDxgiFactory2 = reinterpret_cast<CreateDxgiFactory2Fn>(
                static_cast<void*>(GetProcAddress(h, "CreateDXGIFactory2")));
        }
    }
    HRESULT hr = E_FAIL;
    if (g_origCreateDxgiFactory2) {
        hr = g_origCreateDxgiFactory2(flags, riid, ppFactory);
    }
    DebugLog("CreateDXGIFactory2 called flags=0x%X hr=0x%08X factory=%p",
             flags, static_cast<unsigned>(hr),
             reinterpret_cast<void*>(ppFactory && *ppFactory ? *ppFactory : nullptr));
    if (SUCCEEDED(hr) && ppFactory && *ppFactory) {
        PatchFactoryCreateSwapChain(*ppFactory);
        PatchFactory2ForHwnd(*ppFactory);
    }
    return hr;
}

HRESULT WINAPI Hook_FactoryCreateSwapChainForHwnd(
    IDXGIFactory2* factory, IUnknown* device, HWND hwnd,
    const DXGI_SWAP_CHAIN_DESC1* desc, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fullscreenDesc,
    IDXGIOutput* restrictToOutput, IDXGISwapChain1** swapChain) {
    HRESULT hr = E_FAIL;
    if (g_origFactoryCreateSwapChainForHwnd) {
        hr = g_origFactoryCreateSwapChainForHwnd(factory, device, hwnd, desc, fullscreenDesc,
                                                 restrictToOutput, swapChain);
    }
    DebugLog("Factory CreateSwapChainForHwnd called hr=0x%08X swapChain=%p",
             static_cast<unsigned>(hr),
             reinterpret_cast<void*>(swapChain && *swapChain ? static_cast<IDXGISwapChain*>(*swapChain) : nullptr));
    if (SUCCEEDED(hr) && swapChain && *swapChain) {
        PatchSwapChainPresent(static_cast<IDXGISwapChain*>(*swapChain));
    }
    return hr;
}



void InstallD3D11Hook() {
    int n = PatchGraphicsIat("d3d11.dll", "D3D11CreateDeviceAndSwapChain",
                             reinterpret_cast<void*>(&Hook_D3D11Create),
                             reinterpret_cast<void**>(&g_origD3D11Create));
    DebugLog("D3D11CreateDeviceAndSwapChain iat patches=%d orig=%p", n,
             reinterpret_cast<void*>(g_origD3D11Create));
#ifndef COH2AILAB_SKIP_D3D11_DEVICE_HOOK
    n = PatchGraphicsIat("d3d11.dll", "D3D11CreateDevice",
                         reinterpret_cast<void*>(&Hook_D3D11CreateDevice),
                         reinterpret_cast<void**>(&g_origD3D11CreateDevice));
    DebugLog("D3D11CreateDevice iat patches=%d orig=%p", n,
             reinterpret_cast<void*>(g_origD3D11CreateDevice));
#else
    DebugLog("D3D11CreateDevice IAT hook skipped for capability bridge");
#endif
    n = PatchGraphicsIat("dxgi.dll", "CreateDXGIFactory",
                         reinterpret_cast<void*>(&Hook_CreateDxgiFactory),
                         reinterpret_cast<void**>(&g_origCreateDxgiFactory));
    DebugLog("CreateDXGIFactory iat patches=%d orig=%p", n,
             reinterpret_cast<void*>(g_origCreateDxgiFactory));
    n = PatchGraphicsIat("dxgi.dll", "CreateDXGIFactory1",
                         reinterpret_cast<void*>(&Hook_CreateDxgiFactory1),
                         reinterpret_cast<void**>(&g_origCreateDxgiFactory1));
    DebugLog("CreateDXGIFactory1 iat patches=%d orig=%p", n,
             reinterpret_cast<void*>(g_origCreateDxgiFactory1));
    n = PatchGraphicsIat("dxgi.dll", "CreateDXGIFactory2",
                         reinterpret_cast<void*>(&Hook_CreateDxgiFactory2),
                         reinterpret_cast<void**>(&g_origCreateDxgiFactory2));
    DebugLog("CreateDXGIFactory2 iat patches=%d orig=%p", n,
             reinterpret_cast<void*>(g_origCreateDxgiFactory2));
}

// ---------------------------------------------------------------------------
// 控制管道
// ---------------------------------------------------------------------------
double ExtractNumber(const char* s, const char* key, double defValue) {
    const char* p = std::strstr(s, key);
    if (!p) return defValue;
    p += std::strlen(key);
    while (*p == ':' || *p == ' ' || *p == '\t' || *p == '"') ++p;
    return std::strtod(p, nullptr);
}

bool ExtractBool(const char* s, const char* key, bool defValue) {
    const char* p = std::strstr(s, key);
    if (!p) return defValue;
    p += std::strlen(key);
    while (*p == ':' || *p == ' ' || *p == '\t' || *p == '"') ++p;
    if (std::strncmp(p, "true", 4) == 0 || std::strncmp(p, "True", 4) == 0 || std::strncmp(p, "1", 1) == 0) {
        return true;
    }
    if (std::strncmp(p, "false", 5) == 0 || std::strncmp(p, "False", 5) == 0 || std::strncmp(p, "0", 1) == 0) {
        return false;
    }
    return defValue;
}

bool ExtractString(const char* s, const char* key, char* destination,
                   size_t capacity) {
    if (!s || !key || !destination || capacity == 0) return false;
    destination[0] = '\0';
    const char* p = std::strstr(s, key);
    if (!p) return false;
    p += std::strlen(key);
    // Skip the closing key quote and optional whitespace, then the colon.
    while (*p == '"' || *p == ' ' || *p == '\t') ++p;
    if (*p != ':') return false;
    ++p;
    while (*p == '"' || *p == ' ' || *p == '\t') ++p;
    const char* end = std::strchr(p, '"');
    if (!end) return false;
    const size_t length = static_cast<size_t>(end - p);
    if (length + 1 > capacity) return false;
    std::memcpy(destination, p, length);
    destination[length] = '\0';
    return true;
}

void HandleCommand(const char* cmd) {
    if (!cmd) return;
#ifdef COH2AILAB_PLAYER_UI_TRACE
    if (std::strstr(cmd, "player_ui_trace")) {
        if (ExtractBool(cmd, "enabled", false)) {
            char root[MAX_PATH]{};
            ExtractString(cmd,"log_root",root,sizeof(root));
            DebugLog("private UI trace started=%d", StartPlayerUiTrace(reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr)),root) ? 1 : 0);
        } else StopPlayerUiTrace();
        return;
    }
#endif
    if (std::strstr(cmd, "owned_commander_select")) {
        const double playerId = ExtractNumber(cmd, "player_id", 0.0);
        if (std::isfinite(playerId) && playerId == std::floor(playerId) && playerId > 1000 && playerId < 65536)
            promoter_session::RequestOwnedCommander(static_cast<uint32_t>(playerId));
    } else if (std::strstr(cmd, "session_bootstrap")) {
        const DWORD executionThreadId = static_cast<DWORD>(
            std::max(0.0, ExtractNumber(cmd, "execution_thread_id", 0.0)));
        promoter_session::RequestBootstrap(executionThreadId);
    } else if (std::strstr(cmd, "restart_match")) {
        char scenario[192]{};
        ExtractString(cmd, "scenario", scenario, sizeof(scenario));
        promoter_session::RequestRestart(scenario);
    } else if (std::strstr(cmd, "\"speed\"") || std::strstr(cmd, "speed")) {
        double v = ExtractNumber(cmd, "value", 1.0);
        SetSpeedInternal(v);
    } else if (std::strstr(cmd, "disable_rendering")) {
        const bool disabled = ExtractBool(cmd, "enabled", false);
        // Headless training deliberately cannot re-enable rendering in the
        // same process: additional context vtables may have been patched after
        // startup and are safe only while GPU submissions stay suppressed.
        if (disabled) {
            g_disableRendering.store(true, std::memory_order_release);
        } else if (g_disableRendering.load(std::memory_order_acquire)) {
            DebugLog("render draw submission re-enable ignored after headless lock");
        }
        DebugLog("render draw submission disabled=%d",
                 g_disableRendering.load(std::memory_order_acquire) ? 1 : 0);
    } else if (std::strstr(cmd, "capture")) {
        bool enabled = ExtractBool(cmd, "enabled", true);
        char privateHistory[8]{};
        const bool prepareOnly = ExtractBool(cmd, "prepare_only", false) &&
            GetEnvironmentVariableA("COH2AILAB_PLAYER_FRAME_HISTORY_V24", privateHistory, sizeof(privateHistory)) == 1 &&
            privateHistory[0] == '1';
        if ((enabled || prepareOnly) && !g_frameMappingCreated.load()) {
            const bool created = CreateFrameMapping(kDefaultSlotCount, g_frameSlotBytes);
            g_frameMappingCreated.store(created);
            enabled = enabled && created;
            DebugLog("lazy frame mapping created=%d slotBytes=%lu", created ? 1 : 0,
                     static_cast<unsigned long>(g_frameSlotBytes));
        }
        if (!prepareOnly) g_captureEnabled.store(enabled);
    } else if (std::strstr(cmd, "suppress_present")) {
        g_suppressPresent.store(ExtractBool(cmd, "enabled", false));
    } else if (std::strstr(cmd, "prevent_quit")) {
        const bool enabled = ExtractBool(cmd, "enabled", false);
        g_blockQuit.store(enabled, std::memory_order_release);
        DebugLog("prevent_quit enabled=%d", enabled ? 1 : 0);
    } else if (std::strstr(cmd, "shutdown")) {
#ifdef COH2AILAB_PLAYER_UI_TRACE
        StopPlayerUiTrace();
#endif
#ifdef COH2AILAB_COMMAND_CAPTURE
        // Persist and disarm before the process goes away, so the captured
        // stream can be cross-checked against the same match's replay.
        {
            const uint64_t captured = CommandCaptureCount();
            const uint64_t written =
                FlushCommandCapture(L"promoter_ai_commands.jsonl");
            UninstallCommandCapture();
            DebugLog("command capture flushed captured=%llu written=%llu",
                     static_cast<unsigned long long>(captured),
                     static_cast<unsigned long long>(written));
        }
#endif
        g_running.store(false);
    }
}

DWORD WINAPI TerminalClockThread(LPVOID) {
    // End-of-match statistics can block the main frame before its next QPC.
    // This thread observes the terminal scalar only; it never calls game code.
    while (g_running.load()) {
        RelaxTerminalClock();
        g_origSleep(25);
    }
    return 0;
}

DWORD WINAPI ControlThread(LPVOID) {
    char pipeName[128]{};
    std::snprintf(pipeName, sizeof(pipeName), "\\\\.\\pipe\\%s%lu",
                  COH2AILAB_CONTROL_PIPE_PREFIX, GetCurrentProcessId());

    // 初始化调试日志路径：优先 COH2AILAB_LOG_DIR，否则写入系统临时目录。
    char logDir[4096]{};
    DWORD dirLen = GetEnvironmentVariableA("COH2AILAB_LOG_DIR", logDir, sizeof(logDir));
    if (dirLen == 0 || dirLen >= sizeof(logDir)) {
        dirLen = GetTempPathA(sizeof(logDir), logDir);
    }
    if (dirLen > 0 && dirLen < sizeof(logDir)) {
        if (logDir[dirLen - 1] != '\\' && logDir[dirLen - 1] != '/') {
            logDir[dirLen++] = '\\';
            logDir[dirLen] = '\0';
        }
        std::snprintf(g_logPath, sizeof(g_logPath), "%scoh2_frame_bridge_%lu.log", logDir, GetCurrentProcessId());
    }
    DebugLog("DLL control thread started. pid=%lu", GetCurrentProcessId());
    promoter_session::SetLogger(&DebugLog);
#ifdef COH2AILAB_FAULT_TRACE
    InstallRuntimeFaultTrace(&DebugLog);
#endif

    char envBuf[64]{};
    if (GetEnvironmentVariableA("COH2AILAB_FRAME_MAX_BYTES", envBuf, sizeof(envBuf)) > 0) {
        long long v = std::atoll(envBuf);
        if (v > 0 && v < (1ll << 31)) g_frameSlotBytes = static_cast<uint32_t>(v);
    }
    DebugLog("frame capture idle; mapping will be allocated only on explicit enable");
    TimeInitLocked();
    InstallSpeedHooks();
    InstallQuitHooks();
#ifdef COH2AILAB_SESSION_LOOP
    InstallLoopOfflineBoundary();
#endif
    InstallD3D9Hook();
    InstallD3D11Hook();
#ifdef COH2_FASTSIM_ENABLE
    fastsim_burst::Install(&DebugLog, g_origQpc);
#endif
    DebugLog("hooks installed");
#ifdef COH2AILAB_SESSION_LOOP
    HANDLE clockThread = CreateThread(nullptr, 0, TerminalClockThread, nullptr, 0, nullptr);
    if (clockThread) CloseHandle(clockThread);
#endif

#ifdef COH2AILAB_COMMAND_CAPTURE
    // Record-only capture of AICommandSender::Send(AICommand*, bool) at RVA
    // 0x1044050.  Native skirmish AI bypasses the SCAR bindings and funnels its
    // queued decisions through this sender; the hook records the AICommand object
    // and owner without touching argument registers or the execution path.
    {
        HMODULE game = GetModuleBase(L"RelicCoH2.exe");
        const bool armed = InstallCommandCapture(reinterpret_cast<uintptr_t>(game));
        DebugLog("command capture armed=%d base=%p rva=0x%llx", armed ? 1 : 0,
                 reinterpret_cast<void*>(game),
                 static_cast<unsigned long long>(kCommandIssueRva));
    }
#endif

    std::deque<std::pair<std::string,std::string>> controlReceipts;
    while (g_running.load()) {
        HANDLE pipe = CreateNamedPipeA(pipeName, PIPE_ACCESS_DUPLEX,
                                       PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT,
                                       1, 4096, 4096, 1000, nullptr);
        if (pipe == INVALID_HANDLE_VALUE) {
            DebugLog("control pipe create failed error=%lu", GetLastError());
            Sleep(100);
            continue;
        }
        if (!ConnectNamedPipe(pipe, nullptr)) {
            if (GetLastError() != ERROR_PIPE_CONNECTED) {
                DebugLog("control pipe connect failed error=%lu", GetLastError());
                CloseHandle(pipe);
                continue;
            }
        }
        char buffer[4096]{};
        DWORD read = 0;
        while (g_running.load() && ReadFile(pipe, buffer, sizeof(buffer) - 1, &read, nullptr) && read > 0) {

            buffer[read] = '\0';
            char token[64]{},operation[64]{};
            const bool requested=ExtractString(buffer,"control_receipt_token",token,sizeof(token));
            if(!requested) { HandleCommand(buffer); continue; }
            bool tokenValid=std::strlen(token)==32;
            for(const char* p=token;*p;++p) tokenValid=tokenValid && ((*p>='0' && *p<='9') || (*p>='a' && *p<='f'));
            const bool operationValid=ExtractString(buffer,"cmd",operation,sizeof(operation)) &&
                (std::strcmp(operation,"capture")==0 || std::strcmp(operation,"suppress_present")==0 ||
                 std::strcmp(operation,"disable_rendering")==0 || std::strcmp(operation,"speed")==0 ||
                 std::strcmp(operation,"session_bootstrap")==0 || std::strcmp(operation,"restart_match")==0 ||
                 std::strcmp(operation,"prevent_quit")==0 || std::strcmp(operation,"shutdown")==0 ||
                 std::strcmp(operation,"owned_commander_select")==0
#ifdef COH2AILAB_PLAYER_UI_TRACE
                 || std::strcmp(operation,"player_ui_trace")==0 || std::strcmp(operation,"live_ui_v88")==0
#endif
                 );
            if(!tokenValid || !operationValid) {
                DebugLog("control_receipt_v2 rejected token_or_operation");
                break;
            }
            std::string response;
            for(const auto& stored:controlReceipts) if(stored.first==token) { response=stored.second;break; }
            if(response.empty()
#ifdef COH2AILAB_PLAYER_UI_TRACE
               && std::strcmp(operation,"live_ui_v88")==0
#else
               && false
#endif
            ) {
#ifdef COH2AILAB_PLAYER_UI_TRACE
                const double seq=ExtractNumber(buffer,"source_sequence",0),index=ExtractNumber(buffer,"provider_index",0);
                const bool integral=std::isfinite(seq)&&seq==std::floor(seq)&&seq>0&&seq<9007199254740992.0&&
                    std::isfinite(index)&&index==std::floor(index)&&index>=0&&index<4096;
                const bool queued=integral&&QueueLiveUiRequestV88(token,buffer,(uint64_t)seq,(unsigned)index);
                char ack[768]{};
                std::snprintf(ack,sizeof(ack),"{\"protocol\":\"native-control-receipt-v2\",\"pid\":%lu,\"token\":\"%s\",\"cmd\":\"live_ui_v88\",\"queued\":%s,\"applied\":false,\"after_frame_required\":true}\n",GetCurrentProcessId(),token,queued?"true":"false");
                response=ack;controlReceipts.emplace_back(token,response);
#endif
            }
            if(response.empty()) {
                HandleCommand(buffer);
                bool applied=true;
                const char* uiState="";
#ifdef COH2AILAB_PLAYER_UI_TRACE
                uiState=PlayerUiTraceActive()?",\"player_ui_trace_enabled\":true":",\"player_ui_trace_enabled\":false";
                if(std::strcmp(operation,"player_ui_trace")==0)
                    applied=PlayerUiTraceActive()==ExtractBool(buffer,"enabled",false);
#endif
                char ack[768]{};
                std::snprintf(ack,sizeof(ack),"{\"protocol\":\"native-control-receipt-v2\",\"pid\":%lu,\"token\":\"%s\",\"cmd\":\"%s\",\"applied\":%s,\"suppress_present\":%s,\"disable_rendering\":%s,\"capture_enabled\":%s%s}\n",
                    GetCurrentProcessId(),token,operation,applied?"true":"false",g_suppressPresent.load()?"true":"false",
                    g_disableRendering.load()?"true":"false",g_captureEnabled.load()?"true":"false",uiState);
                response=ack;
                controlReceipts.emplace_back(token,response);
                if(controlReceipts.size()>64) controlReceipts.pop_front();
                DebugLog("control_receipt_v2 applied token=%s cmd=%s suppress_present=%u disable_rendering=%u capture_enabled=%u",
                    token,operation,g_suppressPresent.load()?1u:0u,g_disableRendering.load()?1u:0u,g_captureEnabled.load()?1u:0u);
            } else DebugLog("control_receipt_v2 deduplicated token=%s cmd=%s",token,operation);
            DWORD written=0;
            if(!WriteFile(pipe,response.data(),static_cast<DWORD>(response.size()),&written,nullptr) || written!=response.size())
                DebugLog("control_receipt_v2 write failed error=%lu token=%s",GetLastError(),token);

        }
        // Legacy probes read no response; receipt-v2 clients keep the connection
        // until their exact command has been applied and acknowledged. In
        // particular, wait_for_bridge() opens and closes it without writing.
        // FlushFileBuffers on that zero-byte probe can wait indefinitely for
        // a client read and prevents the next pipe instance from appearing.
        DisconnectNamedPipe(pipe);
        CloseHandle(pipe);
    }
    return 0;
}

}  // namespace

BOOL APIENTRY DllMain(HMODULE hModule, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hModule);
        CreateThread(nullptr, 0, ControlThread, nullptr, 0, nullptr);
    } else if (reason == DLL_PROCESS_DETACH) {
        g_running.store(false);
        ReleaseD3D11Cache();
        CloseFrameMapping();
    }
    return TRUE;
}
