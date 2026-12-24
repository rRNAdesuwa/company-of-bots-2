#pragma once

#include <windows.h>
#include <psapi.h>
#include <share.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "session_bootstrap.h"

namespace fastsim_burst {

using LogFn = void (*)(const char*, ...);
using SimUpdateFn = bool (*)(void*, float);
using VoidPtrFn = void (*)(void*);
using VoidPtrIntFn = void (*)(void*, int);
using RawQpcFn = BOOL (WINAPI*)(LARGE_INTEGER*);

constexpr DWORD kExpectedTimestamp = 0x62A8E808;
constexpr DWORD kExpectedImageSize = 0x03537000;
constexpr uintptr_t kCallSimUpdateRva = 0x00817005;  // -> 0x00834D10
constexpr uintptr_t kSimPauseRva      = 0x00835AA0;  // SimulationController::Pause(simCtrl, bool)
constexpr uintptr_t kCallScarRva      = 0x00817019;  // -> 0x00F23970
constexpr uintptr_t kCallSimWorldRva  = 0x0052D51D;  // -> 0x00F239C0
constexpr uintptr_t kCallMainTickRva  = 0x004BE945;  // -> 0x004BDE50
constexpr uintptr_t kCallUi1Rva       = 0x004BE027;  // -> 0x00580A70 (rcx, edx)
constexpr uintptr_t kCallUi2Rva       = 0x004BE045;  // -> 0x0057AF80 (rcx, edx)
constexpr uintptr_t kCallUi3Rva       = 0x004BE074;  // -> 0x00582920 (rcx, dl)
constexpr uintptr_t kCallSimFlushRva  = 0x004BE981;  // -> 0x00817060 (rcx)

constexpr uintptr_t kWorldGlobalRva   = 0x02DC7D30;
constexpr uintptr_t kSimTickRva       = 0x02DC7EBC;

inline uintptr_t g_base = 0;
inline SimUpdateFn g_origSimUpdate = nullptr;
inline VoidPtrFn g_origScar = nullptr;
inline VoidPtrFn g_origSimWorld = nullptr;
inline VoidPtrFn g_origMainTick = nullptr;
inline VoidPtrIntFn g_origUi1 = nullptr;
inline VoidPtrIntFn g_origUi2 = nullptr;
inline VoidPtrIntFn g_origUi3 = nullptr;
inline VoidPtrFn g_origSimFlush = nullptr;
inline RawQpcFn g_rawQpc = nullptr;
inline double g_qpcFreqMs = 1.0;
inline LogFn g_log = nullptr;

inline std::atomic<int> g_mainBurst{1};
inline std::atomic<bool> g_noSleep{false};
inline std::atomic<bool> g_skipUi{false};
inline std::atomic<bool> g_inActiveBurst{false};
inline std::atomic<bool> g_installed{false};
inline char g_perfLogPath[4096]{};

inline uint32_t g_lastTick = 0;
inline ULONGLONG g_lastWallMs = 0;
inline ULONGLONG g_matchStartWallMs = 0;
inline uint32_t g_matchStartTick = 0;
inline int64_t g_prevMainExitQpc = 0;

inline double g_accMainTick = 0.0;
inline double g_accOutsideMain = 0.0;
inline double g_accScar = 0.0;
inline double g_accWorld = 0.0;
inline double g_accUi1 = 0.0;
inline double g_accUi2 = 0.0;
inline double g_accUi3 = 0.0;
inline double g_accFlush = 0.0;

inline int64_t NowRawQpc() {
    LARGE_INTEGER q{};
    if (g_rawQpc) g_rawQpc(&q);
    else QueryPerformanceCounter(&q);
    return q.QuadPart;
}

inline bool NoSleepEnabled() {
    return g_noSleep.load(std::memory_order_relaxed) &&
           g_inActiveBurst.load(std::memory_order_relaxed);
}

inline void AppendPerfLine(const char* line) {
    if (g_perfLogPath[0] == '\0') return;
    FILE* f = _fsopen(g_perfLogPath, "a", _SH_DENYNO);
    if (!f) return;
    std::fputs(line, f);
    std::fputc('\n', f);
    std::fclose(f);
}

inline void __fastcall Hook_MainTick(void* app) {
    const bool active = g_inActiveBurst.load(std::memory_order_relaxed);
    const int64_t t0 = active ? NowRawQpc() : 0;
    if (active && g_prevMainExitQpc > 0) {
        g_accOutsideMain += static_cast<double>(t0 - g_prevMainExitQpc) / g_qpcFreqMs;
    }

    const int burst = active ? g_mainBurst.load(std::memory_order_relaxed) : 1;
    if (burst <= 1) {
        g_origMainTick(app);
    } else {
        auto* appBytes = reinterpret_cast<unsigned char*>(app);
        for (int k = 0; k < burst; ++k) {
            g_origMainTick(app);
            const auto termState = *reinterpret_cast<volatile uint32_t*>(g_base + kWorldGlobalRva + 0x190);
            if (termState != 0) break;
            if (k + 1 < burst) {
                // Mirror GameApp::RunFrame (0x1404be964..0x1404be981): if [app+0x10] != 0, call SimFlush([app+0x4f8])
                if (appBytes[0x10] != 0 && g_origSimFlush) {
                    void* gameObj = *reinterpret_cast<void**>(appBytes + 0x4f8);
                    if (gameObj) g_origSimFlush(gameObj);
                }
            }
        }
    }

    if (active) {
        const int64_t t1 = NowRawQpc();
        g_accMainTick += static_cast<double>(t1 - t0) / g_qpcFreqMs;
        g_prevMainExitQpc = t1;
    }
}

inline void __fastcall Hook_Scar(void* p) {
    const bool active = g_inActiveBurst.load(std::memory_order_relaxed);
    const int64_t t0 = active ? NowRawQpc() : 0;
    g_origScar(p);
    if (active) g_accScar += static_cast<double>(NowRawQpc() - t0) / g_qpcFreqMs;
}

inline void __fastcall Hook_SimWorld(void* p) {
    const bool active = g_inActiveBurst.load(std::memory_order_relaxed);
    const int64_t t0 = active ? NowRawQpc() : 0;
    g_origSimWorld(p);
    if (active) g_accWorld += static_cast<double>(NowRawQpc() - t0) / g_qpcFreqMs;
}

inline void __fastcall Hook_Ui1(void* p, int mode) {
    const bool active = g_inActiveBurst.load(std::memory_order_relaxed);
    if (active && g_skipUi.load(std::memory_order_relaxed)) return;
    const int64_t t0 = active ? NowRawQpc() : 0;
    g_origUi1(p, mode);
    if (active) g_accUi1 += static_cast<double>(NowRawQpc() - t0) / g_qpcFreqMs;
}

inline void __fastcall Hook_Ui2(void* p, int mode) {
    const bool active = g_inActiveBurst.load(std::memory_order_relaxed);
    if (active && g_skipUi.load(std::memory_order_relaxed)) return;
    const int64_t t0 = active ? NowRawQpc() : 0;
    g_origUi2(p, mode);
    if (active) g_accUi2 += static_cast<double>(NowRawQpc() - t0) / g_qpcFreqMs;
}

inline void __fastcall Hook_Ui3(void* p, int flag) {
    const bool active = g_inActiveBurst.load(std::memory_order_relaxed);
    if (active && g_skipUi.load(std::memory_order_relaxed)) return;
    const int64_t t0 = active ? NowRawQpc() : 0;
    g_origUi3(p, flag);
    if (active) g_accUi3 += static_cast<double>(NowRawQpc() - t0) / g_qpcFreqMs;
}

inline void __fastcall Hook_SimFlush(void* p) {
    const bool active = g_inActiveBurst.load(std::memory_order_relaxed);
    const int64_t t0 = active ? NowRawQpc() : 0;
    g_origSimFlush(p);
    if (active) g_accFlush += static_cast<double>(NowRawQpc() - t0) / g_qpcFreqMs;
}

inline bool __fastcall Hook_SimControllerUpdate(void* simCtrl, float dt) {
    if (!g_origSimUpdate) return false;

    const auto termState = *reinterpret_cast<volatile uint32_t*>(g_base + kWorldGlobalRva + 0x190);
    const auto curTick = *reinterpret_cast<volatile uint32_t*>(g_base + kSimTickRva);
    const bool bootDone = (promoter_session::State() == promoter_session::BootstrapState::Completed);
    if (bootDone && termState == 0 && g_noSleep.load(std::memory_order_relaxed)) {
        auto* pausedFlag = reinterpret_cast<volatile uint8_t*>(reinterpret_cast<uintptr_t>(simCtrl) + 0x5c);
        if (*pausedFlag != 0) {
            using PauseFn = void (*)(void*, bool);
            reinterpret_cast<PauseFn>(g_base + kSimPauseRva)(simCtrl, false);
        }
    }
    const bool matchActive = bootDone && (termState == 0) && (curTick >= 8);

    if (!matchActive) {
        if (g_inActiveBurst.exchange(false, std::memory_order_relaxed)) {
            if (g_matchStartWallMs > 0) {
                const ULONGLONG now = GetTickCount64();
                const double wallSec = static_cast<double>(now - g_matchStartWallMs) / 1000.0;
                const uint32_t dTicks = (curTick > g_matchStartTick) ? (curTick - g_matchStartTick) : 0;
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                    "[FASTSIM_END] ticks=%u game_sec=%.1f wall_sec=%.2f avg_tps=%.1f avg_mult=%.2fx term=%u",
                    dTicks, static_cast<double>(dTicks) / 8.0, wallSec,
                    wallSec > 0.0 ? static_cast<double>(dTicks) / wallSec : 0.0,
                    wallSec > 0.0 ? (static_cast<double>(dTicks) / 8.0) / wallSec : 0.0,
                    termState);
                AppendPerfLine(buf);
                g_matchStartWallMs = 0;
            }
        }
        return g_origSimUpdate(simCtrl, dt);
    }

    if (!g_inActiveBurst.exchange(true, std::memory_order_relaxed)) {
        g_matchStartWallMs = GetTickCount64();
        g_matchStartTick = curTick;
        if (g_log) g_log("FASTSIM_ACTIVE burst=%d tick=%u", g_mainBurst.load(), curTick);
        g_lastWallMs = g_matchStartWallMs;
        g_lastTick = curTick;
        g_prevMainExitQpc = 0;
        g_accMainTick = g_accOutsideMain = g_accScar = g_accWorld = g_accUi1 = g_accUi2 = g_accUi3 = g_accFlush = 0.0;
    }

    const float stepDt = g_noSleep.load(std::memory_order_relaxed) ? 0.25f : dt;
    const bool stepped = g_origSimUpdate(simCtrl, stepDt);

    const ULONGLONG now = GetTickCount64();
    if (now - g_lastWallMs >= 2000) {
        const auto nowTick = *reinterpret_cast<volatile uint32_t*>(g_base + kSimTickRva);
        const double dWall = static_cast<double>(now - g_lastWallMs) / 1000.0;
        const uint32_t dTicks = (nowTick > g_lastTick) ? (nowTick - g_lastTick) : 0;
        const double tps = dWall > 0.0 ? static_cast<double>(dTicks) / dWall : 0.0;
        const double denom = dTicks > 0 ? static_cast<double>(dTicks) : 1.0;
        const double mt = g_accMainTick / denom;
        const double out = g_accOutsideMain / denom;
        const double sc = g_accScar / denom;
        const double wr = g_accWorld / denom;
        const double u1 = g_accUi1 / denom;
        const double u2 = g_accUi2 / denom;
        const double u3 = g_accUi3 / denom;
        const double fl = g_accFlush / denom;
        const double mtRest = mt - (sc + wr + u1 + u2 + u3);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "[PROF2] tps=%.1f (%.2fx) | Main=%.2f (Scar=%.2f World=%.2f UI1=%.2f UI2=%.2f UI3=%.2f Rest=%.2f) | OutMain=%.2f (Flush=%.2f)",
            tps, tps / 8.0, mt, sc, wr, u1, u2, u3, mtRest, out, fl);
        AppendPerfLine(buf);
        if (g_log) g_log("%s", buf);
        g_lastWallMs = now;
        g_lastTick = nowTick;
        g_accMainTick = g_accOutsideMain = g_accScar = g_accWorld = g_accUi1 = g_accUi2 = g_accUi3 = g_accFlush = 0.0;
    }
    return stepped;
}

inline unsigned char* g_relayPage = nullptr;
inline size_t g_relayOffset = 0;

inline bool PatchCallSite(uintptr_t base, uintptr_t callRva, void* hookFn, uintptr_t* outOrigTarget) {
    auto* site = reinterpret_cast<unsigned char*>(base + callRva);
    if (site[0] != 0xE8) return false;
    int32_t origRel = 0;
    std::memcpy(&origRel, site + 1, 4);
    const uintptr_t origTarget = static_cast<uintptr_t>(static_cast<intptr_t>(base + callRva + 5) + origRel);
    if (outOrigTarget) *outOrigTarget = origTarget;

    if (!g_relayPage) {
        const uintptr_t gran = 0x10000;
        const uintptr_t maxDelta = 0x70000000ULL;
        const uintptr_t lo = (base > maxDelta) ? ((base - maxDelta) & ~(gran - 1)) : gran;
        for (uintptr_t addr = base - gran; addr >= lo; addr -= gran) {
            void* p = VirtualAlloc(reinterpret_cast<void*>(addr), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
            if (p) { g_relayPage = reinterpret_cast<unsigned char*>(p); break; }
            if (addr < gran) break;
        }
    }
    if (!g_relayPage || g_relayOffset + 16 > 4096) return false;

    unsigned char* relay = g_relayPage + g_relayOffset;
    g_relayOffset += 16;
    const uintptr_t dst = reinterpret_cast<uintptr_t>(hookFn);
    relay[0] = 0x48;
    relay[1] = 0xB8;
    std::memcpy(relay + 2, &dst, sizeof(dst));
    relay[10] = 0xFF;
    relay[11] = 0xE0;
    FlushInstructionCache(GetCurrentProcess(), relay, 16);

    const intptr_t rel64 = reinterpret_cast<intptr_t>(relay) - static_cast<intptr_t>(base + callRva + 5);
    if (rel64 < INT32_MIN || rel64 > INT32_MAX) return false;
    const int32_t rel32 = static_cast<int32_t>(rel64);

    DWORD oldProt = 0;
    if (!VirtualProtect(site, 5, PAGE_EXECUTE_READWRITE, &oldProt)) return false;
    std::memcpy(site + 1, &rel32, 4);
    VirtualProtect(site, 5, oldProt, &oldProt);
    FlushInstructionCache(GetCurrentProcess(), site, 5);
    return true;
}

inline bool Install(LogFn logger, RawQpcFn rawQpc = nullptr) {
    g_log = logger;
    g_rawQpc = rawQpc;
    LARGE_INTEGER freq{};
    QueryPerformanceFrequency(&freq);
    g_qpcFreqMs = freq.QuadPart > 0 ? static_cast<double>(freq.QuadPart) / 1000.0 : 10000.0;

    char env[64]{};
    if (GetEnvironmentVariableA("COH2_FASTSIM_BURST", env, sizeof(env)) > 0) {
        int v = std::atoi(env);
        if (v < 1) v = 1;
        if (v > 256) v = 256;
        g_mainBurst.store(v, std::memory_order_relaxed);
    }
    if (GetEnvironmentVariableA("COH2_FASTSIM_NOSLEEP", env, sizeof(env)) > 0 && env[0] == '1') {
        g_noSleep.store(true, std::memory_order_relaxed);
    }
    if (GetEnvironmentVariableA("COH2_FASTSIM_SKIP_UI", env, sizeof(env)) > 0 && env[0] == '1') {
        g_skipUi.store(true, std::memory_order_relaxed);
    }
    GetEnvironmentVariableA("COH2_FASTSIM_LOG", g_perfLogPath, sizeof(g_perfLogPath));

    HMODULE mod = GetModuleHandleW(nullptr);
    if (!mod) return false;
    auto* base = reinterpret_cast<unsigned char*>(mod);
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE ||
        nt->FileHeader.TimeDateStamp != kExpectedTimestamp ||
        nt->OptionalHeader.SizeOfImage != kExpectedImageSize) {
        return false;
    }

    g_base = reinterpret_cast<uintptr_t>(base);
    uintptr_t t0 = 0, tS = 0, tW = 0, tM = 0, t1 = 0, t2 = 0, t3 = 0, tF = 0;
    bool ok = true;
    ok &= PatchCallSite(g_base, kCallSimUpdateRva, reinterpret_cast<void*>(&Hook_SimControllerUpdate), &t0);
    ok &= PatchCallSite(g_base, kCallScarRva,      reinterpret_cast<void*>(&Hook_Scar), &tS);
    ok &= PatchCallSite(g_base, kCallSimWorldRva,  reinterpret_cast<void*>(&Hook_SimWorld), &tW);
    ok &= PatchCallSite(g_base, kCallMainTickRva,  reinterpret_cast<void*>(&Hook_MainTick), &tM);
    ok &= PatchCallSite(g_base, kCallUi1Rva,       reinterpret_cast<void*>(&Hook_Ui1), &t1);
    ok &= PatchCallSite(g_base, kCallUi2Rva,       reinterpret_cast<void*>(&Hook_Ui2), &t2);
    ok &= PatchCallSite(g_base, kCallUi3Rva,       reinterpret_cast<void*>(&Hook_Ui3), &t3);
    ok &= PatchCallSite(g_base, kCallSimFlushRva,  reinterpret_cast<void*>(&Hook_SimFlush), &tF);
    g_origSimUpdate = reinterpret_cast<SimUpdateFn>(t0);
    g_origScar      = reinterpret_cast<VoidPtrFn>(tS);
    g_origSimWorld  = reinterpret_cast<VoidPtrFn>(tW);
    g_origMainTick  = reinterpret_cast<VoidPtrFn>(tM);
    g_origUi1       = reinterpret_cast<VoidPtrIntFn>(t1);
    g_origUi2       = reinterpret_cast<VoidPtrIntFn>(t2);
    g_origUi3       = reinterpret_cast<VoidPtrIntFn>(t3);
    g_origSimFlush  = reinterpret_cast<VoidPtrFn>(tF);

    g_installed.store(ok, std::memory_order_release);
    if (g_log) g_log("fastsim_prof2: installed=%d nosleep=%d skipUi=%d",
                     ok ? 1 : 0, g_noSleep.load() ? 1 : 0, g_skipUi.load() ? 1 : 0);
    return ok;
}

}  // namespace fastsim_burst
