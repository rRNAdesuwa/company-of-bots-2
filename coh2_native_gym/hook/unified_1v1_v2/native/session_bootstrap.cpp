#include "staged_two_ai_roster_v89.h"
#include "session_bootstrap.h"
#ifdef COH2_FASTSIM_ENABLE
#include "gym_selfplay.h"
#endif
#ifdef COH2AILAB_BOOTSTRAP_PAUSE_READONLY_TRACE
#include "bootstrap_pause_observation.h"
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <limits>
#include <string>

#include "fastsim_burst.h"
namespace promoter_session {
namespace {

// Version-specific evidence for the user's pinned legitimate local copy.
// SHA-256 is checked by the Python authorization guard before this command is
// sent.  These in-process PE checks are a second fail-closed crash barrier.
constexpr DWORD kExpectedTimestamp = 0x62A8E808;
constexpr DWORD kExpectedImageSize = 0x03537000;
constexpr uintptr_t kFrontendGlobalAccessorRva = 0x004BE760;
constexpr uintptr_t kScriptManagerStartRva = 0x00580AC0;
constexpr uintptr_t kFrontendLuaDoStringRva = 0x009F5380;
// Registered front-end binding for Scar_DoString.  The 0x82EC20 thunk accepts
// a single NUL-terminated source string and dispatches to the reviewed
// do-string implementation at 0x9F5380. It is valid only after the in-match
// SCAR owner has been created by the retail scripted-front-end route.
constexpr uintptr_t kFrontendDoStringRva = 0x0082EC20;
constexpr uintptr_t kScarFrontendOwnerPtrRva = 0x02DC7EB0;
constexpr uintptr_t kScriptManagerOffset = 0x04E8;
constexpr uintptr_t kScriptedFrontendFlagOffset = 0x087A;
constexpr uintptr_t kFrontendLoaderOffset = 0x0EA8;
constexpr uintptr_t kFrontendLuaWrapperOffset = 0x0038;
constexpr char kFrontendLoaderSentinel[] = "promoter_in_memory_bootstrap.lua";
constexpr char kFrontendSessionScriptPath[] =
    "PromoterSession\\Data\\performance_test.lua";
// Exact-build custom-lobby entry points.  HostParty owns a Party model in the
// retail PartyManager at +0x10.  The original UI configures the MatchInfo
// PlayerSlot model with the same SetAI/Close calls below, then starts that
// Party model.  Using the model directly avoids manufacturing UI connector
// objects or depending on which lobby screen happened to be open.
constexpr uintptr_t kHostPartyRva = 0x0068ED10;
constexpr uintptr_t kPartyManagerRva = 0x02D0BFE0;
// HostParty constructs and retains the local host Party at +0x10.  The +0x20
// field is populated by the separate join/observer-session constructors
// (0x51B450/0x51B7C0); waiting on it after a successful local HostAsync leaves
// the bootstrap stuck even though the host Party is already S_CONFIGURING.
constexpr uintptr_t kHostedPartyOffset = 0x0010;
// HostedParty owns an embedded MatchInfo at +0x80 (constructor 0x520A00 ->
// 0x502A40).  The PlayerSlot native bindings take the MatchInfo itself: for
// example GetPartySlotCount (0x50A070) reads MatchInfo::modelId at +0xD28.
// Do not add the direct-skirmish +0x220 adjustment here.  That offset belongs
// to the different direct Party returned by 0x51C5E0 (see 0x58079B), and was
// the reason hosted 2v2/4v4 rooms appeared to contain zero slots.
constexpr uintptr_t kHostedPartyMatchInfoOffset = 0x0080;
constexpr uintptr_t kMatchInfoObserverModeOffset = 0x0D50;
constexpr uintptr_t kGetPartySlotCountRva = 0x0050A070;
constexpr uintptr_t kSetPartySlotAiRva = 0x00515770;
constexpr uintptr_t kClosePartySlotRva = 0x00506490;
constexpr uintptr_t kStartPartyModelRva = 0x00529A60;
constexpr int kMatchConfigFlagsAll = 0x11E;
constexpr int kStandardAiDifficulty = 1;
#ifdef COH2AILAB_CAPABILITY_BRIDGE
constexpr char kScarScriptName[] = "scar\\promoter_capability_command_bridge.scar";
constexpr char kScarScriptPath[] =
    "CoH2\\Data\\scar\\promoter_capability_command_bridge.scar";
// The script registers its initializer with Scar_AddInit.  Calling it while
// SessionSetup is still constructing the world makes SGroup_Create fail.
constexpr char kScarInitExpression[] = "";
#else
constexpr char kScarScriptName[] = "scar\\promoter_command_bridge.scar";
constexpr char kScarScriptPath[] = "CoH2\\Data\\scar\\promoter_command_bridge.scar";
constexpr char kScarInitExpression[] = "";
#endif
constexpr DWORD kMaxScarScriptBytes = 1024 * 1024;
char g_scarScript[kMaxScarScriptBytes + 1]{};
char g_frontendScript[kMaxScarScriptBytes + 1]{};

std::atomic<BootstrapState> g_state{BootstrapState::Idle};
std::atomic<DWORD> g_targetThreadId{0};
std::atomic<DWORD> g_executionThreadId{0};
std::atomic<DWORD> g_transientRetries{0};
std::atomic<ULONGLONG> g_requestStartedAt{0};
std::atomic<uintptr_t> g_managerCandidate{0};
std::atomic<ULONGLONG> g_managerCandidateSince{0};
std::atomic<bool> g_managerStable{false};
std::atomic<bool> g_frontendLoaderInitialized{false};
std::atomic<bool> g_frontendScenarioRequested{false};
std::atomic<bool> g_bootstrapPauseRecoveryAttempted{false};
ULONGLONG g_bootstrapPausedSince = 0;
uintptr_t g_bootstrapPausedGame = 0;
uintptr_t g_bootstrapPausedSim = 0;
uint32_t g_bootstrapPausedTick = std::numeric_limits<uint32_t>::max();
ULONGLONG g_bootstrapPauseObservedRequest = 0;
bool g_bootstrapPauseObservationFinished = false;
thread_local bool g_bootstrapPauseInCallback = false;
std::atomic<bool> g_customLobbyHosted{false};
std::atomic<bool> g_customLobbyConfigured{false};
std::atomic<ULONGLONG> g_customLobbyConfiguredAt{0};
std::atomic<ULONGLONG> g_customLobbyLastScanAt{0};
std::atomic<bool> g_restartRequested{false};
std::atomic<uint32_t> g_ownedCommanderRequest{0};
#ifdef COH2AILAB_SESSION_LOOP
std::atomic<unsigned> g_restartPhase{0};
ULONGLONG g_restartStartedAt = 0;
ULONGLONG g_restartLastLogAt = 0;
#endif
char g_customScenario[192]{};
char g_restartScenario[192]{};
int g_customTeamSize = 0;
LogFn g_logger = nullptr;

// At high simulation speeds the configured frame thread can execute thousands
// of retries while the scenario loader is still doing real disk/GPU work.
// Wall-clock time, not frame count, is the authoritative timeout.
constexpr ULONGLONG kMaxTransientWaitMs = 120000;
// The front-end Lua manager becomes non-null several seconds before RelicLink
// finishes account/platform login.  Hosting in that gap deterministically
// returns CR_ConnectFailed and logs the account out, so leave a conservative
// post-manager runway before creating the local custom party.
// The script manager is available well before the account has finished its
// inventory/price synchronization.  Calling MatchSystem::hostParty during
// that window makes RelicLink invalidate an otherwise healthy login.  Keep
// this diagnostic path behind a full minute of real wall-clock stability; a
// successful account-login event alone is not sufficient evidence that the
// custom-lobby context is ready.
constexpr ULONGLONG kManagerStabilityMs = 60000;

ULONGLONG RealMilliseconds() {
    FILETIME fileTime{};
    GetSystemTimeAsFileTime(&fileTime);
    ULARGE_INTEGER value{};
    value.LowPart = fileTime.dwLowDateTime;
    value.HighPart = fileTime.dwHighDateTime;
    return value.QuadPart / 10000ull;
}

LONG LogBootstrapException(EXCEPTION_POINTERS* exceptionPointers) {
    if (!g_logger || !exceptionPointers || !exceptionPointers->ExceptionRecord) {
        return EXCEPTION_EXECUTE_HANDLER;
    }
    const EXCEPTION_RECORD* record = exceptionPointers->ExceptionRecord;
    const ULONG_PTR operation = record->NumberParameters > 0 ? record->ExceptionInformation[0] : 0;
    const ULONG_PTR faultAddress = record->NumberParameters > 1 ? record->ExceptionInformation[1] : 0;
    HMODULE faultModule = nullptr;
    char modulePath[MAX_PATH] = "<unknown>";
    uintptr_t moduleRva = 0;
    if (GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(record->ExceptionAddress), &faultModule) &&
        faultModule) {
        GetModuleFileNameA(faultModule, modulePath, static_cast<DWORD>(sizeof(modulePath)));
        moduleRva = reinterpret_cast<uintptr_t>(record->ExceptionAddress) -
                    reinterpret_cast<uintptr_t>(faultModule);
    }
    g_logger(
        "session bootstrap exception code=0x%08lX instruction=%p operation=%llu fault_address=%p module=%s module_base=%p module_rva=0x%llX",
        static_cast<unsigned long>(record->ExceptionCode), record->ExceptionAddress,
        static_cast<unsigned long long>(operation), reinterpret_cast<void*>(faultAddress), modulePath,
        reinterpret_cast<void*>(faultModule), static_cast<unsigned long long>(moduleRva));
    return EXCEPTION_EXECUTE_HANDLER;
}

bool IsExpectedImage(HMODULE module) {
    if (!module) return false;
    auto* base = reinterpret_cast<const unsigned char*>(module);
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0) return false;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return false;
    return nt->FileHeader.Machine == IMAGE_FILE_MACHINE_AMD64 &&
           nt->FileHeader.TimeDateStamp == kExpectedTimestamp &&
           nt->OptionalHeader.SizeOfImage == kExpectedImageSize;
}

// Scar_DoString (0x82EC20) first calls 0xFB5890: owner->wrapper, then
// 0x9F5380 dereferences wrapper->lua_State. The owner global survives world
// destruction and can point at recycled allocation bytes during the next
// load. Checking just owner[0] accepted the allocator sentinel -1 and faulted
// at 0x9F53EE. Validate both indirections before entering the engine VM.
bool IsWritablePrivateMemory(uintptr_t address, SIZE_T size) {
    MEMORY_BASIC_INFORMATION info{};
    if (!address || !VirtualQuery(reinterpret_cast<void*>(address), &info, sizeof(info))) return false;
    const DWORD protection = info.Protect & 0xFF;
    if (info.State != MEM_COMMIT || info.Type != MEM_PRIVATE ||
        (info.Protect & PAGE_GUARD) ||
        (protection != PAGE_READWRITE && protection != PAGE_WRITECOPY)) return false;
    const uintptr_t end = reinterpret_cast<uintptr_t>(info.BaseAddress) + info.RegionSize;
    return end >= address && size <= end - address;
}

bool ReadScarLuaChain(uintptr_t owner, uintptr_t* wrapper, uintptr_t* state) {
    *wrapper = 0;
    *state = 0;
    SIZE_T bytes = 0;
    if (!IsWritablePrivateMemory(owner, sizeof(*wrapper)) || !ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(owner),
            wrapper, sizeof(*wrapper), &bytes) || bytes != sizeof(*wrapper) || !*wrapper) return false;
    if (!IsWritablePrivateMemory(*wrapper, sizeof(*state)) || !ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(*wrapper),
            state, sizeof(*state), &bytes) || bytes != sizeof(*state) || !*state) return false;
    unsigned char header[32]{};
    // An observed long-game reload recycled the old allocation into an object
    // whose first word was an executable-image address, not a Lua state.
    return IsWritablePrivateMemory(*state, sizeof(header)) &&
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(*state),
        header, sizeof(header), &bytes) && bytes == sizeof(header);
}

bool UseLocalBattleParty() {
#ifdef COH2AILAB_SESSION_LOOP
    const uintptr_t base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    constexpr unsigned char localMode[] = {0x44, 0x8B, 0xF9, 0x90};
    constexpr unsigned char rosterLoop[] = {0x72, 0xDC};
    if (std::memcmp(reinterpret_cast<void*>(base + 0x51CE47), localMode, sizeof(localMode)) == 0 &&
        std::memcmp(reinterpret_cast<void*>(base + 0x58080F), rosterLoop, sizeof(rosterLoop)) == 0) return true;
    char value[8]{};
    return GetEnvironmentVariableA("COH2_LOOP_LOCAL_PARTY", value, sizeof(value)) && value[0] == '1';
#else
    return false;
#endif
}

template<class T> bool ReadBootstrapValue(uintptr_t address, T& value) {
    if (address < 0x10000 || address > std::numeric_limits<uintptr_t>::max()-sizeof(T)) return false;
    SIZE_T bytes = 0;
    T candidate{};
    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(address),
                           &candidate, sizeof(candidate), &bytes) || bytes != sizeof(candidate)) return false;
    value = candidate;
    return true;
}

bool PrivateBootstrapDesktop() {
    wchar_t current[256]{}, input[256]{};
    DWORD needed = 0;
    if (!GetUserObjectInformationW(GetThreadDesktop(GetCurrentThreadId()), UOI_NAME,
            current, sizeof(current), &needed) || needed > sizeof(current) ||
            std::wcsncmp(current, L"PromoterCoh2_", 13) != 0) return false;
    HDESK inputDesktop = OpenInputDesktop(0, FALSE, DESKTOP_READOBJECTS);
    if (!inputDesktop) return false;
    const bool read = GetUserObjectInformationW(inputDesktop, UOI_NAME,
        input, sizeof(input), &needed) && needed <= sizeof(input);
    CloseDesktop(inputDesktop);
    return read && _wcsicmp(current, input) != 0;
}

struct BootstrapPauseSnapshot {
    uintptr_t app=0, game=0, sim=0;
    uint32_t tick=0, state=0, stage=0, flags=0;
    unsigned char pause=0, automatic=0;
};

bool ReadBootstrapPause(uintptr_t base, BootstrapPauseSnapshot& s) {
    return ReadBootstrapValue(base+0x02DC7D30+0x18C,s.tick) &&
        ReadBootstrapValue(base+0x02DC7D30+0x190,s.state) &&
        ReadBootstrapValue(base+0x02D0B9E0,s.app) && s.app &&
        ReadBootstrapValue(s.app+0x4F8,s.game) && s.game &&
        ReadBootstrapValue(s.game+0xA08,s.sim) && s.sim &&
        ReadBootstrapValue(s.game+0x7C0,s.stage) &&
        ReadBootstrapValue(s.game+0xA48,s.flags) &&
        ReadBootstrapValue(s.game+0xA4C,s.automatic) &&
        ReadBootstrapValue(s.sim+0x5C,s.pause);
}

bool SameBootstrapPause(const BootstrapPauseSnapshot& a, const BootstrapPauseSnapshot& b) {
    return a.app==b.app && a.game==b.game && a.sim==b.sim && a.tick==b.tick &&
        a.state==b.state && a.stage==b.stage && a.flags==b.flags &&
        a.automatic==b.automatic && a.pause==b.pause;
}

void ObserveBootstrapPauseOnConfiguredThread() {
    const ULONGLONG request = g_requestStartedAt.load();
    const BootstrapState state = g_state.load();
    if (!request || !g_frontendScenarioRequested.load() ||
        (state != BootstrapState::Requested && state != BootstrapState::Completed) ||
        g_restartRequested.load() || g_bootstrapPauseInCallback) return;
    if (g_bootstrapPauseObservedRequest != request) {
        g_bootstrapPauseObservedRequest=request;
        g_bootstrapPausedSince=0; g_bootstrapPausedGame=0; g_bootstrapPausedSim=0;
        g_bootstrapPausedTick=std::numeric_limits<uint32_t>::max();
        g_bootstrapPauseObservationFinished=false;
    }
    if (g_bootstrapPauseObservationFinished || g_bootstrapPauseRecoveryAttempted.load()) return;
    const uintptr_t base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    if (!IsExpectedImage(reinterpret_cast<HMODULE>(base)) || !UseLocalBattleParty() ||
        !PrivateBootstrapDesktop()) return;
    BootstrapPauseSnapshot s{}, repeated{};
    if (!ReadBootstrapPause(base,s) || !ReadBootstrapPause(base,repeated) || !SameBootstrapPause(s,repeated)) return;
    // A live simulation ends the bootstrap observation permanently for this request.
    if (s.tick>2) {
        g_bootstrapPauseObservationFinished=true;
        if (g_logger) g_logger("bootstrap_pause_v3 closed_live request=%llu tick=%u state=%u thread=%lu",
            request,s.tick,s.state,GetCurrentThreadId());
        return;
    }
    if (s.state!=0 || s.stage!=1 || s.pause!=1 || s.flags!=12 || s.automatic!=0) {
        g_bootstrapPausedSince=0; g_bootstrapPausedGame=0; g_bootstrapPausedSim=0;
        return;
    }
    const ULONGLONG now=RealMilliseconds();
    if (g_bootstrapPausedGame!=s.game || g_bootstrapPausedSim!=s.sim || g_bootstrapPausedTick!=s.tick || !g_bootstrapPausedSince) {
        g_bootstrapPausedGame=s.game; g_bootstrapPausedSim=s.sim; g_bootstrapPausedTick=s.tick;
        g_bootstrapPausedSince=now;
        if (g_logger) g_logger("bootstrap_pause_v3 observed request=%llu bootstrap_state=%u tick=%u state=0 stage=1 pause=1 flags=12 automatic=0 pid=%lu thread=%lu game=%p sim=%p",
            request,static_cast<unsigned>(state),s.tick,GetCurrentProcessId(),GetCurrentThreadId(),
            reinterpret_cast<void*>(s.game),reinterpret_cast<void*>(s.sim));
        return;
    }
    if (now<g_bootstrapPausedSince || now-g_bootstrapPausedSince<2000) return;
    static constexpr unsigned char signature[] = {0x48,0x89,0x5c,0x24,0x08,0x57,0x48,0x83,0xec,0x20,0x8b,0xda,0x48,0x8b,0xf9,0xe8,0xec,0x82,0x91,0x00,0x48,0x8b,0xc8,0xe8,0x84,0xaa,0x91,0x00,0x48,0x83,0xf8,0x01};
    unsigned char actual[sizeof(signature)]{};
    SIZE_T received=0;
    if (!ReadProcessMemory(GetCurrentProcess(),reinterpret_cast<void*>(base+0x0081E680),actual,sizeof(actual),&received) ||
        received!=sizeof(actual) || std::memcmp(actual,signature,sizeof(signature))!=0) {
        g_bootstrapPauseObservationFinished=true;
        if (g_logger) g_logger("bootstrap_pause_v3 refused_signature request=%llu",request);
        return;
    }
    BootstrapPauseSnapshot final{};
    if (g_requestStartedAt.load()!=request || g_restartRequested.load() ||
        GetCurrentThreadId()!=g_targetThreadId.load() || !PrivateBootstrapDesktop() ||
        !ReadBootstrapPause(base,final) || !SameBootstrapPause(s,final)) return;
    bool attempted=false;
    if (!g_bootstrapPauseRecoveryAttempted.compare_exchange_strong(attempted,true)) return;
    // This is the official local pause setter, on the configured engine thread.
    // The durable per-request flag is claimed before the call to prevent recursion.
    g_bootstrapPauseInCallback=true;
    if (g_logger) g_logger("bootstrap_pause_v3 resume_begin request=%llu bootstrap_state=%u tick=%u stagnant_ms=%llu pid=%lu thread=%lu game=%p flags=12 automatic=0 signature=1",
        request,static_cast<unsigned>(state),s.tick,now-g_bootstrapPausedSince,GetCurrentProcessId(),GetCurrentThreadId(),reinterpret_cast<void*>(s.game));
    __try {
        reinterpret_cast<void (*)(void*,unsigned)>(base+0x0081E680)(reinterpret_cast<void*>(s.game),0);
        BootstrapPauseSnapshot after{};
        const bool known=ReadBootstrapPause(base,after);
        if (g_logger) g_logger("bootstrap_pause_v3 resume_returned request=%llu known=%u pause=%u flags=%u tick=%u",
            request,known?1u:0u,after.pause,after.flags,after.tick);
    } __except (LogBootstrapException(GetExceptionInformation())) {
        if (g_logger) g_logger("bootstrap_pause_v3 resume_faulted request=%llu no_retry=1",request);
    }
    g_bootstrapPauseInCallback=false;
}

// A local two-player skirmish uses latest_race for the human and the
// second team's default (Axis) for the computer, even when the human
// already chose German. Select the Allied default ONLY for roster setup.
// The actual team index, player type, difficulty and resource rates stay
// native. Restore the selector before starting the gym, including reloads.
bool g_alliedDefault = false;
bool GermanDuelRequested() {
    char key[4]{};
    return GetEnvironmentVariableA("COH2_GYM_GERMAN_1V1", key, sizeof(key)) == 1 && key[0]=='1';
}

// Only the dedicated visible build accepts this opt-in. Leave the desktop
// requirement for pause handling, training and all other operations intact.
bool VisibleDuelStage() {
#ifdef COH2_GYM_VISIBLE_DUEL
    const auto flag = [](const char* name, char value) {
        char s[4]{};
        return GetEnvironmentVariableA(name,s,sizeof(s)) == 1 && s[0] == value;
    };
    if (GermanDuelRequested() || !flag("COH2_FASTSIM_BURST",'1') ||
        !flag("COH2_FASTSIM_NOSLEEP",'0') || !flag("COH2_FASTSIM_SKIP_UI",'0') ||
        !flag("COH2_GYM_EXPLORE",'0') || GetEnvironmentVariableW(L"COH2_GYM_SELFPLAY",nullptr,0))
        return false;
    wchar_t exe[MAX_PATH]{}, stage[MAX_PATH]{}, archives[MAX_PATH]{}, desktop[256]{};
    DWORD bytes = 0;
    if (!GetUserObjectInformationW(GetThreadDesktop(GetCurrentThreadId()),UOI_NAME,
            desktop,sizeof(desktop),&bytes) || _wcsicmp(desktop,L"Default") != 0) return false;
    const DWORD n = GetModuleFileNameW(nullptr,exe,MAX_PATH);
    const DWORD s = GetEnvironmentVariableW(L"COH2_GYM_VISIBLE_DUEL_STAGE",stage,MAX_PATH);
    const DWORD a = GetEnvironmentVariableW(L"COH2_GYM_ARCHIVES",archives,MAX_PATH);
    if (!n || n >= MAX_PATH || !s || s >= MAX_PATH || !a || a >= MAX_PATH) return false;
    const std::wstring root(stage);
    const auto split = root.rfind(L"\\stage_");
    if (split == std::wstring::npos || split+7 >= root.size() ||
        root.find_first_not_of(L"0123456789",split+7) != std::wstring::npos) return false;
    const auto pool = root.substr(0,split);
    const auto slash = pool.rfind(L'\\');
    return slash != std::wstring::npos && pool.compare(slash,11,L"\\.gym_pool_") == 0 &&
        !_wcsicmp(archives,(pool + L"\\Archives").c_str()) &&
        !_wcsicmp(exe,(root + L"\\engine\\Coh2Battle.exe").c_str());
#else
    return false;
#endif
}

bool SetDuelDefault(uintptr_t base, bool enable) {
    if (!enable && !g_alliedDefault) return true;
    char local[4]{}, offline[4]{};
    if (!UseLocalBattleParty() || !(PrivateBootstrapDesktop() || VisibleDuelStage()) ||
        GetEnvironmentVariableA("COH2_LOOP_LOCAL_ONLY",local,sizeof(local))!=1 || local[0]!='1' ||
        GetEnvironmentVariableA("COH2_LOOP_OFFLINE",offline,sizeof(offline))!=1 || offline[0]!='1' ||
        !GetEnvironmentVariableA("COH2_GYM_ARCHIVES",nullptr,0) ||
        GetModuleHandleW(L"Coh2Battle.exe") != reinterpret_cast<HMODULE>(base)) return false;
    // Exact staged build. Third argument of the fallback race lookup only.
    constexpr unsigned char byTeam[] = {0x45,0x8b,0x85,0x90,0x01,0x00,0x00};
    constexpr unsigned char allied[] = {0x41,0xb8,0,0,0,0,0x90};
    constexpr unsigned char lookup[] = {0x45,0x85,0xc0,0x78,0x1d,0x41,0xf6,0x86,0x9c,0,0,0,3,
                                        0x0f,0x94,0xc1,0x48,0x8d,0x54,0x24,0x30,0xe8,0xf0,0x5a,0xe7,0};
    auto* selection = reinterpret_cast<unsigned char*>(base + 0x5079ff);
    if (std::memcmp(selection,g_alliedDefault ? allied : byTeam,sizeof(byTeam)) ||
        std::memcmp(selection+sizeof(byTeam),lookup,sizeof(lookup))) return false;
    if (g_alliedDefault == enable) return true;
    DWORD old=0;
    if (!VirtualProtect(selection,sizeof(byTeam),PAGE_EXECUTE_READWRITE,&old)) return false;
    std::memcpy(selection,enable ? allied : byTeam,sizeof(byTeam));
    const BOOL flushed=FlushInstructionCache(GetCurrentProcess(),selection,sizeof(byTeam));
    DWORD unused=0;
    if (!VirtualProtect(selection,sizeof(byTeam),old,&unused) || !flushed ||
        std::memcmp(selection,enable ? allied : byTeam,sizeof(byTeam))) return false;
    g_alliedDefault=enable;
    if (g_logger) g_logger("GERMAN_DUEL roster_default=%s",enable ? "allies" : "restored");
    return true;
}

#include "roster.inc"
bool RestrictLocalBattleRoster(uintptr_t base) {
#ifdef COH2AILAB_TWO_AI_STAGED_READONLY_V89
    // Exact already-authorized stage bytes only. Never enter retail patch fallback.
    if (!IsStagedTwoAiRosterV89(reinterpret_cast<const unsigned char*>(base+0x5807E9),32)) return false;
    if (g_logger) g_logger("V89 exact staged local Party, Standard AI slots 1,2; read-only roster verification");
    return true;
#elif defined(COH2AILAB_HUMAN_VS_AI)
    constexpr unsigned char playerRoster[] = {
        0x90,0x90,0x90,0x90,0x8B,0xD3,0x48,0x8B,0xCE,0x83,0xFB,0x02,0x73,0x0D,
        0x41,0xB8,0x01,0x00,0x00,0x00,0xE8,0x6E,0x4F,0xF9,0xFF,0xEB,0x05,0xE8,0x87,0x5C,0xF8,0xFF};
    if (std::memcmp(reinterpret_cast<void*>(base + 0x5807E9), playerRoster, sizeof(playerRoster)) != 0)
        return false;
    if (g_logger) g_logger("extracted player entry: local human and one Standard AI; no runtime roster patch");
    return true;
#else
    constexpr unsigned char playerRoster[] = {
        0x90,0x90,0x90,0x90,0x8B,0xD3,0x48,0x8B,0xCE,0x83,0xFB,0x02,0x73,0x0D,
        0x41,0xB8,0x01,0x00,0x00,0x00,0xE8,0x6E,0x4F,0xF9,0xFF,0xEB,0x05,0xE8,0x87,0x5C,0xF8,0xFF};
    if (std::memcmp(reinterpret_cast<void*>(base + 0x5807E9), playerRoster, sizeof(playerRoster)) == 0) {
        if (g_logger) g_logger("extracted player entry: pure 2-slot 1v1 (human_vs_ai)");
        return p5_roster::install(base);
    }
    return false; // no other executable layout accepted
    constexpr unsigned char compiledRoster[] = {
        0x90,0x90,0x90,0x90,0x8B,0xD3,0x48,0x8B,0xCE,0x83,0xFB,0x03,0x73,0x0D,
        0x41,0xB8,0x01,0x00,0x00,0x00,0xE8,0x6E,0x4F,0xF9,0xFF,0xEB,0x05,0xE8,0x87,0x5C,0xF8,0xFF};
    if (std::memcmp(reinterpret_cast<void*>(base + 0x5807E9), compiledRoster, sizeof(compiledRoster)) == 0) {
        if (g_logger) g_logger("extracted battle entry: native local Party, Standard AI slots 1,2; no runtime code patch");
        return true;
    }
    // ScriptManager::startSkirmish fills every native slot in 0x580590. Keep
    // its local Party constructor, but close slots >=3 before the world loads.
    // The untouched retail branch calls CloseSlot; slots 1 and 2 remain AI,
    // and SCAR applies Standard difficulty before either AI's first tick.
    unsigned char* site = reinterpret_cast<unsigned char*>(base + 0x005807F5);
    constexpr unsigned char before[] = {0x49, 0x3B, 0xDE}; // cmp rbx,r14
    constexpr unsigned char after[] = {0x83, 0xFB, 0x03};  // cmp ebx,3
    DWORD old = 0;
    if (std::memcmp(site, after, sizeof(after)) != 0) {
        if (std::memcmp(site, before, sizeof(before)) != 0) return false;
        if (!VirtualProtect(site, sizeof(after), PAGE_EXECUTE_READWRITE, &old)) return false;
        std::memcpy(site, after, sizeof(after));
        FlushInstructionCache(GetCurrentProcess(), site, sizeof(after));
        VirtualProtect(site, sizeof(after), old, &old);
    }
    char localOnly[8]{};
    if (GetEnvironmentVariableA("COH2_LOOP_LOCAL_ONLY", localOnly, sizeof(localOnly)) && localOnly[0] == '1') {
        // Party construction already supports advertisement type 2 when the
        // account is offline (0x51CE3D..0x51CE4B). Select that local mode for
        // this battle; retain the real Steam API, identity and authorization.
        // The native advertisement dispatcher explicitly accepts type 2 with
        // an offline account (0x1CCD38D..0x1CCD39A).
        unsigned char* mode = reinterpret_cast<unsigned char*>(base + 0x0051CE47);
        constexpr unsigned char modeBefore[] = {0x44, 0x0F, 0x44, 0xF9};
        constexpr unsigned char modeAfter[] = {0x44, 0x8B, 0xF9, 0x90};
        if (std::memcmp(mode, modeAfter, sizeof(modeAfter)) != 0) {
            if (std::memcmp(mode, modeBefore, sizeof(modeBefore)) != 0) return false;
            if (!VirtualProtect(mode, sizeof(modeAfter), PAGE_EXECUTE_READWRITE, &old)) return false;
            std::memcpy(mode, modeAfter, sizeof(modeAfter));
            FlushInstructionCache(GetCurrentProcess(), mode, sizeof(modeAfter));
            VirtualProtect(mode, sizeof(modeAfter), old, &old);
        }
        if (g_logger) g_logger("local battle advertisement mode=2 selected rva=0x51CE47");
    }
    if (g_logger) g_logger("local battle roster restriction applied rva=0x5807F5 ai_slots=1,2 closed=3..7");
    return true;
#endif
}

bool ReadGameFile(const char* relativePath, char* destination, DWORD capacity,
                  DWORD* fileSize) {
    if (!relativePath || !destination || capacity < 2 || !fileSize) return false;
    char path[MAX_PATH]{};
    const DWORD length = GetModuleFileNameA(nullptr, path, static_cast<DWORD>(sizeof(path)));
    if (length == 0 || length >= sizeof(path)) return false;
    char* separator = std::strrchr(path, '\\');
    if (!separator) return false;
    separator[1] = '\0';
    if (strcat_s(path, relativePath) != 0) {
        return false;
    }
    HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size{};
    const BOOL sized = GetFileSizeEx(file, &size);
    if (!sized || size.QuadPart <= 0 || size.QuadPart + 1 > capacity) {
        CloseHandle(file);
        return false;
    }
    DWORD total = 0;
    while (total < static_cast<DWORD>(size.QuadPart)) {
        DWORD consumed = 0;
        if (!ReadFile(file, destination + total,
                      static_cast<DWORD>(size.QuadPart) - total, &consumed, nullptr) ||
            consumed == 0) {
            CloseHandle(file);
            return false;
        }
        total += consumed;
    }
    CloseHandle(file);
    destination[total] = '\0';
    *fileSize = total;
    return true;
}

bool ReadFrontendScript(DWORD* scriptSize) {
    return ReadGameFile(kFrontendSessionScriptPath, g_frontendScript,
                        static_cast<DWORD>(sizeof(g_frontendScript)), scriptSize);
}

bool ReadScarScript(DWORD* scriptSize) {
    if (!scriptSize) return false;
    DWORD total = 0;
    if (!ReadGameFile(kScarScriptPath, g_scarScript,
                      static_cast<DWORD>(sizeof(g_scarScript)), &total)) {
        return false;
    }
    const size_t initSize = std::strlen(kScarInitExpression);
    if (static_cast<size_t>(total) + initSize + 2 > kMaxScarScriptBytes) {
        return false;
    }
    g_scarScript[total++] = '\n';
    if (initSize > 0) {
        std::memcpy(g_scarScript + total, kScarInitExpression, initSize);
        total += static_cast<DWORD>(initSize);
        g_scarScript[total++] = '\n';
    }
    g_scarScript[total] = '\0';
    *scriptSize = total;
    return true;
}

bool ParseCustomLobbyRequest() {
    constexpr char scenarioPrefix[] = "PROMOTER_CUSTOM_LOBBY_SCENARIO = \"";
    constexpr char teamSizePrefix[] = "PROMOTER_CUSTOM_LOBBY_TEAM_SIZE = ";
    const char* scenario = std::strstr(g_frontendScript, scenarioPrefix);
    const char* teamSize = std::strstr(g_frontendScript, teamSizePrefix);
    if (!scenario || !teamSize) return false;
    scenario += sizeof(scenarioPrefix) - 1;
    const char* scenarioEnd = std::strchr(scenario, '"');
    if (!scenarioEnd || scenarioEnd == scenario ||
        static_cast<size_t>(scenarioEnd - scenario) >= sizeof(g_customScenario)) {
        return false;
    }
    const int parsedTeamSize = std::atoi(teamSize + sizeof(teamSizePrefix) - 1);
    if (parsedTeamSize < 1 || parsedTeamSize > 4) return false;
    const size_t length = static_cast<size_t>(scenarioEnd - scenario);
    std::memcpy(g_customScenario, scenario, length);
    g_customScenario[length] = '\0';
    g_customTeamSize = parsedTeamSize;
    return true;
}

bool ConfigureAndStartCustomLobby(uintptr_t base) {
    const ULONGLONG now = RealMilliseconds();
    const ULONGLONG lastScan = g_customLobbyLastScanAt.load();
    if (lastScan && now - lastScan < 250) return false;
    g_customLobbyLastScanAt.store(now);

    const uintptr_t manager = base + kPartyManagerRva;
    const uintptr_t party = *reinterpret_cast<uintptr_t*>(manager + kHostedPartyOffset);
    if (!party) return false;
    const uintptr_t matchInfo = party + kHostedPartyMatchInfoOffset;
    void* slotService = reinterpret_cast<void*>(matchInfo);
    using GetSlotCountFn = size_t (*)(void*);
    using SetSlotAiFn = void (*)(void*, int, int);
    using CloseSlotFn = void (*)(void*, int);
    using StartPartyFn = void (*)(void*);
    auto getSlotCount = reinterpret_cast<GetSlotCountFn>(base + kGetPartySlotCountRva);
    auto setSlotAi = reinterpret_cast<SetSlotAiFn>(base + kSetPartySlotAiRva);
    auto closeSlot = reinterpret_cast<CloseSlotFn>(base + kClosePartySlotRva);
    auto startParty = reinterpret_cast<StartPartyFn>(base + kStartPartyModelRva);
    // The retail custom-lobby model always exposes eight PlayerSlot records.
    // Scenario capacity controls how many leading alternating T1/T2 entries
    // are available; it does not resize this backing array.  Live r21 engine
    // evidence on 4p_across_the_rhine proved index 1 is T2 (German), not a
    // second T1 row.  Thus the native order is T1,T2,T1,T2,... even though the
    // WebUI renders the same records as two team columns.
    constexpr int requiredSlots = 8;
    const size_t slotCount = getSlotCount(slotService);
    if (slotCount != static_cast<size_t>(requiredSlots)) {
        if (g_logger) {
            g_logger("custom lobby model pending party=%p slot_service=%p slots=%llu required=%d",
                     reinterpret_cast<void*>(party), slotService,
                     static_cast<unsigned long long>(slotCount), requiredSlots);
        }
        return false;
    }

    if (!g_customLobbyConfigured.load()) {
        // Leave the local Steam host as an ordinary passive player, not a
        // dedicated observer row.  The match still starts with one friendly
        // Soviet AI and one enemy German AI; the local player simply receives
        // no scripted input.
        *reinterpret_cast<unsigned char*>(
            matchInfo + kMatchInfoObserverModeOffset) = 0;
        // Slot zero is the local Steam host and cannot be converted into a
        // true AI slot by SetAI.  Preserve it as the read-only observer
        // candidate and create the two real AI players in separate slots.  A
        // SCAR-side proof must subsequently show that the local host owns no
        // squads/entities and never issues a command; until that proof passes
        // the public observer capability remains false.
        constexpr int localObserverHost = 0;
        constexpr int teamOneAi = 2;
        constexpr int teamTwoAi = 1;
        for (int index = 0; index < requiredSlots; ++index) {
            if (index == localObserverHost) continue;
            const bool ai = index == teamOneAi || index == teamTwoAi;
            if (ai) {
                setSlotAi(slotService, index, kStandardAiDifficulty);
            } else {
                closeSlot(slotService, index);
            }
        }
        g_customLobbyConfigured.store(true);
        g_customLobbyConfiguredAt.store(now);
        if (g_logger) {
            g_logger("custom lobby configured scenario=%s map_team_capacity=%d local_host_slot=%d ai_slots=%d,%d closed_slots=5 observer_mode=0",
                     g_customScenario, g_customTeamSize, localObserverHost,
                     teamOneAi, teamTwoAi);
        }
        return false;
    }
    if (now - g_customLobbyConfiguredAt.load() < 2000) return false;
    startParty(reinterpret_cast<void*>(party));
    if (g_logger) g_logger("custom lobby Party model start invoked party=%p", reinterpret_cast<void*>(party));
    return true;
}

void HostCustomLobby(uintptr_t base) {
    using HostPartyFn = void (*)(
        void*, const std::wstring&, const std::string&, const std::wstring&,
        const std::string&, int, int, int);
    auto hostParty = reinterpret_cast<HostPartyFn>(base + kHostPartyRva);
    // This is a party *type* key, not a user-visible room name.  The retail
    // MultiplayerLanding::hostCustom path passes Party.PARTY_NAME_DEFAULT.
    const std::wstring partyName = L"PARTY";
    const std::string scenario(g_customScenario);
    const std::wstring scenarioPack;
    const std::string password;
    hostParty(nullptr, partyName, scenario, scenarioPack, password, 0, 0,
              kMatchConfigFlagsAll);
}

bool CallFrontendLua(const char* source, bool setScriptedFrontendFlag) {
    if (!source) return false;
    HMODULE game = GetModuleHandleW(nullptr);
    if (!IsExpectedImage(game)) return false;
    if (!GetModuleHandleW(L"steam_api64.dll")) return false;

    const uintptr_t base = reinterpret_cast<uintptr_t>(game);
    auto getFrontendGlobal =
        reinterpret_cast<uintptr_t (*)()>(base + kFrontendGlobalAccessorRva);
    auto doFrontendLuaString = reinterpret_cast<bool (*)(void*, const char*, bool)>(
        base + kFrontendLuaDoStringRva);

    bool ok = false;
    __try {
        uintptr_t frontendGlobal = getFrontendGlobal();
        if (frontendGlobal) {
            if (setScriptedFrontendFlag) {
                *reinterpret_cast<unsigned char*>(
                    frontendGlobal + kScriptedFrontendFlagOffset) = 1;
                frontendGlobal = getFrontendGlobal();
            }
            if (frontendGlobal) {
                void* scriptManager = *reinterpret_cast<void**>(
                    frontendGlobal + kScriptManagerOffset);
                if (scriptManager) {
                    auto* frontendLuaWrapper = reinterpret_cast<void*>(
                        reinterpret_cast<uintptr_t>(scriptManager) +
                        kFrontendLoaderOffset + kFrontendLuaWrapperOffset);
                    void* frontendLuaState =
                        *reinterpret_cast<void**>(frontendLuaWrapper);
                    if (frontendLuaState) {
                        ok = doFrontendLuaString(frontendLuaWrapper, source, false);
                    }
                }
            }
        }
    } __except (LogBootstrapException(GetExceptionInformation())) {
        ok = false;
    }
    return ok;
}

bool BuildRestartScript(const char* scenario, char* destination, size_t capacity) {
    (void)scenario;
    if (!destination || capacity < 32) return false;
    const int written = std::snprintf(destination, capacity, "Game_QuitToMenu()\n");
    return written > 0 && static_cast<size_t>(written) < capacity;
}

void RetryTransient(const char* reason) {
    const DWORD retry = g_transientRetries.fetch_add(1) + 1;
    const ULONGLONG started = g_requestStartedAt.load();
    const ULONGLONG elapsed = started ? RealMilliseconds() - started : 0;
    if (elapsed >= kMaxTransientWaitMs) {
        g_state.store(BootstrapState::Faulted);
        if (g_logger) {
            g_logger("session bootstrap timed out waiting for %s retries=%lu elapsed_ms=%llu",
                     reason, static_cast<unsigned long>(retry),
                     static_cast<unsigned long long>(elapsed));
        }
        return;
    }
    g_state.store(BootstrapState::Requested);
    if (g_logger && (retry == 1 || retry % 300 == 0)) {
        g_logger("session bootstrap pending: %s retries=%lu elapsed_ms=%llu", reason,
                 static_cast<unsigned long>(retry), static_cast<unsigned long long>(elapsed));
    }
}

}  // namespace

void SetLogger(LogFn logger) {
    g_logger = logger;
}

bool RequestBootstrap(DWORD executionThreadId) {
    if (executionThreadId == 0) {
        if (g_logger) g_logger("session bootstrap rejected: execution thread id is zero");
        return false;
    }
    BootstrapState expected = BootstrapState::Idle;
    const bool accepted = g_state.compare_exchange_strong(expected, BootstrapState::Requested);
    if (accepted) {
        g_targetThreadId.store(executionThreadId);
        g_transientRetries.store(0);
        g_requestStartedAt.store(RealMilliseconds());
        if (!g_managerStable.load(std::memory_order_acquire)) {
            g_managerCandidate.store(0);
            g_managerCandidateSince.store(0);
        }
        g_frontendLoaderInitialized.store(false);
        g_frontendScenarioRequested.store(false);
        g_bootstrapPauseRecoveryAttempted.store(false); g_bootstrapPausedSince=0; g_bootstrapPausedGame=0;
        g_customLobbyHosted.store(false);
        g_customLobbyConfigured.store(false);
        g_customLobbyConfiguredAt.store(0);
        g_customLobbyLastScanAt.store(0);
        g_customScenario[0] = '\0';
        g_customTeamSize = 0;
    }
    if (g_logger) {
        g_logger("session bootstrap request accepted=%d prior_state=%lu target_thread=%lu",
                 accepted ? 1 : 0, static_cast<unsigned long>(expected),
                 static_cast<unsigned long>(executionThreadId));
    }
    return accepted;
}

bool RequestRestart(const char* scenario) {
    (void)scenario;
#ifdef COH2AILAB_SESSION_LOOP
    if (g_targetThreadId.load() == 0) return false;
    if (g_restartRequested.load()) return false;
    g_restartPhase.store(0);
    bool expected = false;
    if (!g_restartRequested.compare_exchange_strong(expected, true)) return false;
    if (g_logger) g_logger("restart queued for engine thread=%lu", g_targetThreadId.load());
    return true;
#else
    // Soft restart: keep the process and front end alive, but clear the
    // custom-lobby bootstrap state so a following session_bootstrap command
    // can host and start the same scenario again.  No front-end quit or
    // scenario reload is requested here; the native lobby path replaces the
    // current match in-process.
    g_frontendScenarioRequested.store(false);
        g_bootstrapPauseRecoveryAttempted.store(false); g_bootstrapPausedSince=0; g_bootstrapPausedGame=0;
    g_customLobbyHosted.store(false);
    g_customLobbyConfigured.store(false);
    g_customLobbyConfiguredAt.store(0);
    g_customLobbyLastScanAt.store(0);
    g_transientRetries.store(0);
    g_requestStartedAt.store(RealMilliseconds());
    g_restartRequested.store(false, std::memory_order_release);
    g_state.store(BootstrapState::Idle, std::memory_order_release);
    if (g_logger) g_logger("soft restart state reset for next session_bootstrap");
    return true;
#endif
}

bool RequestOwnedCommander(uint32_t playerId) {
    if (playerId <= 1000 || playerId >= 65536 || g_state.load() != BootstrapState::Completed) return false;
    uint32_t expected = 0;
    const bool accepted = g_ownedCommanderRequest.compare_exchange_strong(expected, playerId);
    if (g_logger) g_logger("owned commander request queued=%d player_id=%u", accepted ? 1 : 0, playerId);
    return accepted;
}

// Exact-build evidence is retained in audit/game_mechanics_20261009/commander.
// This constructs the same parameter class as the retail UI (RVA 0x1112640),
// then uses the normal SCAR command factory and World queue. The command handler
// (0x130F4C0) still decides eligibility, applies unlocks and emits selection events.
// We never write player selection, upgrades, resources, units or command points.
void SelectOwnedCommanderOnEngineThread(uint32_t playerId) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    if (!IsExpectedImage(reinterpret_cast<HMODULE>(base))) return;
    __try {
        const auto* vtable = reinterpret_cast<const uintptr_t*>(base + 0x1FFC650);
        if (vtable[1] != base + 0x105F130 || vtable[2] != base + 0x1114B50 || vtable[3] != base + 0x1114CA0) {
            if (g_logger) g_logger("owned commander rejected: native parameter vtable differs");
            return;
        }
        // Player_FromId is the registered retail SCAR binding; a missing ID fails.
        const uintptr_t player = reinterpret_cast<uintptr_t (*)(uint32_t)>(base + 0x12D86E0)(playerId);
        if (!player || *reinterpret_cast<const uint32_t*>(player + 0x10) != playerId) return;
        struct Identifier { uint32_t kind; uint32_t itemType; uint64_t value; };
        struct Parameter { uintptr_t vtable; Identifier identifier; uint32_t format; uint32_t pad; };
        static_assert(sizeof(Identifier) == 16 && sizeof(Parameter) == 32);
        Identifier target{};
        unsigned matches = 0;
        for (unsigned slot = 0; slot < 3; ++slot) {
            const uintptr_t item = *reinterpret_cast<const uintptr_t*>(player + 0x300 + slot*8);
            if (!item) { if (g_logger) g_logger("owned commander slot=%u empty", slot); continue; }
            const auto* itemVtable = *reinterpret_cast<const uintptr_t* const*>(item);
            Identifier actual{};
            const auto* returned = reinterpret_cast<const Identifier* (*)(uintptr_t, Identifier*)>(itemVtable[2])(item, &actual);
            if (!returned) continue;
            actual = *returned;
            // LootItem's stable server definition is stored at +0x10. The live
            // VM_READ evidence ACTUAL_ROSTER_METADATA_V1.json binds slot0 server
            // 5575 to this account's different instance577817406. Historical
            // instance393317321 was never proof of the current account roster.
            // Require the exact observed LootItem class/identifier accessor too.
            const uint32_t serverId = *reinterpret_cast<const uint32_t*>(item + 0x10);
            if (g_logger) g_logger("owned commander roster player_id=%u slot=%u kind=%u item_type=%u item_value=%llu server_id=%u",
                playerId,slot,actual.kind,actual.itemType,actual.value,serverId);
            if (reinterpret_cast<uintptr_t>(itemVtable) == base + 0x1F396E0 &&
                itemVtable[2] == base + 0x7C4190 && itemVtable[3] == base + 0x7C4140 &&
                actual.kind == 1 && actual.itemType == 2 && serverId == 5575) { target=actual; ++matches; }
        }
        if (matches != 1) {
            if (g_logger) g_logger("owned commander rejected: target not unique in actual three-slot roster matches=%u", matches);
            return;
        }
        const auto* selected = reinterpret_cast<const Identifier*>(player + 0x358);
        if (selected->kind != 0) {
            if (g_logger) g_logger("owned commander already selected kind=%u item_type=%u item_value=%llu matches_target=%d",
                selected->kind,selected->itemType,selected->value,
                std::memcmp(selected,&target,sizeof(target))==0 ? 1 : 0);
            return;
        }
        Parameter parameter{base + 0x1FFC650, target, 2, 0};
        uintptr_t command = 0;
        reinterpret_cast<uintptr_t* (*)(uintptr_t*, uint32_t, uint32_t, uintptr_t, uintptr_t, Parameter*)>(
            base + 0xF72B40)(&command, 99, 0, player, player, &parameter);
        if (!command) { if (g_logger) g_logger("owned commander rejected: command factory returned null"); return; }
        const bool parameterValid = *reinterpret_cast<const uint32_t*>(command) == 99 &&
            *reinterpret_cast<const unsigned char*>(command + 0x40) == 22;
        if (parameterValid) {
            reinterpret_cast<void (*)(uintptr_t, uintptr_t*)>(base + 0xF21BB0)(base + 0x2DC7D30, &command);
            if (g_logger) g_logger("owned commander normal command submitted player_id=%u opcode=99 parameter_type=22 engine_thread=%lu",
                playerId,GetCurrentThreadId());
        } else if (g_logger) g_logger("owned commander rejected: constructed command subtype differs");
        if (command) {
            reinterpret_cast<void (*)(uintptr_t)>(base + 0xF703B0)(command);
            reinterpret_cast<void (*)(uintptr_t, size_t)>(base + 0x1B744D8)(command, 0x48);
        }
        reinterpret_cast<void (*)(Parameter*)>(base + 0xF5EAE0)(&parameter);
    } __except (LogBootstrapException(GetExceptionInformation())) {
        if (g_logger) g_logger("owned commander failed: exact native call faulted; no activation inferred");
    }
}

void TickBootstrapOnConfiguredThread() {
    const DWORD targetThreadId = g_targetThreadId.load();
    if (targetThreadId == 0 || GetCurrentThreadId() != targetThreadId) return;
    if (g_bootstrapPauseInCallback) return;
    const uint32_t commanderPlayer = g_ownedCommanderRequest.exchange(0);
    if (commanderPlayer != 0 && g_state.load() == BootstrapState::Completed) {
        g_bootstrapPauseInCallback = true;
        SelectOwnedCommanderOnEngineThread(commanderPlayer);
        g_bootstrapPauseInCallback = false;
    }

#ifdef COH2AILAB_SESSION_LOOP
    if (g_restartRequested.load(std::memory_order_acquire)) {
        // This callback can be reached recursively by the QPC hook. Claim the
        // phase before calling any game function, then wait for later frames.
        unsigned pending = 0;
        const uintptr_t base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
        if (!IsExpectedImage(reinterpret_cast<HMODULE>(base))) return;
        __try {
            if (g_restartPhase.compare_exchange_strong(pending, 1)) {
                g_restartStartedAt = RealMilliseconds();
                g_restartLastLogAt = 0;
                auto frontend = reinterpret_cast<uintptr_t (*)()>(base + kFrontendGlobalAccessorRva)();
                if (frontend) *reinterpret_cast<unsigned char*>(frontend + kScriptedFrontendFlagOffset) = 0;
                // Game_QuitToMenu binding: 0x7a1135 -> 0x72c770. It asks the
                // active Party (+0x20) to leave via vtable +0x18 with reason 0.
                // The running collector DLL is a separate, unchanged binary.
                if (g_logger) g_logger("restart invoking native Game_QuitToMenu rva=0x72C770 thread=%lu", GetCurrentThreadId());
                reinterpret_cast<void (*)()>(base + 0x0072C770)();
                g_restartPhase.store(2);
                return;
            }
            unsigned waiting = 2;
            if (!g_restartPhase.compare_exchange_strong(waiting, 3)) return;
            const uintptr_t party = *reinterpret_cast<uintptr_t*>(base + kPartyManagerRva + 0x20);
            const uintptr_t scar = *reinterpret_cast<uintptr_t*>(base + kScarFrontendOwnerPtrRva);
            uintptr_t wrapper = 0, lua = 0;
            // The retail destructor can free the owner before clearing its
            // global. A stale, unreadable owner is evidence of teardown, not
            // an exception that should abort the next match.
            const bool scarReadable = ReadScarLuaChain(scar, &wrapper, &lua);
            const uintptr_t world = base + 0x02DC7D30;
            const ULONGLONG now = RealMilliseconds();
            if (!party && (!scarReadable || !lua)) {
                g_frontendScenarioRequested.store(false);
        g_bootstrapPauseRecoveryAttempted.store(false); g_bootstrapPausedSince=0; g_bootstrapPausedGame=0;
                g_frontendLoaderInitialized.store(false);
                g_customLobbyHosted.store(false);
                g_customLobbyConfigured.store(false);
                g_customLobbyConfiguredAt.store(0);
                g_customLobbyLastScanAt.store(0);
                g_transientRetries.store(0);
                g_state.store(BootstrapState::Idle);
                g_restartRequested.store(false, std::memory_order_release);
                if (g_logger) g_logger("restart ready: active_party=null scar_lua=null world=%p elapsed_ms=%llu", reinterpret_cast<void*>(world), now - g_restartStartedAt);
                return;
            }
            if (now - g_restartLastLogAt > 2000) {
                g_restartLastLogAt = now;
                if (g_logger) g_logger("restart waiting party=%p scar=%p lua=%p world=%p elapsed_ms=%llu", reinterpret_cast<void*>(party), reinterpret_cast<void*>(scar), reinterpret_cast<void*>(lua), reinterpret_cast<void*>(world), now - g_restartStartedAt);
            }
            if (now - g_restartStartedAt > 60000) {
                g_state.store(BootstrapState::Faulted);
                g_restartRequested.store(false, std::memory_order_release);
                if (g_logger) g_logger("restart failed: old session did not unload within 60000ms");
            }
            g_restartPhase.store(2);
        } __except (LogBootstrapException(GetExceptionInformation())) {
            g_state.store(BootstrapState::Faulted);
            g_restartRequested.store(false, std::memory_order_release);
            if (g_logger) g_logger("restart failed: native leave faulted");
        }
        return;
    }
#endif

    // Observe delayed load pauses even after Scar_DoString returned Completed.
    // The normal bootstrap CAS below deliberately accepts only Requested.
    ObserveBootstrapPauseOnConfiguredThread();
    BootstrapState expected = BootstrapState::Requested;
    if (!g_state.compare_exchange_strong(expected, BootstrapState::Running)) return;

    HMODULE game = GetModuleHandleW(nullptr);
    if (!IsExpectedImage(game)) {
        g_state.store(BootstrapState::RejectedBuild);
        if (g_logger) g_logger("session bootstrap rejected: PE timestamp/image size mismatch");
        return;
    }
    if (!GetModuleHandleW(L"steam_api64.dll")) {
        g_state.store(BootstrapState::RejectedSteamPath);
        if (g_logger) g_logger("session bootstrap rejected: native steam_api64.dll is not loaded");
        return;
    }

    g_executionThreadId.store(GetCurrentThreadId());
    const uintptr_t base = reinterpret_cast<uintptr_t>(game);
    auto getFrontendGlobal = reinterpret_cast<uintptr_t (*)()>(base + kFrontendGlobalAccessorRva);
    auto startFrontendScript = reinterpret_cast<void (*)(void*, const char*)>(
        base + kScriptManagerStartRva);
    auto doFrontendLuaString = reinterpret_cast<bool (*)(void*, const char*, bool)>(
        base + kFrontendLuaDoStringRva);
    auto doFrontendString = reinterpret_cast<void (*)(const char*)>(base + kFrontendDoStringRva);
    const DWORD attempt = g_transientRetries.load() + 1;
    if (g_logger && (attempt == 1 || attempt % 300 == 0)) {
        g_logger("session bootstrap attempt=%lu manager_start_rva=0x%llX frontend_lua_rva=0x%llX scar_dostring_rva=0x%llX script=%s thread=%lu",
                 static_cast<unsigned long>(attempt),
                 static_cast<unsigned long long>(kScriptManagerStartRva),
                 static_cast<unsigned long long>(kFrontendLuaDoStringRva),
                 static_cast<unsigned long long>(kFrontendDoStringRva), kScarScriptName,
                 static_cast<unsigned long>(GetCurrentThreadId()));
    }
    __try {
        uintptr_t frontendGlobal = getFrontendGlobal();
        if (!frontendGlobal) {
            RetryTransient("frontend global");
            return;
        }
        // Keep the established lobby/player mapping while bootstrapping. Clear
        // the scripted lifetime after SCAR is ready: leaving it set also asks
        // the retail front end to exit automatically after the match.
        *reinterpret_cast<unsigned char*>(frontendGlobal + kScriptedFrontendFlagOffset) = 1;
        frontendGlobal = getFrontendGlobal();
        if (!frontendGlobal) {
            RetryTransient("frontend global after scripted flag");
            return;
        }
        DWORD frontendScriptSize = 0;
        bool customLobbyRequested = false;
        if (!g_frontendScenarioRequested.load()) {
            if (!ReadFrontendScript(&frontendScriptSize)) {
                RetryTransient("fixed front-end session script");
                return;
            }
            customLobbyRequested = ParseCustomLobbyRequest();
        }
        if (!g_frontendScenarioRequested.load()) {
            void* scriptManager = *reinterpret_cast<void**>(frontendGlobal + kScriptManagerOffset);
            if (!scriptManager) {
                g_managerCandidate.store(0);
                g_managerCandidateSince.store(0);
                RetryTransient("script manager");
                return;
            }
            const uintptr_t managerValue = reinterpret_cast<uintptr_t>(scriptManager);
            const ULONGLONG now = RealMilliseconds();
            const bool managerWasStable = g_managerStable.load(std::memory_order_acquire);
            if (g_managerCandidate.load() != managerValue) {
                g_managerCandidate.store(managerValue);
                g_managerCandidateSince.store(now);
                if (!managerWasStable) {
                    RetryTransient("script manager stabilization");
                    return;
                }
            }
            if (!managerWasStable) {
                const ULONGLONG stableSince = g_managerCandidateSince.load();
                const ULONGLONG requiredStability = UseLocalBattleParty() ? 1000 : kManagerStabilityMs;
                if (stableSince == 0 || now - stableSince < requiredStability) {
                    RetryTransient("script manager stabilization");
                    return;
                }
                g_managerStable.store(true, std::memory_order_release);
            }
            if (customLobbyRequested) {
                if (UseLocalBattleParty()) {
                    if (!RestrictLocalBattleRoster(base)) {
                        g_state.store(BootstrapState::RejectedBuild);
                        if (g_logger) g_logger("session bootstrap rejected: local roster instruction mismatch");
                        return;
                    }
                    if (!g_frontendLoaderInitialized.exchange(true)) {
                        startFrontendScript(scriptManager, kFrontendLoaderSentinel);
                    }
                    char localStart[1024]{};
                    std::snprintf(localStart, sizeof(localStart),
                        "function Promoter_LocalBattleStarted() end\nGame_StartSkirmish(\"%s\", \"Promoter_LocalBattleStarted\")\n", g_customScenario);
                    auto* wrapper = reinterpret_cast<void*>(managerValue + kFrontendLoaderOffset + kFrontendLuaWrapperOffset);
                    if (!doFrontendLuaString(wrapper, localStart, false)) {
                        p5_roster::restore();
                        g_state.store(BootstrapState::Faulted);
                        if (g_logger) g_logger("session bootstrap faulted: local Game_StartSkirmish rejected");
                        return;
                    }
                    g_frontendScenarioRequested.store(true);
                    if (g_logger) g_logger("local battle Game_StartSkirmish invoked scenario=%s without HostParty", g_customScenario);
                    RetryTransient("local battle SCAR environment");
                    return;
                }
                if (!g_customLobbyHosted.load()) {
                    HostCustomLobby(base);
                    g_customLobbyHosted.store(true);
                    if (g_logger) {
                        g_logger("custom lobby hostParty invoked scenario=%s team_size=%d flags=0x%X thread=%lu",
                                 g_customScenario, g_customTeamSize,
                                 kMatchConfigFlagsAll,
                                 static_cast<unsigned long>(GetCurrentThreadId()));
                    }
                    RetryTransient("custom lobby active party after hostParty");
                    return;
                }
                if (!ConfigureAndStartCustomLobby(base)) {
                    RetryTransient("custom lobby active party/topology/start delay");
                    return;
                }
                g_frontendScenarioRequested.store(true);
                RetryTransient("custom lobby in-match SCAR owner");
                return;
            }
            if (!g_frontendLoaderInitialized.exchange(true)) {
                if (g_logger) {
                    g_logger("session bootstrap initializing isolated front-end Lua manager=%p sentinel=%s thread=%lu",
                             scriptManager, kFrontendLoaderSentinel,
                             static_cast<unsigned long>(GetCurrentThreadId()));
                }
                startFrontendScript(scriptManager, kFrontendLoaderSentinel);
            }
            auto* frontendLuaWrapper = reinterpret_cast<void*>(
                managerValue + kFrontendLoaderOffset + kFrontendLuaWrapperOffset);
            void* frontendLuaState = *reinterpret_cast<void**>(frontendLuaWrapper);
            if (!frontendLuaState) {
                RetryTransient("front-end Lua state");
                return;
            }
            if (g_logger) {
                g_logger("session bootstrap invoking in-memory front-end Lua frontend=%p manager=%p lua=%p bytes=%lu thread=%lu",
                         reinterpret_cast<void*>(frontendGlobal), scriptManager, frontendLuaState,
                         static_cast<unsigned long>(frontendScriptSize),
                         static_cast<unsigned long>(GetCurrentThreadId()));
            }
            if (!doFrontendLuaString(frontendLuaWrapper, g_frontendScript, false)) {
                g_state.store(BootstrapState::Faulted);
                if (g_logger) {
                    g_logger("session bootstrap front-end Lua rejected the fixed session script");
                }
                return;
            }
            g_frontendScenarioRequested.store(true);
            RetryTransient("in-match SCAR owner");
            return;
        }

#ifdef COH2AILAB_BOOTSTRAP_PAUSE_READONLY_TRACE
        if (UseLocalBattleParty())
            pause_observation::Trace(base, g_requestStartedAt.load(), g_logger);
#endif

        // The old SCAR owner survives teardown. Do not enter it while the new
        // world is still loading even if recycled heap bytes look readable.
        // These fields were measured against replay frame counts (8 ticks/s).
        if (UseLocalBattleParty() &&
            (*reinterpret_cast<uint32_t*>(base + 0x02DC7D30 + 0x190) != 0 ||
             *reinterpret_cast<uint32_t*>(base + 0x02DC7D30 + 0x18C) == 0)) {
            // Pause recovery is observed before the Requested-only CAS, including
            // the Completed state, with one coherent stagnant-tick guard.
            RetryTransient("new local world has not started simulation");
            return;
        }
        if (!p5_roster::restore()) {
            g_state.store(BootstrapState::RejectedBuild);
            if (g_logger) g_logger("session bootstrap rejected: could not restore roster default");
            return;
        }
        const uintptr_t scarOwner = *reinterpret_cast<uintptr_t*>(base + kScarFrontendOwnerPtrRva);
        uintptr_t scarWrapper = 0, scarLua = 0;
        if (!ReadScarLuaChain(scarOwner, &scarWrapper, &scarLua)) {
            RetryTransient("in-match SCAR owner/wrapper/Lua state");
            return;
        }
        DWORD scriptSize = 0;
        if (!ReadScarScript(&scriptSize)) {
            RetryTransient("fixed capability SCAR script");
            return;
        }
        if (g_logger) {
            g_logger("session bootstrap invoking in-match Scar_DoString frontend=%p owner=%p wrapper=%p lua=%p bytes=%lu thread=%lu",
                     reinterpret_cast<void*>(frontendGlobal), reinterpret_cast<void*>(scarOwner),
                     reinterpret_cast<void*>(scarWrapper), reinterpret_cast<void*>(scarLua),
                     static_cast<unsigned long>(scriptSize),
                     static_cast<unsigned long>(GetCurrentThreadId()));
        }
#ifdef COH2_FASTSIM_ENABLE
        gym_engine::RegisterGym(base, scarLua, g_logger);
#endif
        doFrontendString(g_scarScript);
        if (UseLocalBattleParty()) {
            // The local-world gate runs after the engine's Scar_AddInit pass.
            // Start the idempotent observer explicitly now that SGroup and
            // player services belong to the new, running world.
            doFrontendString("PromoterCapability_CommandBridge_Init()");
            // The native binding clears both the scripted flag and the
            // ScriptManager's pending filename (+0xE88). Clearing only the
            // byte leaves a completed script queued across world teardown.
            reinterpret_cast<void (*)()>(base + 0x00700E10)();
            if (g_logger) g_logger("local battle native scripted-mode cleanup rva=0x700E10; retained bootstrap roster");
        }
        g_state.store(BootstrapState::Completed);
        if (g_logger) g_logger("session bootstrap loader returned successfully");
    } __except (LogBootstrapException(GetExceptionInformation())) {
        if(p5_roster::installed) p5_roster::restore();
        g_state.store(BootstrapState::Faulted);
        if (g_logger) g_logger("session bootstrap faulted after structured exception");
    }
}

BootstrapState State() {
    return g_state.load();
}

DWORD ExecutionThreadId() {
    return g_executionThreadId.load();
}

}  // namespace promoter_session
