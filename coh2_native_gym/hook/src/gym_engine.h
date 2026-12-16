#pragma once

#include <windows.h>
#include <share.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

extern "C" {
#include "../../../coh2_sim_lab/coh2_unit_table.h"
#include "../../../coh2_sim_lab/coh2_lnn_moe.h"
}
#include "gym_traj.h"
#include "gym_shadow.h"

// The second selfplay seat is a separate compilation of the same policy.
// No swapping of global state, maps, RNG, histories or output buffers on ticks.
#ifdef GYM_SECOND_SEAT
namespace gym_german {
constexpr int kSeat = 1;
#else
namespace gym_engine {
constexpr int kSeat = 0;
#endif

using LogFn = void (*)(const char*, ...);

// Verified Lua 5.1 C-API RVAs inside pinned RelicCoH2.exe (ts=0x62A8E808, img=0x03537000)
constexpr uintptr_t kLuaToLStringRva    = 0x008E1640;  // const char* (*)(void* L, int idx, uint32_t* len)
constexpr uintptr_t kLuaPushLStringRva  = 0x008E18E0;  // void (*)(void* L, const char* s, size_t len)
constexpr uintptr_t kLuaPushCClosureRva = 0x008E1A90;  // void (*)(void* L, int (*fn)(void*), int n)
constexpr uintptr_t kLuaSetFieldRva     = 0x008E1F00;  // void (*)(void* L, int idx, const char* k)
constexpr int kLuaGlobalsIndex          = -10002;

using LuaToLStringFn    = const char* (*)(void*, int, uint32_t*);
using LuaPushLStringFn  = void (*)(void*, const char*, size_t);
using LuaPushCClosureFn = void (*)(void*, int (*)(void*), int);
using LuaSetFieldFn     = void (*)(void*, int, const char*);

struct GymPoint {
    int kind;     // 0=terr, 1=fuel, 2=muni, 3=vp
    int owner;    // -1=neut, 0=own, 1=opp
    float x, z;
    int eid;
    int in_supply;
};

struct GymOwnSquad {
    int sq_id;
    int uidx;
    float x, z;
    float hp_frac;
    int models, max_models;
    float supp;
    int retreating, in_combat, in_cover, moving, capturing, garrisoned;
    int vet, has_upg, can_reinf, near_hq, busy_build;
    int blocked, queue, setup;
    int assigned_ord;
    int target_pt;
};

struct GymEnemySquad {
    int sq_id;
    int uidx;
    float x, z;
    float hp_frac;
    int is_veh, is_hmg, is_at, is_mortar;
    float supp;
};

struct GymObs {
    float t_sec;
    float mp, fuel, muni;
    float mp_rate, fuel_rate, muni_rate;
    float pop, pop_cap;
    float own_vp, opp_vp;
    float hq_hp;
    float own_hq_x, own_hq_z, opp_hq_x, opp_hq_z;
    int bldg_done_mask;   // bit t (0..4) = T0..T4 completed
    int bldg_prog_mask;   // bit t (1..4) = T1..T4 under construction
    int bldg_eid[5];      // producer entity IDs for HQ, T1..T4
    struct Building { int eid; float x, z, hp; } buildings[5];
    int phase_done_mask;  // bits 2..4 = Ostheer Battle Phase 2..4 completed
    int phase_prog;       // 0 or 2..4 researching
    int bunker_done_eid;  // completed Ostheer bunker_mp eid (0 if none)
    int bunker_prog;      // 1 if bunker_mp under construction
    int inc_bldg_eid;     // incomplete own building eid needing engineer resume
    float inc_bldg_x, inc_bldg_z;
    int upg_heal, upg_snare;
    int q_len;
    int blocked_units, blocked_phases, build_pending, upgrade_pending, can_mobilize;
    int k_sq, l_sq, k_veh;
    int bldg_done_cnt, units_done_cnt, cmds_ok, cmds_fail;
    std::vector<GymPoint> pts;
    std::vector<GymOwnSquad> own;
    std::vector<GymEnemySquad> en;
};

inline uintptr_t g_base = 0;
inline LogFn g_log = nullptr;
inline Coh2LnnMoeModel g_model{};
inline bool g_modelLoaded = false;
inline Coh2MacroState g_macState{};
inline std::unordered_map<int, Coh2MicroState> g_micStates;
inline std::unordered_map<int, int> g_lastOrd;
inline std::unordered_map<int, int> g_lastTargetPt;
inline std::unordered_map<int, int> g_lastIssuedOp;   // 1=CAP, 2=AMOVE, 3=ATK, 4=MOVE
inline std::unordered_map<int, int> g_lastIssuedArg;  // target eid or sq_id
inline std::unordered_map<int, float> g_lastIssuedSec;
inline std::unordered_map<int, float> g_nextResume;
inline float g_seenEnemyRoles[10]{};
inline uint64_t g_rngState = 0x9E3779B97F4A7C15ULL;

inline char g_modelPath[4096]{};
inline char g_trajDir[4096]{};
inline int g_faction = 0;        // 0=soviet, 1=german
inline int g_diff = 2;           // 0..3
inline int g_mapIdx = 0;
inline int g_workerId = 0;
inline int g_episodeCounter = 0;
inline bool g_explore = true;
inline float g_tMac = 0.55f;
inline float g_tMic = 0.25f;
inline float g_tPt = 0.30f;
inline float g_tGate = 0.25f;
inline float g_homeFuelBias = 3.2f;
// Optional per-episode observation/decision trace. No disk I/O in normal training.
inline FILE* g_trace = nullptr;

// Episode state & trajectory buffers
inline bool g_epActive = false;
inline float g_lastStepSec = 0.0f;
inline float g_prevOwnVp = 500.0f, g_prevOppVp = 500.0f;
inline int g_prevKSq = 0, g_prevLSq = 0, g_prevKVeh = 0;
inline int g_prevTechMask = 0;
inline float g_t3Sec = 0.0f, g_t4Sec = 0.0f;
inline int g_mtDone = 0;
struct FirstMediumWatch {
    int frames{}, producer{}, fuelReady{}, affordable{}, reserved{}, peakFuel{}, peakMpWithFuel{};
    float firstOrder{}, firstSeen{};
};
inline FirstMediumWatch g_medium{};
inline unsigned g_paidRoles = 0;
inline float g_epRewardSum = 0.0f;
inline float g_holdReturn = 0.0f;
inline std::unordered_set<int> g_seenSquads;
inline int g_techCredit[4], g_unitCredit[COH2_NUM_UNITS];
inline int g_plan = -1, g_planStep = -1, g_fuelMilestones = 0;
inline float g_planUntil = 0.0f;
struct CaptureOrder { int point, micro, pt; float issued; };
inline std::unordered_map<int, CaptureOrder> g_captureOrders;
struct Recovery { float started, lastHp, lastGain; };
inline std::unordered_map<int, Recovery> g_recover;
inline std::vector<GymMacStep> g_macSteps;
inline std::vector<GymMicStep> g_micSteps;
inline std::vector<GymPtStep> g_ptSteps;
inline std::string g_cmdBuf;

inline uint64_t RngNext() {
    uint64_t x = g_rngState;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rngState = x ? x : 0x9E3779B97F4A7C15ULL;
    return g_rngState * 0x2545F4914F6CDD1DULL;
}

inline float Rng01() {
    return static_cast<float>((RngNext() >> 40) & 0xFFFFFFu) / 16777216.0f;
}

inline float Dist2D(float x1, float z1, float x2, float z2) {
    float dx = x2 - x1, dz = z2 - z1;
    return std::sqrt(dx * dx + dz * dz);
}

#include "gym_home.h"
#include "gym_expert.h"
#include "gym_ostheer.h"
#ifdef COH2_GYM_TACTICAL
#include "gym_tactical.h"
#endif

inline void LoadConfigFromEnv() {
    char buf[4096]{};
    if (GetEnvironmentVariableA("COH2_GYM_MODEL_PATH", buf, sizeof(buf)) > 0) {
        std::snprintf(g_modelPath, sizeof(g_modelPath), "%s", buf);
    }
    if (GetEnvironmentVariableA("COH2_GYM_TRAJ_DIR", buf, sizeof(buf)) > 0) {
        std::snprintf(g_trajDir, sizeof(g_trajDir), "%s", buf);
    }
    if (GetEnvironmentVariableA("COH2_GYM_FACTION", buf, sizeof(buf)) > 0) {
        g_faction = (std::strcmp(buf, "german") == 0 || std::strcmp(buf, "ostheer") == 0 || buf[0] == '1') ? 1 : 0;
    }
    if (GetEnvironmentVariableA("COH2_GYM_DIFF", buf, sizeof(buf)) > 0) g_diff = std::atoi(buf);
    if (GetEnvironmentVariableA("COH2_GYM_MAP_IDX", buf, sizeof(buf)) > 0) g_mapIdx = std::atoi(buf);
    if (GetEnvironmentVariableA("COH2_GYM_WORKER_ID", buf, sizeof(buf)) > 0) g_workerId = std::atoi(buf);
    if (GetEnvironmentVariableA("COH2_GYM_EXPLORE", buf, sizeof(buf)) > 0) g_explore = (buf[0] != '0');
    if (GetEnvironmentVariableA("COH2_GYM_TEMP_MAC", buf, sizeof(buf)) > 0) g_tMac = static_cast<float>(std::atof(buf));
    if (GetEnvironmentVariableA("COH2_GYM_TEMP_MIC", buf, sizeof(buf)) > 0) g_tMic = static_cast<float>(std::atof(buf));
    if (GetEnvironmentVariableA("COH2_GYM_TEMP_PT", buf, sizeof(buf)) > 0) g_tPt = static_cast<float>(std::atof(buf));
    if (GetEnvironmentVariableA("COH2_GYM_TEMP_GATE", buf, sizeof(buf)) > 0) g_tGate = static_cast<float>(std::atof(buf));
    if (GetEnvironmentVariableA("COH2_GYM_HF_BIAS", buf, sizeof(buf)) > 0) g_homeFuelBias = static_cast<float>(std::atof(buf));
    if (GetEnvironmentVariableA("COH2_GYM_SEED", buf, sizeof(buf)) > 0) {
        g_rngState = static_cast<uint64_t>(std::strtoull(buf, nullptr, 0)) ^ (static_cast<uint64_t>(GetCurrentProcessId()) * 0x9E3779B97F4A7C15ULL);
    } else {
        g_rngState = static_cast<uint64_t>(GetTickCount64()) ^ (static_cast<uint64_t>(GetCurrentProcessId()) << 17) ^ 0xA5A55A5A12345678ULL;
    }
}

inline bool ResetEpisode(bool pair = false) {
    LoadConfigFromEnv();
    if (pair) {
        if (kSeat && !GetEnvironmentVariableA("COH2_GYM_MODEL_GERMAN", g_modelPath, sizeof(g_modelPath)))
            return false;
        if (!g_trajDir[0] || !g_modelPath[0] || g_diff != 3 || !coh2_model_load(g_modelPath, &g_model)
            || g_model.faction != kSeat) return false;
        for (auto w : g_model.w) if (!std::isfinite(w)) return false;
        g_faction = kSeat;
        g_modelLoaded = true;
        g_rngState ^= (kSeat ? 0x6A09E667F3BCC909ULL : 0ULL) ^ (uint64_t(g_episodeCounter+1)*0xD1342543DE82EF95ULL);
        strcat_s(g_trajDir, sizeof(g_trajDir), kSeat ? "\\german" : "\\soviet");
        if (g_log) g_log("SELFPLAY_MODEL slot=%d fac=%d gen=%d path=%s", kSeat+1,kSeat,g_model.generation,g_modelPath);
    } else if (g_modelPath[0] != '\0') {
        Coh2LnnMoeModel tmp{};
        if (coh2_model_load(g_modelPath, &tmp)) {
            g_model = tmp;
            g_modelLoaded = true;
            g_faction = g_model.faction;
            if (g_log) g_log("gym_engine: hot-loaded model=%s fac=%d gen=%d", g_modelPath, g_model.faction, g_model.generation);
        } else if (!g_modelLoaded) {
            coh2_model_init(&g_model, g_faction, 0x12345678ULL + static_cast<uint64_t>(g_workerId));
            g_modelLoaded = true;
            if (g_log) g_log("gym_engine: fallback fresh init fac=%d (failed load %s)", g_faction, g_modelPath);
        }
    } else if (!g_modelLoaded) {
        coh2_model_init(&g_model, g_faction, 0x12345678ULL + static_cast<uint64_t>(g_workerId));
        g_modelLoaded = true;
    }
    // Tied to the actual hot-loaded generation, including for persistent workers.
    char schedule[128]{};
    int start = 0, count = 0;
    float ratio = 1.f;
    if (g_explore && GetEnvironmentVariableA("COH2_GYM_ANNEAL",schedule,sizeof(schedule)) &&
        std::sscanf(schedule, "%d,%d,%f", &start,&count,&ratio) == 3 && count > 0) {
        float f = std::clamp(float(g_model.generation-start)/count,0.f,1.f);
        float scale = 1.f + f*(ratio-1.f);
        for (float* t : {&g_tMac,&g_tMic,&g_tPt,&g_tGate}) *t = std::max(0.05f, *t*scale);
    }
    if (g_log) g_log("GYM_POLICY explore=%d temp=%.4f/%.4f/%.4f/%.4f", g_explore,g_tMac,g_tMic,g_tPt,g_tGate);
    std::memset(&g_macState, 0, sizeof(g_macState));
    g_micStates.clear();
    g_lastOrd.clear();
    g_lastTargetPt.clear();
    g_lastIssuedOp.clear();
    g_lastIssuedArg.clear();
    g_lastIssuedSec.clear();
    g_nextResume.clear();
    std::memset(g_seenEnemyRoles, 0, sizeof(g_seenEnemyRoles));
    g_macSteps.clear();
    g_micSteps.clear();
    g_ptSteps.clear();
    g_macSteps.reserve(1024);
    g_micSteps.reserve(8192);
    g_ptSteps.reserve(2048);
    g_epActive = true;
    g_lastStepSec = 0.0f;
    g_prevOwnVp = 500.0f;
    g_prevOppVp = 500.0f;
    g_prevKSq = g_prevLSq = g_prevKVeh = 0;
    g_prevTechMask = 0;
    g_t3Sec = g_t4Sec = 0.0f;
    g_mtDone = g_fuelMilestones = 0;
    g_medium = {};
    g_paidRoles = 0;
    g_plan = g_planStep = -1;
    g_planUntil = 0;
    g_captureOrders.clear();
    g_recover.clear();
    g_home = HomeWatch{};
    g_expert = {};
    g_ost = {};
    g_seenSquads.clear();
    std::fill_n(g_techCredit, 4, -1);
    std::fill_n(g_unitCredit, COH2_NUM_UNITS, -1);
    g_epRewardSum = 0.0f;
    g_holdReturn = 0.0f;
    ++g_episodeCounter;
#ifdef COH2_GYM_TACTICAL
    if (!tactical.begin(pair)) {
        if (g_log) g_log("FATAL_TACTICAL_LOAD");
        g_epActive=false;
        return false;
    }
#endif
    if (g_trace) { std::fclose(g_trace); g_trace = nullptr; }
    char dir[2048]{};
    const DWORD len = GetEnvironmentVariableA("COH2_GYM_TRACE_DIR", dir, sizeof(dir));
    if (len && len < sizeof(dir)) {
        char path[2200];
        std::snprintf(path, sizeof(path), "%s\\w%02d_p%lu_e%d%s.trace", dir, g_workerId, GetCurrentProcessId(), g_episodeCounter, pair ? (kSeat ? "_ger" : "_sov") : "");
        g_trace = _fsopen(path, "wb", _SH_DENYNO);
        if (g_trace) std::fprintf(g_trace, "V|%d|%d|%.3f|%.3f|%.3f|%.3f|%.2f\n", g_model.generation, g_explore, g_tMac, g_tMic, g_tPt, g_tGate, g_homeFuelBias);
    }
    return true;
}

inline int SampleSoftmax(const float* logits, int n, float temp, bool explore, float* outLogp) {
    if (n <= 0) { if (outLogp) *outLogp = 0.0f; return -1; }
    float invT = 1.0f / std::max(0.05f, temp);
    float mx = -1e30f;
    int argmax = 0;
    for (int i = 0; i < n; ++i) {
        if (logits[i] > mx) { mx = logits[i]; argmax = i; }
    }
    float probs[32];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = std::exp(std::max(-40.0f, (logits[i] - mx) * invT));
        probs[i] = e;
        sum += e;
    }
    int chosen = argmax;
    if (explore && sum > 0.0f) {
        float u = Rng01() * sum;
        float acc = 0.0f;
        chosen = n - 1;
        for (int i = 0; i < n; ++i) {
            acc += probs[i];
            if (u <= acc) { chosen = i; break; }
        }
    }
    if (outLogp) {
        float p = (sum > 0.0f) ? (probs[chosen] / sum) : (1.0f / static_cast<float>(n));
        *outLogp = std::log(std::max(1e-7f, p));
    }
    return chosen;
}

inline bool SampleBernoulli(float logit, float temp, bool explore, float* outLogp) {
    float z = logit / std::max(0.05f, temp);
    float p = 1.0f / (1.0f + std::exp(-std::clamp(z, -20.0f, 20.0f)));
    bool take = explore ? (Rng01() < p) : (logit > 0.0f);
    if (outLogp) *outLogp = std::log(std::max(1e-7f, take ? p : (1.0f - p)));
    return take;
}

inline float SquadPower(int fac, int uidx, float hpFrac) {
    if (uidx < 0 || uidx >= COH2_NUM_UNITS) return 1.0f;
    const Coh2UnitSpec& u = COH2_UNITS[fac][uidx];
    float base = (u.mp + u.fuel * 3.0f) / 250.0f;
    return std::max(0.2f, base * std::clamp(hpFrac, 0.1f, 1.0f));
}

// Parse compact line-based observation:
// H|t|mp|fuel|muni|mpr|fr|mr|pop|popcap|ovp|evp|hqhp|ohqx|ohqz|ehqx|ehqz|bdone|bprog|e0|e1|e2|e3|e4|phdone|phprog|bunkdone|bunkprog|inceid|incx|incz|uheal|usnare|qlen|ksq|lsq|kveh|bdcnt|udcnt|cok|cfl
// P|kind|owner|x|z|eid|insup
// S|id|uidx|x|z|hp|mod|maxmod|supp|ret|cmb|cov|mov|cap|gar|vet|upg|reinf|nhq
// E|id|uidx|x|z|hp|veh|hmg|at|mor|supp
inline bool ParseObs(const char* text, GymObs& o) {
    o = GymObs{};
    if (!text || !*text) return false;
    const char* p = text;
    while (*p) {
        const char* eol = std::strchr(p, '\n');
        size_t len = eol ? static_cast<size_t>(eol - p) : std::strlen(p);
        if (len >= 2 && p[1] == '|') {
            char line[512];
            size_t clen = std::min(len, sizeof(line) - 1);
            std::memcpy(line, p, clen);
            line[clen] = '\0';
            if (line[0] == 'H') {
                std::sscanf(line + 2,
                    "%f|%f|%f|%f|%f|%f|%f|%f|%f|%f|%f|%f|%f|%f|%f|%f|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%f|%f|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d",
                    &o.t_sec, &o.mp, &o.fuel, &o.muni,
                    &o.mp_rate, &o.fuel_rate, &o.muni_rate,
                    &o.pop, &o.pop_cap, &o.own_vp, &o.opp_vp, &o.hq_hp,
                    &o.own_hq_x, &o.own_hq_z, &o.opp_hq_x, &o.opp_hq_z,
                    &o.bldg_done_mask, &o.bldg_prog_mask,
                    &o.bldg_eid[0], &o.bldg_eid[1], &o.bldg_eid[2], &o.bldg_eid[3], &o.bldg_eid[4],
                    &o.phase_done_mask, &o.phase_prog, &o.bunker_done_eid, &o.bunker_prog,
                    &o.inc_bldg_eid, &o.inc_bldg_x, &o.inc_bldg_z,
                    &o.upg_heal, &o.upg_snare, &o.q_len,
                    &o.k_sq, &o.l_sq, &o.k_veh,
                    &o.bldg_done_cnt, &o.units_done_cnt, &o.cmds_ok, &o.cmds_fail);
            } else if (line[0] == 'B') {
                int t;
                GymObs::Building b{};
                if (std::sscanf(line+2,"%d|%d|%f|%f|%f",&t,&b.eid,&b.x,&b.z,&b.hp)==5 &&
                    t>=1 && t<=4 && b.eid>0 && b.eid==o.bldg_eid[t]) o.buildings[t]=b;
            } else if (line[0] == 'X') {
                std::sscanf(line + 2, "%d|%d|%d|%d|%d", &o.blocked_units, &o.blocked_phases,
                            &o.build_pending, &o.upgrade_pending, &o.can_mobilize);
            } else if (line[0] == 'P') {
                GymPoint pt{};
                if (std::sscanf(line + 2, "%d|%d|%f|%f|%d|%d",
                                &pt.kind, &pt.owner, &pt.x, &pt.z, &pt.eid, &pt.in_supply) >= 5) {
                    o.pts.push_back(pt);
                }
            } else if (line[0] == 'S') {
                GymOwnSquad s{};
                if (std::sscanf(line + 2, "%d|%d|%f|%f|%f|%d|%d|%f|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d",
                                &s.sq_id, &s.uidx, &s.x, &s.z, &s.hp_frac, &s.models, &s.max_models,
                                &s.supp, &s.retreating, &s.in_combat, &s.in_cover, &s.moving,
                                &s.capturing, &s.garrisoned, &s.vet, &s.has_upg, &s.can_reinf, &s.near_hq, &s.busy_build,
                                &s.blocked, &s.queue, &s.setup) >= 14) {
                    s.assigned_ord = s.target_pt = -1;
                    o.own.push_back(s);
                }
            } else if (line[0] == 'E') {
                GymEnemySquad e{};
                if (std::sscanf(line + 2, "%d|%d|%f|%f|%f|%d|%d|%d|%d|%f",
                                &e.sq_id, &e.uidx, &e.x, &e.z, &e.hp_frac,
                                &e.is_veh, &e.is_hmg, &e.is_at, &e.is_mortar, &e.supp) >= 9) {
                    o.en.push_back(e);
                }
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    return true;
}

// A persistent worker can reuse a squad id in a different match. Resolve
// action history only after checking the episode boundary and clearing it.
inline void AttachOrderHistory(GymObs& o) {
    for (auto& s : o.own) {
        const auto ord = g_lastOrd.find(s.sq_id);
        const auto pt = g_lastTargetPt.find(s.sq_id);
        s.assigned_ord = ord == g_lastOrd.end() ? -1 : ord->second;
        s.target_pt = pt == g_lastTargetPt.end() ? -1 : pt->second;
    }
}

template<bool Pair = false, class Observer = gym_engine::NoShadow>
inline std::string RunGymStep(const char* obsText) {
    GymObs o;
    if (!ParseObs(obsText, o)) return "";

    if constexpr (Pair) {
        // Only PairBegin may bind weights and reset history in a duel.
        if (!g_epActive || !(o.t_sec > g_lastStepSec)) return "";
    } else if (!g_epActive || o.t_sec < g_lastStepSec - 1.0f || o.t_sec < 2.0f) {
        ResetEpisode();
    }
    AttachOrderHistory(o);
    float dt = std::clamp(o.t_sec - g_lastStepSec, 0.25f, 5.0f);
    if (g_lastStepSec <= 0.01f) dt = 1.5f;
    g_lastStepSec = o.t_sec;
    if (g_trace) std::fprintf(g_trace, "%s\n", obsText);

    const int fac = g_model.faction;
    const int efac = 1 - fac;
    const bool sov = fac == COH2_FAC_SOVIET;
    const bool expert = g_diff==3;
    const bool ost = expert && fac==COH2_FAC_GERMAN;
    HomeStatus home = ObserveHome(o);
    g_cmdBuf.clear();
    g_cmdBuf.reserve(2048);

    // Track tech timings & MT count
    if ((o.bldg_done_mask & (1 << 3)) && g_t3Sec <= 0.0f) g_t3Sec = o.t_sec;
    if ((o.bldg_done_mask & (1 << 4)) && g_t4Sec <= 0.0f) g_t4Sec = o.t_sec;
    // Credit confirmed outcomes to the decision which spent/reserved resources.
    // Do not pay for a request, an acknowledgement or a queue entry.
    auto credit = [&](int index, float amount) {
        if (!Pair && index >= 0 && index < static_cast<int>(g_macSteps.size())) {
            g_macSteps[index].reward += amount;
            g_epRewardSum += amount;
        }
    };
    for (const auto& s : o.own) {
        if (s.uidx < 0 || s.uidx >= COH2_NUM_UNITS || !g_seenSquads.insert(s.sq_id).second) continue;
        if (ost) {
            ++g_ost.produced[s.uidx];
            g_ost.last[s.uidx]=o.t_sec;
        }
        int role = COH2_UNITS[fac][s.uidx].role;
        if (role == ROLE_MED_TANK && ++g_mtDone == 1) g_medium.firstSeen=o.t_sec;
        // Milestones only. Losing and replacing the same role cannot farm reward.
        if (g_unitCredit[s.uidx] >= 0 && !(g_paidRoles & (1u << role))) {
            if (role == ROLE_MED_TANK || role == ROLE_HEAVY_TANK || role == ROLE_TD)
                credit(g_unitCredit[s.uidx], 0.020f);
            else if (role == ROLE_AT_GUN && o.t_sec > 240.0f)
                credit(g_unitCredit[s.uidx], 0.005f);
            g_paidRoles |= 1u << role;
        }
        g_unitCredit[s.uidx] = -1;
    }
    // A short, local bonus for actual point conversions near the assigned squad.
    // Aggregate VP and combat rewards still travel through the team GAE.
    std::unordered_set<int> rewarded;
    for (const auto& s : o.own) {
        auto it = g_captureOrders.find(s.sq_id);
        if (it == g_captureOrders.end()) continue;
        const auto& a = it->second;
        if (a.point >= static_cast<int>(o.pts.size()) || o.t_sec - a.issued > 90.0f) {
            g_captureOrders.erase(it);
            continue;
        }
        const auto& pt = o.pts[a.point];
        if (pt.owner != 0) continue;
        if (Dist2D(s.x, s.z, pt.x, pt.z) < 18 && rewarded.insert(pt.eid).second) {
            const float bonus = pt.kind == 3 ? 0.045f : (pt.kind == 1 ? 0.014f : 0.004f);
            if (a.micro >= 0 && a.micro < static_cast<int>(g_micSteps.size())) g_micSteps[a.micro].reward += bonus;
            if (a.pt >= 0 && a.pt < static_cast<int>(g_ptSteps.size())) g_ptSteps[a.pt].reward += bonus;
        }
        g_captureOrders.erase(it);
    }

    // V4 team reward. Roster changes remain telemetry, never a reward.
    int vpTot = 0, vpOwn = 0, vpEn = 0, fTot = 0, fOwn = 0, mTot = 0, mOwn = 0, tTot = 0, tOwn = 0, cutCnt = 0;
    for (const auto& pt : o.pts) {
        if (pt.kind == 3) {
            ++vpTot;
            if (pt.owner == 0) ++vpOwn; else if (pt.owner == 1) ++vpEn;
        } else {
            ++tTot;
            if (pt.owner == 0) {
                ++tOwn;
                if (!pt.in_supply) ++cutCnt;
            }
            if (pt.kind == 1) { ++fTot; if (pt.owner == 0) ++fOwn; }
            if (pt.kind == 2) { ++mTot; if (pt.owner == 0) ++mOwn; }
        }
    }
    float dVp = (o.own_vp - o.opp_vp) - (g_prevOwnVp - g_prevOppVp);
#ifdef COH2_GYM_TACTICAL
    tactical.frame(o.own_vp-o.opp_vp, vpOwn-vpEn, dt);
#endif
    float economicBonus = 0.0f;
    for (int i = 0; i < 3; ++i) {
        if (o.fuel_rate >= 10.0f + 7.0f * i && !(g_fuelMilestones & (1 << i))) {
            g_fuelMilestones |= 1 << i;
            economicBonus += 0.004f;
        }
    }
    for (int t = 1; t <= 4; ++t) {
        if ((o.bldg_done_mask & (1 << t)) && !(g_prevTechMask & (1 << t))) {
            if (t >= 3) credit(g_techCredit[t-1], 0.015f);
        }
    }
    if (!g_macSteps.empty()) {
        // Net controlled VP-seconds, bounded even in a very long match.
        // Never pay for roster disappearance. Ticket deltas telescope to the final margin.
        float hold = std::clamp(g_holdReturn + (vpOwn - vpEn) * dt * 0.0002f, -0.45f, 0.45f);
        // Selfplay team rewards use public VP deltas only, so each step is zero sum.
        const float stepReward = 1.4f * dVp / 500.0f + (Pair ? 0.f : (hold - g_holdReturn) + economicBonus + home.delta);
        g_holdReturn = Pair ? 0.f : hold;
        g_macSteps.back().reward += stepReward;
        g_epRewardSum += stepReward;
    }
    g_prevOwnVp = o.own_vp; g_prevOppVp = o.opp_vp;
    g_prevKSq = o.k_sq; g_prevLSq = o.l_sq; g_prevKVeh = o.k_veh;
    g_prevTechMask |= o.bldg_done_mask;

    // 1. Build EXACT MAC_IN (52) feature vector (1:1 with coh2_sim_core.h!)
    float mx[MAC_IN]{};
    mx[0]  = coh2_clampf(o.mp / 500.0f, 0.0f, 2.5f);
    mx[1]  = coh2_clampf(o.fuel / 150.0f, 0.0f, 2.5f);
    mx[2]  = coh2_clampf(o.muni / 150.0f, 0.0f, 2.5f);
    mx[3]  = coh2_clampf(o.mp_rate / 300.0f, 0.0f, 2.0f);
    mx[4]  = coh2_clampf(o.fuel_rate / 40.0f, 0.0f, 2.0f);
    mx[5]  = coh2_clampf(o.muni_rate / 50.0f, 0.0f, 2.0f);
    mx[6]  = o.pop / std::max(1.0f, o.pop_cap);
    mx[7]  = o.own_vp / 500.0f;
    mx[8]  = o.opp_vp / 500.0f;
    mx[9]  = (o.own_vp - o.opp_vp) / 500.0f;
    mx[10] = coh2_clampf(o.t_sec / 1200.0f, 0.0f, 2.0f);
    mx[11] = static_cast<float>(vpOwn) / static_cast<float>(vpTot ? vpTot : 1);
    mx[12] = static_cast<float>(vpEn) / static_cast<float>(vpTot ? vpTot : 1);
    mx[13] = static_cast<float>(tOwn) / static_cast<float>(tTot ? tTot : 1);
    mx[14] = static_cast<float>(fOwn) / static_cast<float>(fTot ? fTot : 1);
    mx[15] = static_cast<float>(mOwn) / static_cast<float>(mTot ? mTot : 1);
    mx[16] = coh2_clampf(static_cast<float>(cutCnt) / 3.0f, 0.0f, 1.0f);
    for (int t = 1; t <= 4; ++t) {
        float tv = (o.bldg_done_mask & (1 << t)) ? 1.0f : ((o.bldg_prog_mask & (1 << t)) ? 0.5f : 0.0f);
        if (tv == 0.0f && fac == COH2_FAC_GERMAN && t >= 2) {
            tv = (o.phase_done_mask & (1 << t)) ? 0.35f : ((o.phase_prog == t) ? 0.15f : 0.0f);
        }
        mx[16 + t] = tv;
    }

    int roleCnt[10]{};
    int dmgSq = 0, missMod = 0;
    float ownPwr = 0.0f;
    for (const auto& s : o.own) {
        if (s.uidx < 0 || s.uidx >= COH2_NUM_UNITS) continue;
        const Coh2UnitSpec& u = COH2_UNITS[fac][s.uidx];
        roleCnt[u.role]++;
        ownPwr += SquadPower(fac, s.uidx, s.hp_frac);
        if (!u.is_vehicle) {
            missMod += std::max(0, s.max_models - s.models);
            if (s.retreating || s.models < s.max_models) ++dmgSq;
        } else if (s.hp_frac < 0.75f) {
            ++dmgSq;
        }
    }
    for (int r = 0; r < 9; ++r) mx[21 + r] = coh2_clampf(static_cast<float>(roleCnt[r]) / 4.0f, 0.0f, 2.0f);
    mx[30] = static_cast<float>(dmgSq) / static_cast<float>(o.own.empty() ? 1 : o.own.size());
    mx[31] = coh2_clampf(static_cast<float>(missMod) / 10.0f, 0.0f, 2.0f);
    mx[32] = std::min(1.0f, static_cast<float>(o.q_len) / 4.0f);

    for (int r = 0; r < 10; ++r) g_seenEnemyRoles[r] *= 0.96f;
    float enPwr = 0.0f, hqThr = 0.0f;
    for (const auto& e : o.en) {
        int r = e.is_veh ? ROLE_MED_TANK : (e.is_hmg ? ROLE_HMG : (e.is_at ? ROLE_AT_GUN : (e.is_mortar ? ROLE_MORTAR : ROLE_INF)));
        if (e.uidx >= 0 && e.uidx < COH2_NUM_UNITS) r = COH2_UNITS[efac][e.uidx].role;
        if (g_seenEnemyRoles[r] < 4.0f) g_seenEnemyRoles[r] += 0.35f;
        enPwr += (e.uidx >= 0 && e.uidx < COH2_NUM_UNITS) ? SquadPower(efac, e.uidx, e.hp_frac) : (e.is_veh ? 2.5f : 1.0f);
        if (Dist2D(o.own_hq_x, o.own_hq_z, e.x, e.z) < 95.0f) hqThr += 0.5f;
    }
    hqThr = coh2_clampf(hqThr, 0.0f, 2.0f);
    mx[33] = (ownPwr - enPwr) / (ownPwr + enPwr + 4.0f);
    for (int r = 0; r < 8; ++r) mx[34 + r] = coh2_clampf(g_seenEnemyRoles[r + 1] / 3.0f, 0.0f, 2.0f);
    mx[42] = hqThr;
    mx[43] = static_cast<float>(vpOwn - vpEn) / 3.0f;
    mx[44] = (o.mp > 380.0f) ? 1.0f : 0.0f;
    mx[45] = (o.fuel > 75.0f) ? 1.0f : 0.0f;
    mx[46] = o.upg_snare ? 1.0f : 0.0f;
    mx[47] = o.upg_heal ? 1.0f : 0.0f;
    // Three previously constant slots, same frozen weights and V4 trajectory layout.
    mx[48] = home.hqLoss;
    mx[49] = home.techLoss;
    mx[50] = (home.armor ? 1.f : home.alert ? 0.5f : 0.f) + (home.hit ? 0.5f : 0.f);
    float seenArmor = g_seenEnemyRoles[ROLE_LIGHT_VEH] + g_seenEnemyRoles[ROLE_MED_TANK]
                    + g_seenEnemyRoles[ROLE_TD] + g_seenEnemyRoles[ROLE_HEAVY_TANK];
    mx[51] = coh2_clampf(seenArmor / 3.0f, 0.0f, 2.0f);

    // 2. Run Macro LNN-MoE forward pass
    GymMacStep macRec{};
    std::memcpy(macRec.x, mx, sizeof(mx));
    std::memcpy(macRec.h_in, g_macState.h, sizeof(macRec.h_in));
    macRec.dt = dt;
    macRec.t_sec = o.t_sec;
    macRec.chosen_ci = -1;
    // Account for any pre-first-tick VP change and initial home pressure once.
    macRec.reward = g_macSteps.empty() ? 1.4f*dVp/500.f + (Pair ? 0.f : home.delta) : 0.f;
    g_epRewardSum += macRec.reward;

    float mout[MAC_OUT]{};
    coh2_macro_step(&g_model, &g_macState, mx, dt, mout, nullptr);

    // Macro gates: [19] reinforce, [20] save fuel/big, [21] HQ/squad upgrade
    OstheerBudget budget;
    if (ost) budget.Update(o,home);
    const bool finishThird = ost && (o.phase_done_mask&8) && !((o.bldg_done_mask|o.bldg_prog_mask)&8) &&
        !o.build_pending && roleCnt[ROLE_ENG] && !home.armor && !home.hit;
    const bool savePhase = ost && (o.phase_done_mask&4) && !(o.phase_done_mask&8) &&
        !(o.blocked_phases&8) && o.bldg_eid[0] && !o.build_pending && !o.phase_prog &&
        !home.armor && !home.hit && o.own.size()>=3 &&
        o.fuel + std::min(19.f,o.fuel_rate*.85f)>=COH2_BLDGS[fac][3].phase_fuel;
    const float constructionCash = budget.fundThird ? COH2_BLDGS[fac][3].mp : 0.f;
    const bool firstTank = sov && !g_mtDone && (o.bldg_eid[4] || (o.bldg_prog_mask & 16));
    const int mediumId = sov ? 10 : 9;
    const int gunId = sov ? 7 : 6;
    const auto& medium = COH2_UNITS[fac][mediumId];
    const auto& atGun = COH2_UNITS[fac][gunId];
    const bool tankPending = (o.blocked_units & (1<<mediumId)) != 0;
    const auto canProduce = [&](const Coh2UnitSpec& unit) {
        return o.bldg_eid[unit.req_bldg] && (o.bldg_done_mask & (1<<unit.req_bldg)) &&
            (sov || (o.phase_done_mask & (1<<unit.req_tier))) && o.pop+unit.pop<=o.pop_cap;
    };
    const bool tankSoon = canProduce(medium) && !tankPending && !roleCnt[ROLE_MED_TANK] &&
        (sov || (!roleCnt[ROLE_HEAVY_TANK] && !roleCnt[ROLE_TD] &&
                 (o.fuel>=medium.fuel || (!g_mtDone && !home.armor && roleCnt[ROLE_AT_GUN] && roleCnt[ROLE_INF]>=3)))) &&
        o.fuel+std::min(24.f,o.fuel_rate*1.25f)>=medium.fuel;
    // Don't let replenishing one- and two-model squads absorb the entire
    // budget. Hold only once there is a usable producer and fuel is in reach.
    const bool needBackup = (!expert || home.vehicleCount>=2 || home.hit) && home.armor && roleCnt[ROLE_AT_GUN]==1 && !roleCnt[ROLE_MED_TANK] &&
        !tankPending && !tankSoon && (home.vehicleCount>1 || home.hit || o.t_sec>600.f) &&
        (roleCnt[ROLE_INF]>=2 || home.hit);
    const bool gunNeeded = (!ost || budget.gunAllowed) && canProduce(atGun) && (!roleCnt[ROLE_AT_GUN] || needBackup) &&
        !(o.blocked_units & (1<<gunId)) && (home.armor ||
        (sov ? ((o.t_sec>=475.f && seenArmor>=0.35f) || (o.t_sec>=545.f && roleCnt[ROLE_INF]>=3))
             : ((expert ? (o.t_sec>=500.f || (o.t_sec>=435.f && seenArmor>=0.35f))
                        : (o.t_sec>=385.f && seenArmor>=0.35f)) && !roleCnt[ROLE_TD] && !roleCnt[ROLE_MED_TANK])));
    const bool buyTank = tankSoon && (!ost || budget.saveMedium || o.fuel>=medium.fuel) &&
        (!gunNeeded || !home.armor || o.fuel+std::min(6.f,o.fuel_rate*0.45f)>=medium.fuel);
    const bool buyGun = gunNeeded && !buyTank && !finishThird && !savePhase && !budget.fundThird;
    // Reserve only when the producer is available and fuel is within reach.
    const auto& assault=COH2_UNITS[fac][8];
    const bool buyTD=ost && budget.AllowUnit(o,8) && !buyTank && !roleCnt[ROLE_MED_TANK] && !roleCnt[ROLE_TD] &&
        canProduce(assault) && !(o.blocked_units&(1<<8)) && o.t_sec<1200.f &&
        o.fuel+std::min(18.f,o.fuel_rate*.9f)>=assault.fuel && o.fuel<medium.fuel;
    const bool committed = (buyTank || buyGun || buyTD) && o.q_len<4;
    const int reserveUnit = buyTD ? 8 : buyTank ? mediumId : gunId;
    if (!g_mtDone && (sov ? g_t4Sec : g_t3Sec)>0) {
        ++g_medium.frames;
        if (o.bldg_eid[medium.req_bldg]) {
            ++g_medium.producer;
            g_medium.peakFuel=std::max(g_medium.peakFuel,int(o.fuel));
            if (o.fuel>=medium.fuel) {
                ++g_medium.fuelReady;
                g_medium.peakMpWithFuel=std::max(g_medium.peakMpWithFuel,int(o.mp));
                if (o.mp>=medium.mp && canProduce(medium) && o.q_len<4 && !tankPending) ++g_medium.affordable;
            }
            if (committed && buyTank) ++g_medium.reserved;
        }
    }
    if (committed && g_plan != 4+reserveUnit) g_plan=-1;
    if (!committed && (finishThird || savePhase || budget.fundThird) && g_plan!=2) g_plan=-1;
    bool canReinfAny = false;
    for (const auto& s : o.own) {
        if (s.can_reinf && s.models < s.max_models && !s.retreating) { canReinfAny = true; break; }
    }
    bool wantReinf = false, savingBig = false, wantUpg = false;
    if (!ost && canReinfAny && !committed && o.mp >= 40.0f) {
        float lp = 0.0f;
        wantReinf = SampleBernoulli(mout[19], g_tGate, g_explore, &lp);
        macRec.gate_mask |= 1u;
        if (wantReinf) macRec.gate_taken |= 1u;
        macRec.logp_gates += lp;
    }
    {
        float lp = 0.0f;
        savingBig = SampleBernoulli(mout[20] - 0.6f, g_tGate, g_explore, &lp);
        macRec.gate_mask |= 2u;
        if (savingBig) macRec.gate_taken |= 2u;
        macRec.logp_gates += lp;
    }
    bool canUpg = !committed && !firstTank && !o.upgrade_pending && g_plan < 0 && (!sov || roleCnt[ROLE_INF] >= 3) &&
        ((!o.upg_heal && o.t_sec > 150.0f && (o.mp >= 200 || (fac == COH2_FAC_GERMAN && o.bunker_done_eid && o.muni >= 60))) ||
         (!o.upg_snare && fac == COH2_FAC_SOVIET && o.t_sec > 120.0f && o.mp >= 150 && o.fuel >= 15));
    const bool earlyMedic = ost && o.t_sec>=260.f && !o.upg_heal && !o.upgrade_pending &&
        !committed && g_plan<0 && ((!o.bunker_done_eid && !o.bunker_prog && !o.build_pending && o.mp>=150) ||
                                  (o.bunker_done_eid && o.muni>=60));
    if (earlyMedic) wantUpg=true;
    else if (canUpg) {
        float lp = 0.0f;
        wantUpg = SampleBernoulli(mout[21] + 0.25f, g_tGate, g_explore, &lp);
        macRec.gate_mask |= 4u;
        if (wantUpg) macRec.gate_taken |= 4u;
        macRec.logp_gates += lp;
    }

    // Check if an available (non-retreating, non-busy-building) engineer/pioneer is alive to build
    int builderSqId = 0;
    float builderDistance = 1e9f;
    for (const auto& s : o.own) {
        if (s.uidx != 0 || s.retreating || s.busy_build || s.garrisoned || s.supp >= 0.7f) continue;
        if (ost && home.hit && home.building && roleCnt[ROLE_ENG]==1) continue;
        float cost = Dist2D(s.x,s.z,o.own_hq_x,o.own_hq_z) + 120.0f*s.in_combat + 30.0f*s.capturing;
        if (ost && s.sq_id==g_ost.builder) cost-=120.f;
        if (cost < builderDistance) { builderDistance = cost; builderSqId = s.sq_id; }
    }

    // Build legal Macro candidates [0..3] = T1..T4, [4..18] = units 0..14 (exact 1:1 with coh2_sim_core.h: afford OR saveable!)
    float candLogits[GYM_MAX_MAC_CANDS]{};
    bool candAfford[GYM_MAX_MAC_CANDS]{};
    int nCands = 0;
    auto pushCand = [&](int idx, float bias, bool afford) {
        if (committed && idx != 4+reserveUnit) return;
        if (nCands >= GYM_MAX_MAC_CANDS) return;
        macRec.cand_idx[nCands] = idx;
        macRec.cand_bias[nCands] = bias;
        candLogits[nCands] = mout[idx] + bias;
        candAfford[nCands] = afford;
        ++nCands;
    };

    const int aliveSq = static_cast<int>(o.own.size());
    const bool shortLine = sov && roleCnt[ROLE_INF] < 3 && vpOwn <= vpEn;
    if (o.t_sec >= g_planUntil || (!committed && (aliveSq < 3 || (shortLine && roleCnt[ROLE_INF] < 2)))) g_plan = -1;
    const bool keepTechPlan = g_plan >= 0 && g_plan < 4 && roleCnt[ROLE_ENG] > 0;
    const int tankTier = fac == COH2_FAC_SOVIET ? 4 : 3;
    const bool techReady = (o.bldg_done_mask & (1 << tankTier)) != 0;
    const bool needArmor = !roleCnt[ROLE_MED_TANK] && !roleCnt[ROLE_TD] && !roleCnt[ROLE_HEAVY_TANK];
    // With a thin income, Phase IV trades away up to several minutes of
    // production at T3. Preserve the option once a vehicle is in the field,
    // a producer has been lost, or the bank can pay for both.
    const bool stretchFuel = !sov && !g_mtDone && needArmor && o.fuel_rate<30.f &&
        o.fuel<medium.fuel+COH2_BLDGS[fac][4].phase_fuel && o.t_sec<1200.f &&
        (!g_t3Sec || o.bldg_eid[3]) && o.pop+medium.pop<=o.pop_cap;
    for (int t = 1; t <= 4; ++t) {
        if (o.bldg_done_mask & (1 << t)) continue;
        if (o.bldg_prog_mask & (1 << t)) continue;
        if (o.build_pending || ((o.blocked_phases & (1 << t)) &&
            !(ost && t==3 && (o.phase_done_mask&8)))) continue;
        const Coh2BldgSpec& b = COH2_BLDGS[fac][t];
        float reqMp = b.mp, reqFuel = b.fuel;
        // Prerequisite checks matching real CoH2 RGD tech trees
        if (fac == COH2_FAC_SOVIET) {
            // Only pay for a stopgap SU-76 if enemy armour has breached the base.
            // A reserved T4 otherwise outranks this competing fuel spend.
            if (firstTank && t!=2) continue;
            if (t==1 && o.bldg_eid[2] && roleCnt[ROLE_INF]<5) continue;
            if (home.alert && t==1) continue;
            // Only one of T1/T2 is needed for T3. Don't recall a capper
            // and consume another infantry budget for the redundant tier.
            if (t <= 2 && ((o.bldg_done_mask | o.bldg_prog_mask) & 6) && !techReady) continue;
            if (o.t_sec < 75.f && roleCnt[ROLE_INF] < 2) continue;
            if (t == 3 && !((o.bldg_done_mask & (1 << 1)) || (o.bldg_done_mask & (1 << 2)))) continue;
            if (t == 4 && !(o.bldg_done_mask & (1 << 3))) continue;
            if (builderSqId == 0 && !(keepTechPlan && g_plan == t-1)) continue;
        } else {
            // Ostheer: T1 needs no phase; T2..T4 need Battle Phase t first!
            if (ost && !budget.AllowTech(o,t)) continue;
            if (budget.fundThird && t!=3 && o.mp<reqMp+constructionCash) continue;
            if (ost && t==2 && !(o.phase_done_mask&4) && roleCnt[ROLE_INF]+roleCnt[ROLE_ENG]<4 && o.t_sec<200.f) continue;
            // BP2 and T3 suffice for the first medium. Preserve its fuel.
            if (ost && t==4 && !(o.phase_done_mask&16) && !g_mtDone && o.fuel<medium.fuel+b.phase_fuel) continue;
            if (stretchFuel && t==4 && !(o.phase_done_mask & (1<<4))) continue;
            if (t >= 2 && !(o.phase_done_mask & (1 << t))) {
                if (o.phase_prog != 0) continue;
                if (t >= 3 && !(o.phase_done_mask & (1 << (t - 1)))) continue;
                if (o.bldg_eid[0] == 0) continue;
                reqMp = b.phase_mp; reqFuel = b.phase_fuel;
            } else {
                if (builderSqId == 0 && !(keepTechPlan && g_plan == t-1)) continue;
            }
        }
        const bool researching = fac == COH2_FAC_GERMAN && t >= 2 && !(o.phase_done_mask & (1 << t));
        bool afford = (builderSqId || researching) && o.mp >= reqMp && o.fuel >= reqFuel;
        const bool closeToFuel = g_plan == t-1 || o.fuel >= reqFuel || (t==3 && savePhase) ||
            (t >= 3 && (reqFuel - o.fuel) <= std::min(15.0f, o.fuel_rate * 0.6f));
        bool saveable = !afford && closeToFuel && (t <= 2 || aliveSq >= 3);
        if (!afford && !saveable) continue;
        float bias = 0.0f;
        if (t == 1 && o.t_sec < 120.0f) bias = 2.0f;
        else if (t == 2 && o.t_sec < 180.0f) bias = 0.8f;
        else if (t >= 3) bias = (fac == COH2_FAC_SOVIET ? 4.6f : 2.8f) + (afford ? 0.6f : 0.0f);
        else bias = 0.4f;
        if (sov && t <= 2) bias += (t == 2 ? 1.6f : -2.f);
        if (shortLine && t >= 3 && !afford) bias -= 3.0f;
        if (ost && t==2) bias+=29.f;
        if (ost && t==3) bias+=(finishThird || savePhase) ? 42.f : 24.f;
        if (ost && t==4) bias+=6.f;
        if (expert && sov && t==4 && roleCnt[ROLE_INF]>=3) bias+=6.f;
        pushCand(t - 1, bias, afford);
    }

    if (o.q_len < 4) {
        for (int u = 0; u < COH2_NUM_UNITS; ++u) {
            const Coh2UnitSpec& sp = COH2_UNITS[fac][u];
            if (sp.is_callin || (o.blocked_units & (1 << u))) continue;
            if (expert) {
                if (sov && (u==8 || (u==9 && (!home.armor || roleCnt[ROLE_AT_GUN])))) continue;
                if ((sov && u==14) || u==4) continue; // no doctrine unlock, and single-man squads cannot use the recovery mask
                if (budget.fundThird && o.mp<sp.mp+constructionCash) continue;
                if (ost && u==6 && !committed && (o.t_sec<365.f || finishThird || savePhase)) continue;
                if (sp.role==ROLE_AT_GUN && roleCnt[ROLE_AT_GUN] && !committed &&
                    (roleCnt[ROLE_AT_GUN]>=2 || roleCnt[ROLE_INF]<4 || !home.armor)) continue;
                if (ost && !budget.AllowUnit(o,u)) continue;
                if (ost && u==6 && !committed && roleCnt[ROLE_AT_GUN]) continue;
            }
            if (firstTank && sp.fuel>0.f && u!=10) continue;
            if (stretchFuel && sp.role==ROLE_LIGHT_VEH) continue;
            if (sp.req_bldg > 0 && !(o.bldg_done_mask & (1 << sp.req_bldg))) continue;
            if (o.bldg_eid[sp.req_bldg] == 0) continue;
            if (fac == COH2_FAC_GERMAN && sp.req_tier >= 2 && !(o.phase_done_mask & (1 << sp.req_tier))) continue;
            // Preserve population for vehicles. Expert recovery can use extra engineers.
            if (sp.role == ROLE_ENG && roleCnt[ROLE_ENG] >= (ost ? 4 : expert ? 3 : 2)) continue;
            if (sp.role == ROLE_HMG && roleCnt[ROLE_HMG] >= 2) continue;
            if (sp.role == ROLE_MORTAR && roleCnt[ROLE_MORTAR] >= 2) continue;
            if (sp.role == ROLE_AT_GUN && roleCnt[ROLE_AT_GUN] >= (seenArmor >= 1.2f ? 3 : 2)) continue;
            if (sp.role == ROLE_AT_GUN && roleCnt[ROLE_AT_GUN] >= 1 && seenArmor < 0.1f && o.t_sec < 360.0f) continue;
            if (sp.role == ROLE_LIGHT_VEH && roleCnt[ROLE_LIGHT_VEH] >= (((fac == COH2_FAC_SOVIET && u == 8) || (fac == COH2_FAC_GERMAN && u == 7)) ? 1 : 2)) continue;
            if (sp.role == ROLE_HEAVY_TANK && roleCnt[ROLE_HEAVY_TANK] >= 2) continue;
            if (sp.role == ROLE_INF && roleCnt[ROLE_INF] >= 5 && o.pop >= 52.0f) continue;
            // Keep room for the first medium once its producer is in reach.
            float reservePop = (needArmor && (techReady || (o.bldg_prog_mask & (1 << tankTier))) &&
                                !sp.is_vehicle && roleCnt[sp.role] > 0) ? (fac == COH2_FAC_SOVIET ? 10.f : 12.f) : 0.f;
            if (shortLine && sp.role == ROLE_INF) reservePop = 0;
            if (sov && sp.is_vehicle && u!=10 && roleCnt[ROLE_INF]<3) continue;
            if (sov && sp.is_vehicle && roleCnt[ROLE_MED_TANK]>=3 && roleCnt[ROLE_INF]<5) continue;
            if (committed && u==reserveUnit) reservePop=0;
            if (o.pop + sp.pop + reservePop > o.pop_cap) continue;
            bool afford = (o.mp >= sp.mp && o.fuel >= sp.fuel && o.muni >= sp.muni);
            bool saveable = (!afford && (sp.fuel < 70.0f || aliveSq >= 3) &&
                             (o.fuel >= sp.fuel || (sp.role == ROLE_MED_TANK && sp.fuel - o.fuel <= std::min(15.f, o.fuel_rate * 0.6f))) &&
                             o.muni >= sp.muni && o.mp < 660.0f && sp.mp <= 650.0f);
            if (committed && u==reserveUnit && !afford) saveable=true;
            if (!afford && !saveable) continue;
            if (savingBig && sp.fuel > 0.0f && sp.role == ROLE_LIGHT_VEH && aliveSq >= 3 && !ost) continue;
            float bias = 0.0f;
            if (u == 0 && roleCnt[ROLE_ENG] == 0) bias = 4.5f;
            else if (u == 1 && fac == COH2_FAC_GERMAN && roleCnt[ROLE_INF] == 0) bias = 1.2f;
            else if (u == 1 && roleCnt[ROLE_INF] < 2 && aliveSq >= 4) bias = 1.4f;
            else if (sp.role == ROLE_AT_GUN && roleCnt[ROLE_AT_GUN] == 0 && seenArmor >= 0.35f) bias = 0.8f;
            else if (sp.role == ROLE_HMG && roleCnt[ROLE_HMG] == 0 && roleCnt[ROLE_INF] >= 3) bias = 0.9f;
            else if (sp.role == ROLE_MORTAR && roleCnt[ROLE_MORTAR] == 0 && roleCnt[ROLE_INF] >= 3) bias = 0.75f;
            else if (fac == COH2_FAC_SOVIET) {
                if (u == 8) bias = -1.6f; // Favor T4 -> T-34/76 over T-70
                else if (u == 9) bias = -2.0f;
                else if (u == 10) bias = 1.5f; // T-34/76
                else if (u == 11) bias = 1.0f; // SU-85
            } else {
                if (u == 9) bias = 1.2f; // Panzer IV
                else if (u == 11) bias = 1.5f; // Panther
            }
            if ((sp.role == ROLE_MED_TANK || sp.role == ROLE_HEAVY_TANK) && o.fuel >= sp.fuel && aliveSq >= 3) {
                bias += std::min(3.2f, 0.7f + (o.fuel - sp.fuel) / 35.0f);
            }
            if (sp.role == ROLE_MED_TANK && needArmor) bias += 2.0f;
            if (sp.role == ROLE_AT_GUN && roleCnt[ROLE_AT_GUN]) bias -= 1.0f;
            // A second support crew cannot replace infantry for economic captures.
            if (sp.is_team_weapon && roleCnt[ROLE_INF] < 2 && seenArmor < 0.35f) bias -= 1.7f;
            if (u == 1 && roleCnt[ROLE_INF] < 2) bias += 1.1f;
            if (needArmor && sp.is_vehicle && sp.role == ROLE_LIGHT_VEH) bias -= 1.6f;
            if (fac == COH2_FAC_SOVIET && u == 9 && !techReady && seenArmor < 0.35f) bias -= 2.0f;
            if (sov) {
                if (u == 1 && roleCnt[ROLE_INF] < 3) bias += roleCnt[ROLE_INF] < 2 ? 3.5f : 2.0f;
                if (u == 1 && roleCnt[ROLE_INF] == 3 && vpOwn < 2) bias += 1.2f;
                if (sp.is_team_weapon && roleCnt[ROLE_INF] < 3 && seenArmor < 0.35f) bias -= 2.5f;
                if (sp.role == ROLE_MORTAR && roleCnt[ROLE_MORTAR]) bias -= 3.0f;
                if (sp.role == ROLE_HMG && roleCnt[ROLE_HMG] == 0 && roleCnt[ROLE_INF] >= 3) bias += 1.5f;
                if (sp.role == ROLE_AT_GUN && seenArmor >= 0.35f && !roleCnt[ROLE_AT_GUN]) bias += 2.f;
                if (sp.role == ROLE_AT_GUN && roleCnt[ROLE_AT_GUN]==1 && (home.armor || seenArmor>=0.8f))
                    bias += home.armor ? 4.f : 2.f;
                if (o.t_sec>500.f && u==1 && roleCnt[ROLE_INF]<5)
                    bias += roleCnt[ROLE_INF]<4 ? 2.0f : (vpOwn<2 ? 1.2f : 0.4f);
                if (o.t_sec>500.f && (sp.role==ROLE_MORTAR || sp.role==ROLE_HMG) && roleCnt[ROLE_INF]<4)
                    bias -= 2.f;
            } else if (sp.role==ROLE_HMG && !roleCnt[ROLE_HMG] && roleCnt[ROLE_INF]>=2 && o.t_sec<360.f) {
                // Cover a thin line before purchasing the fourth or fifth infantry squad.
                bias += 2.6f;
            }
            if (expert) {
                if (ost) bias+=budget.UnitBias(o,u);
                if (sov && u==1 && roleCnt[ROLE_INF]<4) bias+=2.25f;
                if (sov && u==0 && roleCnt[ROLE_ENG]==2 && roleCnt[ROLE_INF]>=3 && o.t_sec>205.f && !g_mtDone) bias+=6.f;
                if (sov && u==10 && roleCnt[ROLE_MED_TANK]<2) bias+=6.f;
                if (sov && u==11 && roleCnt[ROLE_MED_TANK] && !roleCnt[ROLE_TD] && seenArmor>1.f) bias+=10.f;
                if (sov && sp.role==ROLE_HMG && roleCnt[ROLE_INF]>=3 && !roleCnt[ROLE_HMG]) bias+=4.f;
                if (sp.role==ROLE_MORTAR) bias-=4.f;
                if (sp.role==ROLE_TD && roleCnt[ROLE_MED_TANK] && !roleCnt[ROLE_TD] && seenArmor>1.f) bias+=5.f;
            }
            pushCand(4 + u, bias, afford);
        }
    }

    // A save is one model decision, not an independent re-roll every 1.5s.
    // Drop a reservation on lost prerequisites. A retreating builder can return.
    if (g_plan >= 0) {
        int ci = 0;
        while (ci < nCands && macRec.cand_idx[ci] != g_plan) ++ci;
        if (ci == nCands) g_plan = -1;
        else {
            macRec.cand_idx[0] = g_plan;
            macRec.cand_bias[0] = macRec.cand_bias[ci];
            candAfford[0] = candAfford[ci];
            candLogits[0] = candLogits[ci];
            nCands = 1;
        }
    }
    macRec.n_cands = nCands;
    int chosenCi = SampleSoftmax(candLogits, nCands, g_tMac, g_explore, &macRec.logp_cand);
    macRec.chosen_ci = chosenCi;
    const int decision = g_plan >= 0 ? g_planStep : static_cast<int>(g_macSteps.size());
    g_macSteps.push_back(macRec);
    Observer::Begin(g_episodeCounter, int(g_macSteps.size()), macRec);

    // Emit chosen Macro command ONLY if affordable (if saveable won -> SAVE MP for tech/tank!)
    int busyBuilderId = 0;
    char tmp[256];
    if (chosenCi >= 0 && candAfford[chosenCi]) {
        int act = macRec.cand_idx[chosenCi];
        g_plan = -1;
        if (act < 4) {
            int tier = act + 1;
            g_techCredit[act] = decision;
            if (fac == COH2_FAC_GERMAN && tier >= 2 && !(o.phase_done_mask & (1 << tier))) {
                std::snprintf(tmp, sizeof(tmp), "PHASE|%d|%d;", o.bldg_eid[0], tier);
                g_cmdBuf += tmp;
            } else if (builderSqId > 0) {
                // Recall an endangered builder before paying for T3/T4.
                bool recall = false;
                if ((sov || expert) && tier>=3) for (const auto& a : o.own) if (a.sq_id==builderSqId) {
                    float d = Dist2D(a.x,a.z,o.own_hq_x,o.own_hq_z);
                    recall = d>45.f && (a.in_combat || a.hp_frac<0.55f || (expert && d>95.f));
                }
                if (recall) {
                    g_plan=act; g_planStep=decision; g_planUntil=o.t_sec+48.f;
                    std::snprintf(tmp,sizeof(tmp),"RET|%d;",builderSqId);
                } else std::snprintf(tmp, sizeof(tmp), "BUILD|%d|%d;", builderSqId, tier);
                g_cmdBuf += tmp;
                busyBuilderId = builderSqId;
            }
        } else {
            int uidx = act - 4;
            int reqB = COH2_UNITS[fac][uidx].req_bldg;
            if (o.bldg_eid[reqB] > 0) {
                g_unitCredit[uidx] = decision;
                if (uidx==mediumId && !g_medium.firstOrder) g_medium.firstOrder=o.t_sec;
                std::snprintf(tmp, sizeof(tmp), "PROD|%d|%d;", o.bldg_eid[reqB], uidx);
                g_cmdBuf += tmp;
            }
        }
    } else if (chosenCi >= 0 && !candAfford[chosenCi]) {
        int act = macRec.cand_idx[chosenCi];
        const int role = act < 4 ? -1 : COH2_UNITS[fac][act - 4].role;
        if (committed || act < 4 || role == ROLE_MED_TANK || role == ROLE_HEAVY_TANK || role == ROLE_TD ||
                (role == ROLE_AT_GUN && !roleCnt[ROLE_AT_GUN] && seenArmor >= 0.35f &&
                 roleCnt[ROLE_INF] >= 2 && !(g_paidRoles & (1u << role)))) {
            savingBig = true;
            if (g_plan < 0 && (committed || (aliveSq >= 3 && (!shortLine || (role == ROLE_AT_GUN && seenArmor >= 0.35f))))) {
                g_plan = act;
                g_planStep = decision;
                g_planUntil = o.t_sec + (sov ? 48.0f : 105.0f);
                if (g_log) g_log("GYM_SAVE t=%.1f act=%d mp=%.0f fu=%.0f",o.t_sec,act,o.mp,o.fuel);
            }
        }
    }

    // Emit Reinforce (respecting savingBig / hold_for_armor just like coh2_sim_core.h!) & HQ / Bunker / Squad Upgrades
    const bool spending = !g_cmdBuf.empty();
    int reinfIds[2] = {0};
    // The per-squad filter below already limits a reservation to one emergency
    // queue slot. A blanket Soviet veto stranded depleted squads at a funded HQ.
    if (expert && !spending && o.mp>=22.f) {
        int used=0;
        float left=o.mp-constructionCash;
        for (int pass=0;pass<2 && used<2;++pass) for (const auto& s:o.own) {
            if (used==2) break;
            if (!s.can_reinf || s.busy_build || s.retreating || s.queue>=s.max_models-s.models ||
                s.queue>=2 || s.uidx<0 || s.uidx>=COH2_NUM_UNITS) continue;
            const bool depleted = DepletedCrew(s);
            if (depleted!=(pass==0)) continue;
            if ((g_plan>=0 || committed) && (!depleted || s.queue) &&
                !(ost && s.uidx==6 && s.models<4 && !s.queue)) continue;

            if (!ost && pass && !wantReinf && !s.queue && s.models+1==s.max_models) continue;
            float cost=COH2_UNITS[fac][s.uidx].reinf_mp;
            if (left<cost || cost<=0 || Dist2D(s.x,s.z,o.own_hq_x,o.own_hq_z)>30.f) continue;
            left-=cost;
            std::snprintf(tmp,sizeof(tmp),"REINF|%d;",s.sq_id);
            g_cmdBuf+=tmp;
            reinfIds[used++]=s.sq_id;
        }
    } else if (!expert && wantReinf && !spending && o.mp >= 40.0f) {
        const bool holdForArmor = savingBig && (o.fuel >= 75.0f);
        int reinfIssued = 0;
        for (const auto& s : o.own) {
            if (s.can_reinf && s.models < s.max_models && !s.retreating) {
                if (s.busy_build) continue;
                if (!sov || s.models > 2) {
                    if ((g_plan >= 0 || holdForArmor) && s.models > 1) continue;
                    if (savingBig && s.models > 2 && 2 * s.models >= s.max_models) continue;
                }
                std::snprintf(tmp, sizeof(tmp), "REINF|%d;", s.sq_id);
                g_cmdBuf += tmp;
                reinfIds[reinfIssued++] = s.sq_id;
                if (reinfIssued >= 2) break;
            }
        }
    }
    bool package = expert && sov && !o.upg_snare && !o.upgrade_pending && !committed &&
        o.t_sec>290.f && roleCnt[ROLE_INF]>=3 && o.muni>=35 && o.mp>=150 && o.fuel>=15 &&
        (o.bldg_done_mask&4) && o.bldg_eid[0] && g_plan<0;
    if (package && g_cmdBuf.empty()) {
        std::snprintf(tmp,sizeof(tmp),"HQUPG|%d|snare;",o.bldg_eid[0]);
        g_cmdBuf+=tmp;
    } else if (wantUpg && g_cmdBuf.empty() && g_plan < 0) {
        if (fac == COH2_FAC_SOVIET) {
            if (!o.upg_heal && o.bldg_eid[0] > 0 && o.mp >= 200.0f && o.t_sec > 150.0f) {
                std::snprintf(tmp, sizeof(tmp), "HQUPG|%d|heal;", o.bldg_eid[0]);
                g_cmdBuf += tmp;
            } else if (!o.upg_snare && o.bldg_eid[0] > 0 && o.mp >= 150.0f && o.fuel >= 15.0f &&
                       (techReady || ((o.bldg_done_mask & 8) && o.fuel<70.f && home.armor))) {
                std::snprintf(tmp, sizeof(tmp), "HQUPG|%d|snare;", o.bldg_eid[0]);
                g_cmdBuf += tmp;
            }
        } else {
            // Authentic 2-step Ostheer HQ Medic Bunker
            if (!o.upg_heal && o.bunker_done_eid > 0 && o.muni >= 60.0f) {
                std::snprintf(tmp, sizeof(tmp), "HQUPG|%d|bunker_med;", o.bunker_done_eid);
                g_cmdBuf += tmp;
            } else if (!o.upg_heal && o.bunker_done_eid == 0 && !o.bunker_prog && !o.build_pending && builderSqId > 0 && builderSqId != busyBuilderId && o.mp >= 150.0f && o.t_sec > (ost ? 260.f : 150.f) && !(ost && (budget.fundThird || home.hit))) {
                std::snprintf(tmp, sizeof(tmp), "BUILD|%d|99;", builderSqId);
                g_cmdBuf += tmp;
                busyBuilderId = builderSqId;
            }
        }
    }
    // Squad weapon upgrades when muni >= 65
    int ammo=int(o.muni)-(g_cmdBuf.find("|bunker_med;")!=std::string::npos ? 60 : 0);
    if (ost && !o.upg_heal && !o.upgrade_pending && o.t_sec>=310.f && o.t_sec<430.f &&
        g_cmdBuf.find("|bunker_med;")==std::string::npos) ammo=std::max(0,ammo-60);
    if (expert) {
        Equipment(o,sov,busyBuilderId,ammo);
    } else if (o.muni >= 65.0f) {
        for (const auto& s : o.own) {
            if (s.has_upg || s.retreating || s.in_combat || s.busy_build || s.sq_id == busyBuilderId) continue;
            if ((fac == COH2_FAC_GERMAN && (s.uidx == 1 || s.uidx == 5 || s.uidx == 0)) ||
                (sov && (s.uidx == 0 || (s.uidx==1 && o.can_mobilize && techReady && s.near_hq && o.muni>=85.f &&
                 s.models>=4 && s.max_models<7 && !home.alert)))) {
                std::snprintf(tmp, sizeof(tmp), "SQUPG|%d|%d;", s.sq_id, s.uidx);
                g_cmdBuf += tmp;
                break;
            }
        }
    }

    // 3. Micro & PT_SCORER per squad (EXACT MIC_IN=48, PT_FEAT=16!)
    float axX = o.opp_hq_x - o.own_hq_x, axZ = o.opp_hq_z - o.own_hq_z;
    float axLen = std::max(1.0f, std::sqrt(axX * axX + axZ * axZ));
    float axUx = axX / axLen, axUz = axZ / axLen;
    float vpBal = static_cast<float>(vpOwn - vpEn) / 3.0f;
    // Owning a disconnected fuel point does not increase income.
    const bool lowIncome = o.fuel_rate < 17.0f;
    int vpUnowned = vpTot - vpOwn;
    int nonVpUnowned = tTot - tOwn;

    // Nearest home fuel point for corridor features
    int tgtFuel = -1;
    float bestFd = 1e9f;
    for (int i = 0; i < static_cast<int>(o.pts.size()); ++i) {
        if (o.pts[i].kind == 1 && o.pts[i].owner != 0) {
            float d = Dist2D(o.own_hq_x, o.own_hq_z, o.pts[i].x, o.pts[i].z);
            if (d < bestFd) { bestFd = d; tgtFuel = i; }
        }
    }

    // Resume abandoned incomplete building with idle engineer/pioneer first!
    int resumeEngId = 0;
    if (o.inc_bldg_eid > 0) {
        bool anyBusyBuild = false;
        for (const auto& s : o.own) {
            if (s.uidx == 0 && (s.busy_build || s.sq_id == busyBuilderId)) { anyBusyBuild = true; break; }
        }
        if (!anyBusyBuild) {
            for (const auto& s : o.own) {
                if (s.uidx == 0 && !s.retreating && !s.in_combat) {
                    resumeEngId = s.sq_id;
                    // Mirror the SCAR per-building retry window. Keep the engineer
                    // assigned while waiting so another order cannot cancel the work.
                    if (!expert || o.t_sec + .001f >= g_nextResume[o.inc_bldg_eid]) {
                        std::snprintf(tmp, sizeof(tmp), "RESUME|%d|%d;", s.sq_id, o.inc_bldg_eid);
                        g_cmdBuf += tmp;
                        if (expert) g_nextResume[o.inc_bldg_eid] = o.t_sec + 12.f;
                    }
                    break;
                }
            }
        }
    }

    {
        AssignHome(o,home,busyBuilderId,resumeEngId);
        if (expert) ContinueRepair(o,home);
        if (ost) {
            budget.Assign(o,home,busyBuilderId,resumeEngId,vpOwn);
            g_ost.RecordHome(o,home);
        }
        if (ost && budget.staging && builderSqId && !busyBuilderId && !resumeEngId &&
            !home.alert && !home.repairer && !budget.relief && !g_ost.builder) g_ost.builder=builderSqId;
        if (g_trace) std::fprintf(g_trace, "A|%d|%d|%d|%d|%d|%d|%d|%.3f|%.3f|%.5f|%d\n",
            home.alert,home.hit,home.armor,g_home.focus,g_home.guard,home.escort,home.repairer,
            home.hqLoss,home.techLoss,home.delta,committed ? reserveUnit : -1);
    }
    const bool restoreFuel = (sov || ost) && o.t_sec>=165.f && o.fuel_rate<17.f &&
        (!g_mtDone || (o.fuel_rate<=10.f && o.fuel<75.f && roleCnt[ROLE_INF]>=4 && !home.alert));
    // Keep an active economic capture through the decap and capture phases.
    // Cover a second route during fuel starvation without stripping the VP line.
    int economyId = 0, spareId = 0;
    float economyCost = 1e9f, spareCost = 1e9f;
    const bool reclaim = ost && o.t_sec>=170.f && nonVpUnowned && (!home.hit || o.fuel_rate<=10.f);
    if (!reclaim && (sov || ost) && g_homeFuelBias > 0 && nonVpUnowned && (o.fuel_rate < 23 || vpOwn >= 2)) {
        for (const auto& a : o.own) {
            if (a.uidx < 0 || a.uidx > (ost ? 1 : 2) || a.retreating || a.busy_build || a.in_combat || a.sq_id == busyBuilderId ||
                a.sq_id == resumeEngId || a.sq_id==home.repairer || a.sq_id==home.escort || a.models < 3) continue;
            const bool assigned = a.target_pt >= 0 && a.target_pt < static_cast<int>(o.pts.size());
            const bool onVP = assigned && o.pts[a.target_pt].kind == 3;
            if (onVP && o.pts[a.target_pt].owner != 0 && g_captureOrders.count(a.sq_id)) continue;
            if (a.uidx && (o.t_sec < 135.f || roleCnt[ROLE_INF] < 3 || (vpOwn < 2 && !restoreFuel))) continue;
            if (a.hp_frac<0.45f || a.supp>0.4f) continue;
            float cost = Dist2D(a.x,a.z,o.own_hq_x,o.own_hq_z) + (onVP ? 100.f : 0.f)
                         - (assigned && !onVP ? 300.f : 0.f) + (a.uidx ? 250.f : 0.f);
            if (cost < economyCost) {
                spareCost = economyCost; spareId = economyId;
                economyId = a.sq_id; economyCost = cost;
            } else if (cost < spareCost) { spareId = a.sq_id; spareCost = cost; }
        }
        if ((vpOwn < 2 && !(restoreFuel && vpOwn && roleCnt[ROLE_INF]>=3 && o.fuel_rate<=10.f)) ||
            roleCnt[ROLE_INF] < 3 || o.fuel_rate >= 20.f || home.alert) spareId = 0;
    }
    if (reclaim) {
        // Restore nearby territory even with flags held further up the map.
        // An ongoing capture gets preference through the neutral phase.
        for (const auto& a:o.own) {
            if (a.uidx!=0 && a.uidx!=1) continue;
            if (a.sq_id==budget.relief || a.sq_id==budget.keeper || a.sq_id==g_ost.builder ||
                a.sq_id==budget.reserveEscort || (a.can_reinf && a.models<a.max_models)) continue;
            if (a.retreating || a.busy_build || a.sq_id==busyBuilderId || a.sq_id==resumeEngId ||
                a.sq_id==home.repairer || a.sq_id==home.escort || a.models<3 || a.hp_frac<.50f) continue;
            const bool assigned = a.target_pt>=0 && a.target_pt<int(o.pts.size());
            const auto* target = assigned ? &o.pts[a.target_pt] : nullptr;
            const bool active = target && target->owner!=0 && g_captureOrders.count(a.sq_id);
            if (active && target->kind==3 && Dist2D(a.x,a.z,target->x,target->z)<22.f) continue;
            float cost=Dist2D(a.x,a.z,o.own_hq_x,o.own_hq_z) + (a.uidx ? 40.f : 0.f)
                + (a.in_combat ? 120.f : 0.f) - (active && target->kind!=3 ? 240.f : 0.f);
            if (cost<economyCost) {
                spareCost=economyCost; spareId=economyId;
                economyCost=cost; economyId=a.sq_id;
            } else if (cost<spareCost) {spareCost=cost; spareId=a.sq_id;}
        }
        if (o.fuel_rate>29.f || (vpOwn==0 && o.fuel_rate>20.f)) economyId=0;
        if (roleCnt[ROLE_ENG]+roleCnt[ROLE_INF]<5 || o.fuel_rate>=13.f) spareId=0;
    }
    // VPs can still bleed while the bank and the kill count look healthy.
    // During a deficit keep a single connection runner. Don't let a nearby
    // non-VP absorb the other squads' flag choices in the same decision.
    const bool takeFlags = ost && o.t_sec>=550.f && vpOwn<2 && !home.hit;
    if (takeFlags) {
        if (o.fuel_rate>=20.f || (o.own_vp<95.f && g_mtDone)) economyId=0;
        spareId=0;
    }
    int raidId=0;
    if (ost && o.t_sec>85.f && nonVpUnowned && o.fuel_rate>=13.f && !home.alert &&
        roleCnt[ROLE_ENG]+roleCnt[ROLE_INF]>=4 && (o.t_sec<480.f || (vpOwn>=2 && o.fuel_rate>=23.f))) {
        float best=1e9f;
        for(const auto& v:o.own) {
            if(v.uidx!=0 && v.uidx!=1) continue;
            if(v.sq_id==budget.relief || v.sq_id==budget.keeper) continue;
            if(v.busy_build || v.retreating || v.sq_id==economyId || v.sq_id==home.repairer || v.sq_id==g_ost.builder ||
               v.sq_id==busyBuilderId || v.sq_id==resumeEngId || v.models<3 || v.hp_frac<.52f) continue;
            float d=Dist2D(v.x,v.z,o.opp_hq_x,o.opp_hq_z);
            float score=d+v.uidx*55.f+v.in_combat*95.f;
            if(v.target_pt>=0 && v.target_pt<int(o.pts.size())) {
                auto& p=o.pts[v.target_pt];
                if(p.kind!=3 && p.owner!=0 && Dist2D(p.x,p.z,o.opp_hq_x,o.opp_hq_z)<.4f*axLen) score-=220;
            }
            if(score<best) { best=score; raidId=v.sq_id; }
        }
    }
    for (size_t si = 0; si < o.own.size(); ++si) {
        const auto& s = o.own[si];
        const bool economy = s.sq_id == economyId || s.sq_id == spareId || (ost && s.sq_id==raidId);
        if (s.retreating || s.busy_build || s.sq_id == busyBuilderId || s.sq_id == resumeEngId) {
            g_captureOrders.erase(s.sq_id);
            g_lastTargetPt.erase(s.sq_id);
            g_lastIssuedOp.erase(s.sq_id);
            continue;
        }
        if (DepletedCrew(s) && (s.sq_id == reinfIds[0] || s.sq_id == reinfIds[1])) continue;
        if (s.uidx < 0 || s.uidx >= COH2_NUM_UNITS) continue;
        const Coh2UnitSpec& u = COH2_UNITS[fac][s.uidx];

        // Nearest visible enemy, vehicle, HMG, damaged ally vehicle
        float dHq = Dist2D(s.x, s.z, o.own_hq_x, o.own_hq_z);
        const bool gun = u.role==ROLE_AT_GUN;
        const bool tank = u.is_vehicle;
        // The only PaK covers the inner approach, including before first contact.
        const bool anchor = gun && g_home.guard==s.sq_id && (ost || home.alert || (sov && (!expert || roleCnt[ROLE_AT_GUN]>1)));
        const bool escort = s.sq_id==home.escort || (ost && s.sq_id==budget.reserveEscort);
        const bool respond = tank && (s.sq_id==home.responder || home.vehicleCount>=2 || home.hit || dHq<60.f);
        const bool defend = anchor || (home.alert && (gun || respond || escort ||
                            (u.role==ROLE_HMG && home.infantry>=0 && (!ost || home.hit || dHq<90.f))));
        const bool helping = ost && s.sq_id==budget.relief;
        const bool repair = home.repairer==s.sq_id || helping;
        const bool repairBuilding = repair && home.building;
        if (ost && g_ost.builder==s.sq_id && !repair && !home.alert) {
            if (dHq>30.f && (g_lastIssuedOp[s.sq_id]!=5 || o.t_sec-g_lastIssuedSec[s.sq_id]>=6.f)) {
                std::snprintf(tmp,sizeof(tmp),"RET|%d;",s.sq_id);
                g_cmdBuf+=tmp;
                g_lastIssuedSec[s.sq_id]=o.t_sec;
                g_lastIssuedOp[s.sq_id]=5;
            }
            g_captureOrders.erase(s.sq_id);
            g_lastTargetPt.erase(s.sq_id);
            continue;
        }
        int priorityEnemy = -1, localVehicle=-1;
        bool screened = false, enemyAT = false, covered = false, lineNear = false;
        float priorityDist = 1e9f;
        int nearE = -1; float nearEd = 999.0f, nearVehD = 160.0f, nearHmgD = 120.0f;
        float localEnemy = 0.0f, localAlly = SquadPower(fac, s.uidx, s.hp_frac);
        int nearDmgVehId = 0; float nearDmgVehD = sov ? 250.f : 150.f; float nearSuppD = 80.0f;
        for (size_t j = 0; j < o.own.size(); ++j) {
            if (j == si || o.own[j].retreating) continue;
            float d = Dist2D(s.x, s.z, o.own[j].x, o.own[j].z);
            if (d < 50.0f) localAlly += SquadPower(fac, o.own[j].uidx, o.own[j].hp_frac);
            if (o.own[j].uidx >= 0 && o.own[j].uidx < COH2_NUM_UNITS) {
                const Coh2UnitSpec& ju = COH2_UNITS[fac][o.own[j].uidx];
                if (ost && d<46.f && (ju.role==ROLE_AT_GUN || ju.role==ROLE_TD ||
                    ju.role==ROLE_MED_TANK || (o.own[j].uidx==5 && o.own[j].has_upg))) covered=true;
                if (d<36.f && (ju.role==ROLE_ENG || ju.role==ROLE_INF || ju.role==ROLE_HMG)) screened=true;
                if (ost && d<38.f && (ju.role==ROLE_ENG || ju.role==ROLE_INF) && o.own[j].models>=3) lineNear=true;
                if (ju.is_vehicle && o.own[j].hp_frac < 0.85f && d < nearDmgVehD &&
                    (!sov || (d < 72.f && !o.own[j].in_combat && !home.alert))) {
                    nearDmgVehD = d; nearDmgVehId = o.own[j].sq_id;
                }
                if ((ju.role == ROLE_HMG || ju.role == ROLE_AT_GUN) && d < nearSuppD) nearSuppD = d;
            }
        }
        for (int j = 0; j < static_cast<int>(o.en.size()); ++j) {
            const auto& e = o.en[j];
            float d = Dist2D(s.x, s.z, e.x, e.z);
            if (d < 50.0f) localEnemy += (e.is_veh ? 2.5f : 1.0f) * std::clamp(e.hp_frac, 0.2f, 1.0f);
            if (d < nearEd) { nearEd = d; nearE = j; }
            if ((gun || u.role == ROLE_TD) && e.is_veh && d <= 56.f && d < priorityDist) {
                priorityEnemy = j; priorityDist = d;
            }
            if (sov && u.role == ROLE_MED_TANK && !e.is_veh && d < 37.f && d < priorityDist) {
                for (const auto& p : o.pts) if (p.kind == 3 && Dist2D(e.x,e.z,p.x,p.z) < 15.f) {
                    priorityEnemy = j; priorityDist = d; break;
                }
            }
            if (e.is_veh && d < nearVehD) { nearVehD = d; localVehicle=j; }
            if (e.is_hmg && d < nearHmgD) nearHmgD = d;
            if (e.is_at && d<52.f) enemyAT=true;
        }

        bool snare = s.uidx==1 && (sov ? o.upg_snare : expert && (o.bldg_done_mask&2)) &&
                     (expert ? ammo : o.muni)>=25 && s.models>=(expert && !sov ? 2 : 3) &&
                     s.hp_frac>=0.35f && s.supp<0.5f && nearVehD<=(sov ? 15.f : 17.5f) &&
                     o.t_sec>=g_home.snareUntil[s.sq_id];
        bool equippedAT=expert && !sov && s.uidx==5 && s.has_upg && nearVehD<34.f;
        int area=expert && !snare && !repair && !equippedAT ? AreaTarget(o,s,sov,ammo) : -1;
        if (repair) nearDmgVehId = helping ? budget.secondVehicle : repairBuilding ? home.building : home.vehicleRepair;
        if (defend || tank || gun || snare) {
            // Only issue direct attacks within reach. A distant alert is a
            // position order, so a retreating contact cannot drag the guard away.
            int target = -1;
            float reach = gun || u.role==ROLE_TD ? 57.f : tank ? 39.f : 34.f;
            auto inReach = [&](int j) {
                return j>=0 && Dist2D(s.x,s.z,o.en[j].x,o.en[j].z)<=reach;
            };
            if (snare) target = localVehicle;
            else if ((tank || gun || (sov ? s.uidx==12 : s.uidx==5)) && inReach(home.vehicle)) target=home.vehicle;
            else if ((tank || gun) && inReach(localVehicle)) target=localVehicle;
            else if (defend && !gun && inReach(home.infantry)) target=home.infantry;
            else if (!defend && tank && inReach(priorityEnemy)) target=priorityEnemy;
            priorityEnemy = target;
            if (target>=0) priorityDist = Dist2D(s.x,s.z,o.en[target].x,o.en[target].z);
        }
        const bool closingFlag = takeFlags && s.target_pt>=0 && s.target_pt<int(o.pts.size()) &&
            o.pts[s.target_pt].kind==3 && o.pts[s.target_pt].owner!=0 &&
            Dist2D(s.x,s.z,o.pts[s.target_pt].x,o.pts[s.target_pt].z)<42.f;
        const bool marching = ost && s.capturing && s.target_pt>=0 && s.target_pt<int(o.pts.size()) &&
            Dist2D(s.x,s.z,o.pts[s.target_pt].x,o.pts[s.target_pt].z)>16.f;
        if (ost && (!closingFlag || (marching && s.has_upg)) && (s.uidx==1 || s.uidx==5) && !snare && area<0 &&
            (!s.capturing || marching) && (s.in_combat || s.has_upg) && s.models>=3 && !defend) {
            float score=-1e9f;
            for (int i=0;i<int(o.en.size());++i) {
                const auto& e=o.en[i];
                float d=Dist2D(e.x,e.z,s.x,s.z);
                float v=30.f*(1.f-e.hp_frac)-d;
                if (!e.is_veh && d<(s.uidx==1 ? 34.f : 21.f) && v>score) {score=v; priorityEnemy=i;}
            }
        }
        if (expert) {
            if (equippedAT) priorityEnemy=localVehicle;
            else if (area>=0) priorityEnemy=area;
            if (priorityEnemy<0 && !gun && !repair && !s.capturing && !s.moving &&
                (tank || u.role==ROLE_HMG || (sov && s.in_combat && s.has_upg))) {
                float value=-1e9f;
                for (int i=0;i<int(o.en.size());++i) {
                    const auto& e=o.en[i];
                    float d=Dist2D(e.x,e.z,s.x,s.z);
                    if (e.is_veh || d>(u.role==ROLE_HMG ? 39.f : tank ? 36.f : 30.f)) continue;
                    float val=(1.f-e.hp_frac)*24.f-d+15.f*(e.is_at && tank);
                    if (val>value) { priorityEnemy=i; value=val; }
                }
            }
            if (priorityEnemy>=0) priorityDist=Dist2D(s.x,s.z,o.en[priorityEnemy].x,o.en[priorityEnemy].z);
        }
        const float closest = nearEd;
        const bool priority = priorityEnemy >= 0;
        if (priority) { nearE = priorityEnemy; nearEd = priorityDist; }
        const bool capper = !u.is_vehicle && !u.is_team_weapon && u.cap_rate > 0.01f;
        const bool atRisk = !u.is_vehicle && (DepletedCrew(s) || s.hp_frac < 0.40f || s.supp >= 0.65f);
        const bool haveTarget = s.target_pt >= 0 && s.target_pt < static_cast<int>(o.pts.size());
        const bool vpTarget = haveTarget && o.pts[s.target_pt].kind == 3;
        const float elapsed = o.t_sec - g_lastIssuedSec[s.sq_id];
        const bool fallBack = tank && dHq>28.f && (s.hp_frac<0.56f ||
            (ost && s.uidx!=7 && (s.hp_frac<.63f || (s.hp_frac<.81f && (enemyAT || nearVehD<45.f) && !lineNear))) ||
            (s.hp_frac<=0.76f && (enemyAT || nearVehD<48.f) && !home.armor));
        const bool pullCrew = gun && dHq>23.f && !(ost && priority && s.models>=3 && dHq<42.f) &&
            (s.models<=(sov ? 4 : ost ? 3 : 2) || s.hp_frac<(ost ? .57f : .52f) ||
             (ost && !lineNear && dHq>58.f && closest<26.f && nearVehD>closest) || (!screened && closest<23.f && !priority));
        const bool withdrawTeam = (u.role==ROLE_HMG || u.role==ROLE_MORTAR) && dHq>(ost ? 31.f : 40.f) &&
            (s.models<=((sov || ost) ? 3 : 2) || s.hp_frac<(ost ? .53f : .45f) ||
             (ost && !lineNear && !covered && nearVehD<35.f && s.in_combat && s.hp_frac<.80f) ||
             (s.models<=(sov ? 4 : 3) && closest<24.f && !screened));
        const bool exposed = ost && nearVehD<34.f && !covered && !equippedAT && !snare;
        const bool withdrawSmall = ost && capper && dHq>31.f && (s.models<=2 ||
            (s.in_combat && (s.hp_frac<.46f || (s.models==3 && (s.hp_frac<.56f ||
             (!lineNear && !screened && localEnemy>1.6f && closest<24.f) || s.supp>=.65f)))));
        const bool urgent=withdrawSmall || (expert && capper && dHq>35.f && !snare &&
            ((exposed && s.in_combat && (s.models<=3 || s.hp_frac<.72f)) ||
            (s.models<=(sov ? 2 : 1) || (s.models<=2 && (s.in_combat || closest<37.f)) || s.hp_frac<0.34f || (s.hp_frac<0.47f && closest<24.f && !screened))));
        // Don't let an old CAP/attack cooldown or a priority target silently
        // remove a legal retreat. Keep the action choice with the micro head.
        const bool canBreakOff = sov && expert && capper && s.in_combat && dHq>35.f &&
            (s.hp_frac<.45f || DepletedCrew(s) || s.supp>=.70f);
        if (expert) {
            // A RET may take a few ticks to register. Retry on a timeout,
            // and always let a new emergency interrupt a field order.
            if ((ost ? (urgent || withdrawTeam) : (capper || withdrawTeam)) &&
                g_lastIssuedOp[s.sq_id]==5 && elapsed<6.f) continue;
            if (ost && gun && !priority && !pullCrew && g_lastIssuedOp[s.sq_id]==7 &&
                g_lastIssuedArg[s.sq_id]==g_home.focus && elapsed<(s.moving ? 24.f : 12.f)) continue;
            if (ost && !tank && !defend && !repair && dHq<29.f && !s.in_combat && o.upg_heal &&
                s.hp_frac<.83f && elapsed<36.f && !g_lastIssuedOp[s.sq_id]) continue;
            if (ost && !defend && u.role==ROLE_HMG && !withdrawTeam) {
                if (s.setup && dHq>42.f && (closest<44.f || elapsed<(takeFlags ? 58.f : 115.f))) continue;
                if (g_lastIssuedOp[s.sq_id]==2 && elapsed<36.f && (s.moving || elapsed<8.f)) continue;
            }
            if (!tank && RecoverCrew(o,s,dHq,(home.hit && priority) ||
                (ost && (priority || (repairBuilding && home.hit) || !o.bldg_eid[0])))) continue;
            if (tank && g_expert.repairing==s.sq_id && dHq<42.f && s.hp_frac<0.88f &&
                !s.in_combat && !home.hit && !priority && o.t_sec-g_expert.repairProgress<25.f) continue;
            if (g_lastIssuedOp[s.sq_id]==8 && elapsed<4.5f && !urgent && !canBreakOff) continue;
            if (g_lastIssuedOp[s.sq_id]==3 && elapsed<4.5f && !urgent && !canBreakOff && !snare && !fallBack && !withdrawTeam && !pullCrew && !repair &&
                !(ost && defend && home.vehicle>=0 && g_lastIssuedArg[s.sq_id]!=g_home.focus)) continue;
            if (!urgent && !canBreakOff && !priority && !defend && !repair && !pullCrew && !withdrawTeam && !fallBack) {
                if (u.is_team_weapon && s.in_combat && s.hp_frac>=0.5f && elapsed<20.f) continue;
                if (!sov && u.role==ROLE_HMG && s.setup && vpTarget && (closest<40.f ||
                    (Dist2D(s.x,s.z,o.pts[s.target_pt].x,o.pts[s.target_pt].z)<38.f && elapsed<60.f))) continue;
                if (capper && haveTarget && g_lastIssuedOp[s.sq_id]==1 && elapsed<38.f &&
                    o.pts[s.target_pt].owner!=0 && s.supp<0.5f && (s.capturing ||
                    Dist2D(s.x,s.z,o.pts[s.target_pt].x,o.pts[s.target_pt].z)<13.f)) continue;

            }
        }
        // RET clears the last opcode on the next tick but retains the time.
        // Wait for actual crew/health recovery instead of re-entering the
        // withdrawal mask immediately outside HQ. Don't stall under attack.
        if (!u.is_vehicle && dHq<28.f && !s.in_combat && !defend && !repair && !priority &&
            !s.retreating && g_lastIssuedOp[s.sq_id]==0 && g_lastIssuedSec[s.sq_id]>0.f &&
            elapsed<42.f && ((s.can_reinf && s.models<=std::max(2,s.max_models/2)) ||
                             (o.upg_heal && s.hp_frac<0.62f))) continue;
        if (!urgent && !canBreakOff && (sov || ost || repair || gun || tank || defend || withdrawTeam)) {
            if (g_lastIssuedOp[s.sq_id]==8 && elapsed<4.5f) continue;
            if (defend && !priority && !fallBack && !pullCrew && !g_recover.count(s.sq_id) &&
                g_lastIssuedOp[s.sq_id]==7) {
                const auto post=HomePoint(o,home,u,axUx,axUz);
                if ((Dist2D(s.x,s.z,post.x,post.z)<10.f &&
                     (!ost || !gun || (s.setup && g_lastIssuedArg[s.sq_id]==g_home.focus) || elapsed<12.f)) ||
                    (s.moving && elapsed<10.f)) continue;
            }
            if (repair && g_lastIssuedOp[s.sq_id]==6 && g_lastIssuedArg[s.sq_id]==nearDmgVehId &&
                elapsed<18.f) continue;
            if (gun && g_lastIssuedOp[s.sq_id]==5 && (!priority || pullCrew) && dHq>20.f &&
                (s.moving || elapsed<4.f) && elapsed<36.f) continue;
            if (gun && !priority && dHq<24.f && s.models<=(sov ? 4 : 2) && s.can_reinf && elapsed<22.f) continue;
            // Once retreat was chosen, don't bounce across the 30m retreat mask.
            // A timeout releases the squad if no engineer can help.
            auto recovery = g_recover.find(s.sq_id);
            if (recovery != g_recover.end()) {
                auto& r = recovery->second;
                if (s.hp_frac > r.lastHp + 0.005f) r.lastGain = o.t_sec;
                r.lastHp = s.hp_frac;
                if (s.hp_frac >= 0.88f || o.t_sec-r.lastGain > 65.f || o.t_sec-r.started > 120.f) {
                    g_recover.erase(recovery);
                } else if (!(home.alert && dHq<42.f && priority)) {
                    if (dHq > 25.f && !s.moving && elapsed >= 6.f) {
                        std::snprintf(tmp, sizeof(tmp), "MOVE|%d|%.1f|%.1f;", s.sq_id, o.own_hq_x, o.own_hq_z);
                        g_cmdBuf += tmp;
                        g_lastIssuedSec[s.sq_id] = o.t_sec;
                    }
                    continue;
                }
            }
            if (!repair && !home.alert && !atRisk && g_lastIssuedOp[s.sq_id] == 6 && elapsed < 30.f && !s.in_combat) {
                bool repairing = false;
                for (const auto& a : o.own)
                    if (a.sq_id == g_lastIssuedArg[s.sq_id] && a.hp_frac < 0.92f) repairing = true;
                if (repairing) continue;
            }
            if (!priority && !repair && s.can_reinf && dHq < 32.f && !s.in_combat &&
                (s.sq_id == reinfIds[0] || s.sq_id == reinfIds[1])) continue;
            if (sov && haveTarget && !vpTarget && capper && !atRisk && !defend && !repair && !priority &&
                g_lastIssuedOp[s.sq_id]==1 && elapsed<50.f && o.pts[s.target_pt].owner!=0 &&
                (!s.in_combat || closest>28.f) &&
                (s.capturing || Dist2D(s.x,s.z,o.pts[s.target_pt].x,o.pts[s.target_pt].z)<12.f)) continue;
            if (vpTarget && !atRisk && !priority && !defend && !repair && !fallBack && !pullCrew && !withdrawTeam) {
                const auto& p = o.pts[s.target_pt];
                const float dp = Dist2D(s.x,s.z,p.x,p.z);
                if (p.owner != 0 && capper && g_lastIssuedOp[s.sq_id] == 1 &&
                    ((dp < 12.f && elapsed < 48.f) || (s.moving && elapsed < 27.f) || elapsed < 4.f)) continue;
                if (g_lastIssuedOp[s.sq_id] == 2 && (!capper || p.owner == 0) &&
                    elapsed < (u.is_team_weapon ? 16.f : 7.f) &&
                    (s.moving || dp < (u.is_team_weapon ? 58.f : 38.f) || elapsed < 3.f)) continue;
            }
        }
        // Finish-capture discipline when uncontested
        if (!urgent && !sov && !defend && !repair && s.capturing && capper && s.supp < 0.25f && (nearE < 0 || nearEd > 34.0f)) {
            continue;
        }

        // A team weapon cannot capture. Re-issuing AMOVE at every tick
        // repeatedly cancels setup. Keep the accepted movement for a short
        // interval and resample when the objective changes hands.
        if (!sov && !defend && !priority && !pullCrew && !withdrawTeam && u.is_team_weapon && haveTarget &&
            o.pts[s.target_pt].owner != 0 && g_lastIssuedOp[s.sq_id] == 2 &&
            g_lastIssuedArg[s.sq_id] == o.pts[s.target_pt].eid &&
            o.t_sec-g_lastIssuedSec[s.sq_id] < 12.0f) continue;
        auto active = g_captureOrders.find(s.sq_id);
        if (!urgent && active != g_captureOrders.end() && !defend && !repair && !priority &&
            (!sov || (!vpTarget && !atRisk && (economy || vpOwn >= 2)))) {
            const auto& a = active->second;
            // Avoid cancelling an uncontested march on the very next decision.
            if (o.t_sec-a.issued < 32.0f && !s.in_combat && s.supp < 0.25f &&
                (nearE < 0 || nearEd > 35.0f) && (s.moving || o.t_sec-a.issued < 12.0f)) continue;
        }

        float nearVpD = 250.0f, nearFuD = 250.0f, nearAnyD = 250.0f, cutD = 500.0f;
        bool hasVpU = false, hasFuU = false, hasAnyU = false, hasEnPt = false;
        for (const auto& pt : o.pts) {
            float dp = Dist2D(s.x, s.z, pt.x, pt.z);
            if (pt.owner != 0) {
                if (!hasAnyU || dp < nearAnyD) { nearAnyD = dp; hasAnyU = true; }
                if (pt.kind == 3 && (!hasVpU || dp < nearVpD)) { nearVpD = dp; hasVpU = true; }
                if (pt.kind == 1 && (!hasFuU || dp < nearFuD)) { nearFuD = dp; hasFuU = true; }
            }
            if (pt.kind != 3 && pt.owner == 1) { cutD = std::min(cutD, dp); hasEnPt = true; }
        }

        int alliesVp = 0, alliesFuel = 0, alliesCapFuel = 0;
        for (size_t j = 0; j < o.own.size(); ++j) {
            if (j == si || o.own[j].retreating) continue;
            int om = o.own[j].assigned_ord;
            if (om == 0) ++alliesVp;
            else if (om == 1 || om == 2 || om == 3) {
                ++alliesFuel;
                if (g_captureOrders.count(o.own[j].sq_id)) ++alliesCapFuel;
            }
        }

        float sx[MIC_IN]{};
        sx[0] = static_cast<float>(u.role) / 8.0f;
        sx[1] = u.is_vehicle ? s.hp_frac : (static_cast<float>(s.models) / std::max(1, s.max_models));
        sx[2] = s.hp_frac;
        sx[3] = s.supp;
        sx[4] = s.in_cover ? 1.0f : 0.0f;
        sx[5] = static_cast<float>(s.vet) / 3.0f;
        sx[6] = (u.abil != 0 && o.muni >= 30.0f) ? 1.0f : 0.0f;
        sx[7] = u.is_vehicle ? 1.0f : 0.0f;
        sx[8] = u.is_team_weapon ? 1.0f : 0.0f;
        float rx = s.x - o.own_hq_x, rz = s.z - o.own_hq_z;
        sx[9]  = coh2_clampf((rx * axUx + rz * axUz) / axLen * 2.0f - 1.0f, -1.0f, 1.0f);
        sx[10] = coh2_clampf((-rx * axUz + rz * axUx) / (axLen * 0.5f), -1.0f, 1.0f);
        sx[11] = coh2_clampf(dHq / 250.0f, 0.0f, 2.0f);
        sx[12] = (Dist2D(s.x, s.z, o.opp_hq_x, o.opp_hq_z) < 75.0f) ? 1.0f : 0.0f;
        sx[13] = vpBal;
        if (nearE >= 0) {
            const auto& e = o.en[nearE];
            float inv = 1.0f / (nearEd + 1e-4f);
            float edx = (e.x - s.x) * inv, edz = (e.z - s.z) * inv;
            sx[14] = 1.0f;
            sx[15] = coh2_clampf(nearEd / 80.0f, 0.0f, 2.0f);
            sx[16] = edx * axUx + edz * axUz;
            sx[17] = -edx * axUz + edz * axUx;
            sx[18] = (!e.is_veh && !e.is_hmg && !e.is_at && !e.is_mortar) ? 1.0f : 0.0f;
            sx[19] = e.is_hmg ? 1.0f : 0.0f;
            sx[20] = e.is_at ? 1.0f : 0.0f;
            sx[21] = e.is_veh ? 1.0f : 0.0f;
        }
        sx[22] = coh2_clampf(localAlly / 10.0f, 0.0f, 2.0f);
        sx[23] = coh2_clampf(localEnemy / 10.0f, 0.0f, 2.0f);
        sx[24] = (localAlly - localEnemy) / (localAlly + localEnemy + 1.0f);
        sx[25] = coh2_clampf(nearSuppD / 80.0f, 0.0f, 2.0f);
        sx[26] = hasVpU ? coh2_clampf(nearVpD / 250.0f, 0.0f, 2.0f) : 1.0f;
        sx[27] = hasFuU ? coh2_clampf(nearFuD / 250.0f, 0.0f, 2.0f) : 1.0f;
        sx[28] = hasAnyU ? coh2_clampf(nearAnyD / 250.0f, 0.0f, 2.0f) : 1.0f;
        sx[29] = coh2_clampf(static_cast<float>(alliesVp - alliesFuel) / 3.0f, -1.0f, 1.0f);
        sx[30] = (nearDmgVehId > 0) ? coh2_clampf(nearDmgVehD / 100.0f, 0.0f, 1.5f) : 1.5f;
        for (int k = 0; k < MAC_CTX_DIM; ++k) sx[31 + k] = std::tanh(mout[25 + k]);
        sx[36] = coh2_clampf(o.fuel_rate / 30.0f, 0.0f, 2.0f);
        // Keep this legacy feature stable. Expert German supply uses mx[16].
        sx[37] = mx[50];
        sx[38] = coh2_clampf(static_cast<float>(vpOwn) / 3.0f, 0.0f, 1.0f);
        sx[39] = s.garrisoned ? 0.0f : 1.5f;
        sx[40] = s.garrisoned ? 1.0f : 0.0f;
        sx[41] = coh2_clampf(nearVehD / 80.0f, 0.0f, 2.0f);
        sx[42] = coh2_clampf(nearHmgD / 60.0f, 0.0f, 2.0f);
        sx[43] = (nearE >= 0) ? coh2_clampf(o.en[nearE].hp_frac, 0.0f, 1.0f) : 1.0f;
        sx[44] = expert ? (s.has_upg ? 1.f : s.blocked ? 0.5f : 0.f) : sx[43];
        sx[45] = hasEnPt ? (cutD / 250.0f) : 1.0f;
        sx[46] = o.upg_heal ? 1.0f : 0.0f;
        sx[47] = coh2_clampf(o.t_sec / 1200.0f, 0.0f, 2.0f);

        // Legal 12-bit mask + biases matching coh2_sim_core.h
        uint32_t omask = 0x0FFFu;
        float obias[12]{};
        if (u.cap_rate <= 0.01f) {
            obias[0] -= 1.5f; obias[1] -= 1.5f; obias[2] -= 2.0f; obias[3] -= 2.0f;
        }
        if ((sov || ost) ? vpTot == 0 : vpUnowned == 0) omask &= ~1u;
        if (nonVpUnowned == 0) omask &= ~14u;
        if (!sov && (!ost || o.t_sec<=165.f) && g_homeFuelBias > 0.0f && !u.is_team_weapon && !u.is_vehicle && u.cap_rate > 0.01f &&
            nonVpUnowned > 0 && !s.in_combat && (nearE < 0 || nearEd > 26.0f)) {
            // The first cappers should be able to contest a supply route even
            // when the transferred policy strongly prefers the VP order.
            const int goal = lowIncome ? 2 : 1;
            if (alliesCapFuel < goal) {
                obias[1] += g_homeFuelBias * (lowIncome ? 1.0f : 0.65f);
                obias[2] += lowIncome ? 2.1f : 1.2f;
                if (alliesVp > 0) obias[0] -= 0.8f;
            }
        }
        omask &= ~(1u << 8); // ORD_GARRISON_SET
        if (nearE < 0) {
            omask &= ~((1u << 4) | (1u << 5) | (1u << 6) | (1u << 9));
            obias[7] -= 3.0f;
        }
        if (!(u.role == ROLE_ENG && nearDmgVehId > 0)) omask &= ~(1u << 11);
        // Exact coh2_sim_core.h ORD_RETREAT_HQ masking: NEVER phantom-retreat healthy squads!
        bool healthySafeInf = (!u.is_vehicle && s.models >= 3 && s.hp_frac >= 0.45f && s.supp < 0.70f);
        bool healthySafeVeh = (u.is_vehicle && s.hp_frac >= 0.72f);
        if (healthySafeInf || healthySafeVeh || u.is_team_weapon || dHq < 30.0f) {
            omask &= ~(1u << 10);
        } else if (!u.is_vehicle && dHq > 35.0f && nearE >= 0) {
            bool nearWipe = (s.models <= 1) || (s.models <= 2 && (s.max_models <= 4 || s.hp_frac < 0.42f))
                         || (s.supp >= 0.70f && s.models <= 2);
            if (nearWipe) obias[10] += 4.5f;
        } else if (u.is_vehicle && dHq > 40.0f && s.hp_frac < 0.36f && nearE >= 0) {
            obias[10] += 4.0f;
        }
        if (!u.is_vehicle) obias[9] -= 2.5f;
        if (sov || (ost && o.t_sec>165.f)) {
            if ((economy || (expert && s.uidx==0 && nonVpUnowned && o.fuel_rate<(ost ? 29.f : 24.f) && (!ost || alliesCapFuel<2))) && nearEd > 30.f) {
                obias[1] += g_homeFuelBias * (lowIncome ? 1.35f : 1.05f);
                obias[2] += lowIncome ? 1.7f : 1.0f;
                if (restoreFuel) obias[1] += 0.9f;
            } else if (vpTot) {
                obias[0] += (vpOwn < 2 ? 1.15f : 0.45f) + (capper ? 0.f : 1.5f);
                if (!capper) omask &= ~14u;
            }
            if (atRisk && !u.is_team_weapon && dHq > 35.f && (s.in_combat || nearEd < 40.f || s.models < 3)) {
                omask |= (1u << 10);
                obias[10] += 3.2f;
            }
            if (u.is_vehicle && s.hp_frac >= 0.48f && nearVehD > 38.f) omask &= ~(1u << 10);
            if (u.is_vehicle && s.hp_frac < 0.40f && dHq > 30.f) obias[10] += 4.5f;
            if (u.role == ROLE_ENG && nearDmgVehId && !s.in_combat && !atRisk) {
                obias[11] += g_recover.count(nearDmgVehId) ? 6.0f : 2.0f;
            }
            if (priority) obias[4] += 5.f;
            if (nearEd > (u.is_team_weapon ? 56.f : 40.f) && !priority) omask &= ~((1u<<4)|(1u<<5)|(1u<<6)|(1u<<9));
            if (nearE < 0) omask &= ~(1u<<7);
            if (u.is_team_weapon) omask &= ~((1u<<5)|(1u<<6)|(1u<<9));
        }
        {
            // Store emergency constraints in the behavior mask itself so the
            // updater recomputes the same likelihood. Keep front-line CAPs legal
            // for everyone except the selected responders.
            if (gun) omask &= ~((1u<<4)|(1u<<5)|(1u<<6)|(1u<<7)|(1u<<9));
            if (ost && urgent) omask=1u<<10;
            else if (repair) omask = 1u<<11;
            else if (pullCrew || fallBack || withdrawTeam || urgent) omask = 1u<<10;
            else if (ost && !defend && !gun && !snare && area<0 && !equippedAT && vpTot &&
                     (capper || tank || u.role==ROLE_HMG)) {
                // Route, nearby combat and disengagement are different executable
                // orders. Keep the chosen mask and biases in the PPO record.
                omask=1u;
                if (capper && nonVpUnowned && !atRisk) {
                    omask|=g_ost.routeMask;
                    const bool opening=o.t_sec<148.f;
                    const bool connect=opening ? alliesCapFuel<2 && (alliesVp>=2 || o.t_sec<42.f)
                                               : economy && (closest>28.f || o.fuel_rate<=10.f);
                    if ((connect || (s.sq_id==raidId && closest>26.f)) && (omask&2u)) {
                        obias[1]=std::clamp(obias[1],3.8f,4.4f);
                        obias[0]=std::min(obias[0],.25f);
                    } else if (vpOwn<2 || alliesCapFuel>=2) {
                        obias[1]=std::min(obias[1],1.6f);
                        obias[0]+=0.3f;
                    } else {
                        obias[1]+=1.f;
                    }
                }
                if (nearE>=0 && nearEd<=(tank ? 39.f : u.is_team_weapon ? 38.f : 33.f) &&
                    (tank || !o.en[nearE].is_veh)) {
                    omask|=1u<<4;
                    if (priority) obias[4]=o.en[nearE].is_veh ? 7.f : 6.f;
                    else if (tank && !o.en[nearE].is_veh && nearEd<34.f) obias[4]+=1.f;
                }
                if (tank && nearE>=0 && nearEd<35.f && dHq>50.f && (enemyAT || s.hp_frac<.8f))
                    omask|=1u<<9;
                if (capper && atRisk && dHq>35.f) {
                    omask|=1u<<10;
                    obias[10]=std::max(obias[10],4.5f);
                }
            }
            else if (priority && (expert || gun || tank || defend || snare)) omask = 1u<<4;
            else if (defend) omask = 1u;
            else if (ost && u.is_team_weapon && vpTot) omask=1u;
            else if (sov && capper && dHq>40.f && (s.models<=2 || s.hp_frac<0.32f) && o.t_sec>420.f) omask=1u<<10;
            else if (tank) omask &= ~((1u<<5)|(1u<<6)|(1u<<7));
            if (canBreakOff || (sov && expert && urgent)) omask |= 1u<<10;
            if (omask == 0) continue;
        }

        Coh2MicroState& mst = g_micStates[s.sq_id];
        GymMicStep micRec{};
        micRec.sq_id = s.sq_id;
        std::memcpy(micRec.x, sx, sizeof(sx));
        std::memcpy(micRec.h_in, mst.h, sizeof(micRec.h_in));
        micRec.dt = dt;
        micRec.t_sec = o.t_sec;
        micRec.ord_mask = omask;
        std::memcpy(micRec.ord_bias, obias, sizeof(obias));
        micRec.reward = 0.0f;

        float sout[MIC_OUT]{};
        coh2_micro_step(&g_model, &mst, sx, dt, sout, nullptr);

        int legalOrds[12];
        float legalLogits[12];
        int nLegal = 0;
        for (int k = 0; k < 12; ++k) {
            if (omask & (1u << k)) {
                legalOrds[nLegal] = k;
                legalLogits[nLegal] = sout[k] + obias[k];
                ++nLegal;
            }
        }
        int ci = SampleSoftmax(legalLogits, nLegal, g_tMic, g_explore, &micRec.logp_ord);
        int ord = (ci >= 0) ? legalOrds[ci] : 0;
        if (g_trace) std::fprintf(g_trace, "D|%d|%d|%.3f|%.3f|%.3f|%.3f|%.3f|%.3f\n", s.sq_id, ord, sout[0], sout[1], sout[2], obias[0], obias[1], obias[2]);
        micRec.chosen_ord = ord;
        const int microIndex = static_cast<int>(g_micSteps.size());
        g_micSteps.push_back(micRec);
        Observer::Micro(micRec);
        if (ord > 3 && !(ost && u.is_team_weapon && ord==4)) {
            g_captureOrders.erase(s.sq_id);
            g_lastTargetPt.erase(s.sq_id);
        }
        g_lastOrd[s.sq_id] = ord;

        // Dispatch Micro order to SCAR!
        if (ord <= 3) {
            // Point selection using PT_SCORER with target-commitment hysteresis (eliminates VP oscillation!)
            GymPtStep ptRec{};
            std::memcpy(ptRec.sq_h, mst.h, sizeof(ptRec.sq_h));
            ptRec.t_sec = o.t_sec;
            ptRec.reward = 0.0f;
            int candPts[GYM_MAX_PT_CANDS];
            float ptLogits[GYM_MAX_PT_CANDS];
            int nPt = 0;
            const int prevPt = s.target_pt;
            const auto homePoint = HomePoint(o,home,u,axUx,axUz);
            const int realPts = static_cast<int>(o.pts.size());
            const bool offerHome = ord==0 && (defend || (sov && home.alert && u.role==ROLE_HMG));
            for (int pi = offerHome ? -1 : 0; pi < realPts && nPt < GYM_MAX_PT_CANDS; ++pi) {
                const bool base = pi<0;
                const auto& pt = base ? homePoint : o.pts[pi];
                if (defend && !base && (home.alert || (ost && anchor))) continue;
                if (!base && pt.owner == 0 && !((sov || ost) && ord == 0 && pt.kind == 3)) continue;
                const bool localSector=ost && ord==0 && !base && capper && pt.kind!=3 && o.t_sec>115.f &&
                    (!takeFlags || economy) && Dist2D(s.x,s.z,pt.x,pt.z)<88.f;
                if (ord == 0 && pt.kind != 3 && !base && !localSector) continue;
                if (ord >= 1 && pt.kind == 3) continue;
                if (ost && ((ord==1 && pt.kind==2) || (ord==2 && pt.kind!=2) || (ord==3 && pt.owner!=1))) continue;
                float d = Dist2D(s.x, s.z, pt.x, pt.z);
                float sc = -d * 0.015f + ((pt.owner == 1) ? 0.9f : 0.0f);
                if (pi == prevPt) sc += 1.55f;
                int alliesOn = 0, lineOn = 0, supportOn = 0;
                for (size_t k = 0; k < o.own.size(); ++k) {
                    const auto& ally = o.own[k];
                    if (base || k == si || ally.target_pt != pi || ((sov || expert) && (ally.retreating || ally.busy_build))) continue;
                    ++alliesOn;
                    if (ally.uidx >= 0 && ally.uidx < COH2_NUM_UNITS) {
                        const auto& other = COH2_UNITS[fac][ally.uidx];
                        if (other.cap_rate > 0.01f && !other.is_vehicle && !other.is_team_weapon) ++lineOn;
                        else ++supportOn;
                    }
                }
                if (!sov && !ost) sc -= 1.5f * static_cast<float>(alliesOn);
                float dHi = Dist2D(o.own_hq_x, o.own_hq_z, pt.x, pt.z);
                if (base) {
                    sc = (anchor ? 6.0f : (home.hit ? 3.5f : 0.35f)) - 0.008f*d;
                } else if ((sov || ost) && ord == 0) {
                    int threats = 0;
                    for (const auto& e : o.en)
                        if (Dist2D(e.x,e.z,pt.x,pt.z) < 32.f) ++threats;
                    // Preserve a pair of reachable VPs. A support squad is
                    // complementary to a capper, never a substitute for it.
                    sc = -0.018f*d - 0.007f*dHi + (pi == prevPt ? 0.55f : 0.f);
                    if (pt.owner == 0) sc += threats ? 2.6f : (vpOwn >= 2 ? 0.35f : -1.15f);
                    else sc += (pt.owner == 1 ? 0.65f : 0.4f) + (vpOwn < 2 ? 0.65f : 0.f);
                    if (capper) {
                        sc -= (lineOn ? 2.35f + 1.25f*(lineOn-1) : 0.f);
                        if (!lineOn && supportOn) sc += 0.65f;
                        if (lineOn && threats) sc += 0.8f;
                        // Avoid sending a lone capper into an occupied VP when a
                        // different one is open. Keep the bias local to visible foes.
                        if (o.t_sec>510.f && !supportOn && pt.owner!=0)
                            sc -= std::min(2.4f,0.85f*threats);
                        // Once armor arrives, don't stack healthy cappers on the
                        // one VP we already own while the other two drain tickets.
                        if (g_mtDone && vpOwn<2) {
                            if (pt.owner==0 && (lineOn || !threats)) sc-=2.3f;
                            if (pt.owner!=0 && !lineOn) sc+=0.9f;
                            if (pt.owner!=0 && dHi<0.55f*axLen) sc+=0.7f;
                        }
                    } else {
                        sc += (lineOn ? 2.4f : -0.8f) + (threats ? 1.15f : 0.f);
                        sc -= 1.1f*supportOn;
                        if (g_mtDone && vpOwn<2 && pt.owner!=0 && lineOn && !supportOn) sc+=1.5f;
                    }
                    if (ost && o.t_sec>165.f) {
                        // Support the nearer pair while healthy cappers look for unguarded flags.
                        int nearer=0;
                        for (const auto& q:o.pts) if (q.kind==3 &&
                            Dist2D(q.x,q.z,o.own_hq_x,o.own_hq_z)+4.f<dHi) ++nearer;
                        if (nearer>=2 && !capper) sc -= 2.8f;
                        if (capper && pt.owner==0 && !threats) sc-=5.f;
                        if (!capper && pt.owner!=0 && lineOn) sc+=1.f;
                        if (pt.owner==0 && threats) sc+=1.2f;
                        if (!capper) {
                            // Cover the central approach. Avoid a chase out to a flank
                            // while a crew is already deployed at the central flag.
                            float mid=Dist2D(pt.x,pt.z,(o.own_hq_x+o.opp_hq_x)*.5f,(o.own_hq_z+o.opp_hq_z)*.5f);
                            if (mid<axLen*.16f && !tank) sc+=5.5f;
                            if (tank && threats) sc+=3.5f;
                            if (pi==prevPt && s.setup) sc+=2.5f;
                        }
                        if (vpOwn<2 && capper && pt.owner==0) sc-=1.f;
                        if (capper && pt.owner!=0 && !lineOn && !threats) sc+=5.5f;
                        if (takeFlags && pt.owner!=0) {
                            // A second healthy squad can join the first against
                            // opposition. Prefer a reachable, supported pair.
                            if (capper && lineOn==1 && (supportOn || threats) && nearer<2) sc+=2.7f;
                            if (capper && !lineOn && supportOn && d<95.f) sc+=1.7f;
                            if (capper && !lineOn && nearer>=2 && threats && !supportOn) sc-=2.f;
                            if (tank && lineOn && !supportOn) sc+=2.3f;
                        }
                        if (pi==prevPt) sc+=0.55f;
                        if (capper && !lineOn && pt.owner!=0) sc+=1.4f;
                        if (!capper && threats && lineOn) sc+=1.f;
                        // Keep the nearer pair in reach. A squad already on a
                        // held point can screen it while another advances.
                        if (o.t_sec>=375.f && pt.kind==3 && capper) {
                            if (nearer>=2 && pt.owner!=0) sc-=vpOwn>=2 ? 5.f : 2.75f;
                            if (pt.owner==0 && !lineOn && nearer<2 && d<41.f && !threats)
                                sc+=vpOwn>=2 ? 11.f : 4.f;
                            if (pt.owner!=0 && nearer<2 && lineOn==1 && !threats) sc+=4.f;
                            if (d>145.f && nearer>=2) sc-=2.f;
                        }
                    }
                } else if (sov || ost) sc -= 2.f * lineOn;
                if (ord == 1 || ord == 2) {
                    // Extend from home through nearby sectors. Jumping straight
                    // to a remote fuel point can leave it cut off indefinitely.
                    sc -= d * 0.012f;
                    sc -= dHi * (lowIncome ? 0.020f : 0.006f);
                    if (pt.owner == 1 && lowIncome) sc -= 1.0f;
                    if (ord == 1) sc += (pi == tgtFuel) ? 1.45f : (pt.kind == 1 ? 0.8f : 0.0f);
                    if ((sov && economy) || ost || (expert && s.uidx==0)) {
                        if (pt.kind == 2) sc -= 1.35f;
                        if (ost && dHi<axLen*0.42f && pt.kind==0) sc+=2.25f;
                        if (ost && dHi>axLen*0.63f) sc-=3.f;
                        if (pt.kind == 1 && tOwn >= 2) sc += 1.65f;
                        if (pt.kind == 0 && pt.owner == 1 && dHi < axLen*0.4f) sc += 1.75f;
                        if (restoreFuel) {
                            // A point's supply bit alone does not describe its neighbors.
                            if (pt.kind==0 && dHi<0.36f*axLen && o.fuel_rate<=10.f) sc+=1.35f;
                            if (pt.kind==1 && !fOwn && dHi<0.60f*axLen && o.fuel_rate>=10.f) sc+=1.15f;
                            for (const auto& e:o.en)
                                if (Dist2D(e.x,e.z,pt.x,pt.z)<30.f) sc-=1.8f;
                        }
                    }
                    if (ord == 2 && pt.kind == 2) sc += 0.45f;
                } else if (ord == 3 && pt.owner == 1) sc += 1.7f;

                const bool recoverIncome = (ost && economy) || (expert && sov && s.uidx==0 && o.fuel_rate<20.f);
                if (recoverIncome && ord>0 && o.t_sec>=200.f) {
                    sc=-.026f*d-.017f*dHi+(pi==prevPt ? 1.25f : 0.f)-3.5f*lineOn;
                    if (pt.kind==0 && dHi<.43f*axLen) sc+=2.8f;
                    if (pt.kind==1 && tOwn>=2 && dHi<.62f*axLen) sc+=3.4f;
                    if (pt.kind==2) sc-=.65f;
                    for (const auto& e:o.en)
                        if (Dist2D(pt.x,pt.z,e.x,e.z)<32.f) sc-=1.5f;
                }
                if (ost && !base) {
                    bool risk=pi<GYM_MAX_PT_CANDS && o.t_sec<g_ost.dangerUntil[pi];
                    if (ord>0) {
                        if (o.t_sec<=165.f && pt.kind==0 && pi<GYM_MAX_PT_CANDS)
                            sc+=g_ost.junction[pi]*.8f;
                        if (o.t_sec>165.f && pi==g_ost.trunk && o.fuel_rate<=10.f) sc+=5.f;
                        if (o.fuel_rate<=13.f && pi<GYM_MAX_PT_CANDS) sc+=g_ost.junction[pi];
                        if (o.t_sec<160.f && lineOn) sc-=7.f;
                        if (cutCnt && o.fuel_rate<13.f) sc+=budget.Reconnect(o,pt);
                        if (o.fuel_rate<13 && pi<GYM_MAX_PT_CANDS && g_ost.cutUntil[pi]>o.t_sec) sc+=4.f;
                        if (pt.kind==0 && dHi<.36f*axLen && o.fuel_rate<=10.f) sc+=2.f;
                        if (pt.kind==1 && tOwn>=2 && dHi<.59f*axLen) sc+=1.75f;
                    }
                    if (capper && risk && !supportOn && !equippedAT) sc-=2.5f;
                    if (localSector) {
                        sc = 2.4f-.058f*d + (pt.kind==1 ? 1.8f : pt.owner==1 ? 0.9f : 0.f)
                            + (o.fuel_rate<14.f ? 1.3f : 0.f) - lineOn*4.f - (risk ? 2.f : 0.f);
                        if (vpOwn<2 && alliesVp<2) sc-=3.f;
                    }
if (ord>0 && s.sq_id==raidId) {
                        const float dOpp=Dist2D(o.opp_hq_x,o.opp_hq_z,pt.x,pt.z);
                        sc=-.021f*d-.036f*dOpp-5.f*lineOn+(pi==prevPt ? 2.f : 0.f);
                        if (pt.owner==1) sc+=2.f;
                        if (pt.kind==1) sc+=2.8f;
                        if (dOpp<.36f*axLen && pt.kind==0 && dOpp>56.f) sc+=4.f;
                        if (pi==g_ost.firstOpp && dOpp>50.f) sc+=7.f;
                        if (risk) sc-=4.f;
                    }
                    if (u.is_team_weapon && pi==prevPt) sc+=3.f;
                    if (ord==0 && capper && pi==budget.flag && budget.keeper==s.sq_id) sc+=12.f;
                }
                float* pf = ptRec.pf[nPt];
                pf[0]  = (pt.kind == 3) ? 1.0f : 0.0f;
                pf[1]  = (pt.kind == 1) ? 1.0f : 0.0f;
                pf[2]  = (pt.kind == 2) ? 1.0f : 0.0f;
                pf[3]  = (pt.owner == 1) ? 1.0f : 0.0f;
                pf[4]  = coh2_clampf(d / 250.0f, 0.0f, 2.0f);
                pf[5]  = coh2_clampf(dHi / 250.0f, 0.0f, 2.0f);
                pf[6]  = coh2_clampf(Dist2D(o.opp_hq_x, o.opp_hq_z, pt.x, pt.z) / 250.0f, 0.0f, 2.0f);
                pf[7]  = pt.in_supply ? 1.0f : 0.0f; // World_IsInSupply for German expert
                pf[8]  = (pi == tgtFuel) ? 1.0f : 0.0f;
                pf[9]  = (pt.owner == 1) ? 0.5f : 0.0f;
                pf[10] = sov ? std::min(1.f, lineOn / 2.f) : 0.0f;
                pf[11] = coh2_clampf(static_cast<float>(alliesOn) / 3.0f, 0.0f, 2.0f);
                pf[12] = coh2_clampf((o.own_vp - o.opp_vp) / 500.0f, -1.0f, 1.0f);
                pf[13] = vpBal;
                pf[14] = (ord == 0) ? 1.0f : ((ord == 1) ? -1.0f : 0.0f);
                pf[15] = base ? -1.f : (ord == 3) ? 1.0f : ((ord == 2) ? 0.5f : 0.0f);
                float res = coh2_point_score_residual(&g_model, mst.h, pf);
                ptRec.base_sc[nPt] = sc;
                ptLogits[nPt] = sc + (sov ? GYM_SOV_PT_SCALE : 1.f)*res;
                candPts[nPt] = pi;
                ++nPt;
            }
            int pci = -1;
            if (nPt > 0) {
                ptRec.n_cands = nPt;
                pci = SampleSoftmax(ptLogits, nPt, g_tPt, g_explore, &ptRec.logp_pt);
                ptRec.chosen_ci = pci;
                g_ptSteps.push_back(ptRec);
                Observer::Point(ptRec);
            }
            if (pci >= 0) {
                int pi = candPts[pci];
                if (pi<0) {
                    g_captureOrders.erase(s.sq_id);
                    g_lastTargetPt.erase(s.sq_id);
                    o.own[si].target_pt = -1;
                    float d = Dist2D(s.x,s.z,homePoint.x,homePoint.z);
                    if (g_trace) std::fprintf(g_trace,"G|%d|%d|%.1f|%.1f|%.1f|%d\n",
                        s.sq_id,nPt,homePoint.x,homePoint.z,d,g_home.focus);
                    if (ost && gun) {
                        if (g_lastIssuedOp[s.sq_id]==7 && elapsed<5.f && g_lastIssuedArg[s.sq_id]==g_home.focus) continue;
                        const auto* contact=home.vehicle>=0 ? &o.en[home.vehicle] : nullptr;
                        float fx=contact ? contact->x : o.opp_hq_x;
                        float fz=contact ? contact->z : o.opp_hq_z;
                        std::snprintf(tmp,sizeof(tmp),"FACE|%d|%.1f|%.1f|%.1f|%.1f;",s.sq_id,homePoint.x,homePoint.z,fx,fz);
                    } else {
                        if (g_lastIssuedOp[s.sq_id]==7 && (d<10.f || (elapsed<10.f && s.moving) || elapsed<3.f)) continue;
                        std::snprintf(tmp,sizeof(tmp),"%s|%d|%.1f|%.1f;",(gun || (home.alert && d>55.f)) ?
                        "MOVE" : "AMOVE",s.sq_id,homePoint.x,homePoint.z);
                    }
                    g_cmdBuf+=tmp;
                    g_lastIssuedOp[s.sq_id]=7;
                    g_lastIssuedArg[s.sq_id]=(ost && gun) ? g_home.focus : -1;
                    g_lastIssuedSec[s.sq_id]=o.t_sec;
                    continue;
                }
                if (g_trace) std::fprintf(g_trace, "T|%d|%d|%d|%.3f|%.3f|%.3f\n", s.sq_id, o.pts[pi].eid, nPt, ptRec.pf[pci][11], ptRec.base_sc[pci], ptLogits[pci]);
                g_lastTargetPt[s.sq_id] = pi;
                o.own[si].target_pt = pi;
                const auto& pt = o.pts[pi];
                // Direct CAP for cappers when uncontested (any distance!) so CoH2 runs straight into the cap circle!
                bool doCap = capper && pt.eid > 0 && pt.owner != 0 &&
                    (nearE < 0 || nearEd > 36.0f || ((sov || ost) && pt.kind == 3 && !atRisk) ||
                     (ost && economy && !atRisk && o.fuel_rate<=10.f && nearVehD>30.f));
                int opCode = doCap ? 1 : 2;
                int argKey = pt.eid;
                bool dup = (s.moving || s.capturing)
                        && g_lastIssuedOp[s.sq_id] == opCode
                        && g_lastIssuedArg[s.sq_id] == argKey
                        && (o.t_sec - g_lastIssuedSec[s.sq_id]) < 9.0f;
                if ((sov || ost) && pt.kind == 3) {
                    // A handover or decap changes opCode and must be actionable immediately.
                    dup = g_lastIssuedOp[s.sq_id] == opCode && g_lastIssuedArg[s.sq_id] == argKey &&
                          elapsed < (doCap ? 6.f : 12.f) && (s.moving || elapsed < 4.f ||
                          (!doCap && Dist2D(s.x,s.z,pt.x,pt.z) < (capper ? 10.f : u.is_team_weapon ? 58.f : 40.f)));
                }
                if (!dup) {
                    if (doCap) {
                        if (expert && sov && s.uidx==1 && pt.kind==3 && s.models>=4 && !s.in_combat &&
                            ammo>=95 && Dist2D(s.x,s.z,pt.x,pt.z)>70.f && g_expert.cast[s.sq_id]<=o.t_sec) {
                            std::snprintf(tmp,sizeof(tmp),"SPRINT|%d;",s.sq_id);
                            g_cmdBuf+=tmp;
                            ammo-=15;
                            g_expert.cast[s.sq_id]=o.t_sec+45.f;
                        }
                        g_captureOrders[s.sq_id] = {pi,microIndex,static_cast<int>(g_ptSteps.size())-1,o.t_sec};
                        std::snprintf(tmp, sizeof(tmp), "CAP|%d|%d;", s.sq_id, pt.eid);
                    } else {
                        g_captureOrders.erase(s.sq_id);
                        // Non-capturing support follows the chosen objective,
                        // without being sent into the capture circle itself.
                        float dHome = std::max(1.0f, Dist2D(pt.x,pt.z,o.own_hq_x,o.own_hq_z));
                        float offset = u.is_team_weapon ? std::min(0.4f, 22.0f/dHome) : 0.0f;
                        if (sov || gun || tank || expert) {
                            float stand = u.role == ROLE_MORTAR ? 48.f : (u.role == ROLE_AT_GUN || u.role == ROLE_TD ? (ost ? 42.f : 44.f) :
                                         (u.is_team_weapon ? (sov ? 23.f : ost ? 25.f : 13.f) : (u.is_vehicle ? (ost ? 8.f : screened ? 20.f : 30.f) : 0.f)));
                            if (ost && tank && u.role!=ROLE_TD) stand=lineNear ? 8.f : 15.f;
                            if (ost && u.is_team_weapon) {
                                bool screen=false;
                                for (const auto& q:o.own)
                                    if ((q.uidx==0 || q.uidx==1 || q.uidx==5) && !q.retreating &&
                                        Dist2D(q.x,q.z,pt.x,pt.z)<45.f) screen=true;
                                stand=gun ? (screen ? 44.f : 53.f) : (screen ? 24.f : 33.f);
                            }
                            offset = std::min(0.45f, stand/dHome);
                        }
                        float tx = pt.x + (o.own_hq_x - pt.x)*offset;
                        float tz = pt.z + (o.own_hq_z - pt.z)*offset;
                        if (expert && (gun || u.role==ROLE_HMG) && s.setup && Dist2D(s.x,s.z,tx,tz)<12.f) continue;
                        if (expert && (gun || u.role==ROLE_HMG) && closest>38.f &&
                            (!sov || Dist2D(s.x,s.z,tx,tz)<36.f)) {
                            std::snprintf(tmp,sizeof(tmp),"FACE|%d|%.1f|%.1f|%.1f|%.1f;",s.sq_id,tx,tz,pt.x,pt.z);
                        } else std::snprintf(tmp, sizeof(tmp), "AMOVE|%d|%.1f|%.1f;", s.sq_id, tx, tz);
                    }
                    g_cmdBuf += tmp;
                    g_lastIssuedOp[s.sq_id] = opCode;
                    g_lastIssuedArg[s.sq_id] = argKey;
                    g_lastIssuedSec[s.sq_id] = o.t_sec;
                }
            }
        } else if (ord == 4 && nearE >= 0) {
            if ((sov || priority) && !snare && area<0 && g_lastIssuedOp[s.sq_id] == 3 && g_lastIssuedArg[s.sq_id] == o.en[nearE].sq_id &&
                elapsed < (gun ? 9.f : 5.f)) continue;
            g_lastIssuedOp[s.sq_id] = 3;
            g_lastIssuedArg[s.sq_id] = o.en[nearE].sq_id;
            g_lastIssuedSec[s.sq_id] = o.t_sec;
            const auto& e = o.en[nearE];
            // Trigger offensive ability if gate > 0.35 and in range
            if (snare) {
                std::snprintf(tmp,sizeof(tmp),"SNARE|%d|%d;",s.sq_id,e.sq_id);
                g_home.snareUntil[s.sq_id]=o.t_sec+(sov ? 31.f : 21.f);
                ammo-=25;
                g_lastIssuedOp[s.sq_id]=8;
            } else if (area>=0) {
                std::snprintf(tmp,sizeof(tmp),"ABIL|%d|%d|%.1f|%.1f;",s.sq_id,e.sq_id,e.x,e.z);
                ammo-=sov ? 20 : s.uidx==1 ? 30 : 35;
                g_expert.grenade[s.sq_id]=o.t_sec+32.f;
                g_lastIssuedOp[s.sq_id]=8;
            } else if (!expert && !sov && !priority && (s.uidx==1 || s.uidx==5) && sout[12] > 0.35f && u.abil != 0 && o.muni >= 30.0f && nearEd < 32.0f) {
                std::snprintf(tmp, sizeof(tmp), "ABIL|%d|%d|%.1f|%.1f;", s.sq_id, e.sq_id, e.x, e.z);
            } else {
                std::snprintf(tmp, sizeof(tmp), "ATK|%d|%d|%.1f|%.1f;", s.sq_id, e.sq_id, e.x, e.z);
            }
            g_cmdBuf += tmp;
        } else if ((ord == 5 || ord == 6) && nearE >= 0) {
            g_lastIssuedOp[s.sq_id] = 2;
            g_lastIssuedArg[s.sq_id] = -1;
            g_lastIssuedSec[s.sq_id] = o.t_sec;
            const auto& e = o.en[nearE];
            float dx = e.x - s.x, dz = e.z - s.z;
            float inv = 1.0f / std::max(1.0f, std::sqrt(dx * dx + dz * dz));
            float px = (ord == 5) ? -dz * inv : dz * inv;
            float pz = (ord == 5) ? dx * inv : -dx * inv;
            float fx = e.x + px * 18.0f, fz = e.z + pz * 18.0f;
            std::snprintf(tmp, sizeof(tmp), "AMOVE|%d|%.1f|%.1f;", s.sq_id, fx, fz);
            g_cmdBuf += tmp;
        } else if (ord == 7 && nearE >= 0) {
            g_lastIssuedOp[s.sq_id] = 3;
            g_lastIssuedArg[s.sq_id] = o.en[nearE].sq_id;
            g_lastIssuedSec[s.sq_id] = o.t_sec;
            // Hold / Engage nearest enemy in place
            const auto& e = o.en[nearE];
            std::snprintf(tmp, sizeof(tmp), "ATK|%d|%d|%.1f|%.1f;", s.sq_id, e.sq_id, e.x, e.z);
            g_cmdBuf += tmp;
        } else if (ord == 9 && nearE >= 0) {
            g_lastIssuedOp[s.sq_id] = 4;
            g_lastIssuedArg[s.sq_id] = -1;
            g_lastIssuedSec[s.sq_id] = o.t_sec;
            // Kite / Reverse away from nearest enemy toward HQ
            const auto& e = o.en[nearE];
            float dx = s.x - e.x, dz = s.z - e.z;
            float inv = 1.0f / std::max(1.0f, std::sqrt(dx * dx + dz * dz));
            float rx0 = s.x + dx * inv * 20.0f, rz0 = s.z + dz * inv * 20.0f;
            std::snprintf(tmp, sizeof(tmp), "MOVE|%d|%.1f|%.1f;", s.sq_id, rx0, rz0);
            g_cmdBuf += tmp;
        } else if (ord == 10) {
            g_lastIssuedOp[s.sq_id] = 5;
            g_lastIssuedArg[s.sq_id] = 0;
            g_lastIssuedSec[s.sq_id] = o.t_sec;
            if (u.is_vehicle || gun) {
                if (tank) g_recover[s.sq_id] = {o.t_sec,s.hp_frac,o.t_sec};
                std::snprintf(tmp, sizeof(tmp), "MOVE|%d|%.1f|%.1f;", s.sq_id, o.own_hq_x, o.own_hq_z);
            } else {
                std::snprintf(tmp, sizeof(tmp), "RET|%d;", s.sq_id);
            }
            g_cmdBuf += tmp;
        } else if (ord == 11 && nearDmgVehId > 0) {
            g_lastIssuedOp[s.sq_id] = 6;
            g_lastIssuedArg[s.sq_id] = nearDmgVehId;
            g_lastIssuedSec[s.sq_id] = o.t_sec;
            std::snprintf(tmp, sizeof(tmp), "%s|%d|%d;", repairBuilding ? "BREP" : "REP", s.sq_id, nearDmgVehId);
            g_cmdBuf += tmp;
        }
    }

    if (g_macSteps.size() < 4 || (g_macSteps.size() % 100) == 0) {
        if (g_log) {
            g_log("GYM_STEP #%zu t=%.1f mp=%.0f fu=%.0f fr=%.1f pop=%.0f/%.0f pts=%zu(own=%d vp=%d/%d) own=%zu en=%zu bDone=0x%x bldr=%d K/L=%d/%d ok/fl=%d/%d cmds=%.110s",
                  g_macSteps.size(), o.t_sec, o.mp, o.fuel, o.fuel_rate, o.pop, o.pop_cap, o.pts.size(), tOwn + vpOwn, vpOwn, vpTot,
                  o.own.size(), o.en.size(), o.bldg_done_mask, builderSqId, o.k_sq, o.l_sq,
                  o.cmds_ok, o.cmds_fail, g_cmdBuf.c_str());
        }
    }
    if (g_trace) std::fprintf(g_trace, "C|%d|%s\n", g_plan, g_cmdBuf.c_str());
    Observer::Flush();
    return g_cmdBuf;
}

inline bool FinishEpisode(int winnerTeam, int ownTeam, float ownVp, float oppVp, float gameSec,
                          int bldgDone, int unitsDone, int cmdsOk, int cmdsFail, bool pair=false) {
    if (!g_epActive) return false;
    g_epActive = false;
    if (g_trace) { std::fclose(g_trace); g_trace = nullptr; }

    int winSign = 0;
    if (winnerTeam >= 0 && ownTeam >= 0) {
        winSign = (winnerTeam == ownTeam) ? 1 : -1;
    } else if (ownVp != oppVp) {
        winSign = (ownVp > oppVp) ? 1 : -1;
    }
    // At 500 tickets even a defeat with +500 margin is <= -2.5 + 1.4 + .45 + .107.
    const float termReward = 2.5f * winSign + 1.4f * ((ownVp - oppVp) - (g_prevOwnVp - g_prevOppVp)) / 500.0f;
    if (g_log && !pair) g_log("GYM_RETURN win=%.4f tickets=%.4f hold=%.4f other=%.4f base=%.4f",
            2.5f*winSign, 1.4f*(ownVp-oppVp)/500.0f, g_holdReturn,
            g_epRewardSum - g_holdReturn - 1.4f*(g_prevOwnVp-g_prevOppVp)/500.0f
              + g_home.damageCost + g_home.pressure, -g_home.damageCost-g_home.pressure);
    if (!g_macSteps.empty()) g_macSteps.back().reward += termReward;
    g_epRewardSum += termReward;

    if (g_log) {
        if (g_faction==COH2_FAC_GERMAN && g_diff==3) {
            int choices=0;
            for (const auto& s:g_micSteps) choices+=(s.ord_mask & (s.ord_mask-1u))!=0;
            g_log("GYM_OST_END lastHP=%d mask=%x L=%d within60=%d veh60=%d noGuard=%d choices=%d/%zu",
                g_ost.hqHp,g_ost.buildings,g_prevLSq,g_ost.innerFrames,g_ost.armorFrames,g_ost.unguarded,choices,g_micSteps.size());
        }
        g_log("GYM_FIRST_MT frames=%d producer=%d peakFuel=%d fuelReady=%d peakMpWithFuel=%d ready=%d reserved=%d order=%.1f seen=%.1f",
              g_medium.frames,g_medium.producer,g_medium.peakFuel,g_medium.fuelReady,g_medium.peakMpWithFuel,
              g_medium.affordable,g_medium.reserved,g_medium.firstOrder,g_medium.firstSeen);
        g_log("GYM_EP_END ep=%d fac=%d win=%d (wt=%d ot=%d) vp=%.0f/%.0f sec=%.1f mac=%zu mic=%zu pt=%zu bldg=%d units=%d cmd=%d/%d t3=%.0f t4=%.0f mt=%d rew=%.3f",
              g_episodeCounter, g_faction, winSign, winnerTeam, ownTeam, ownVp, oppVp, gameSec,
              g_macSteps.size(), g_micSteps.size(), g_ptSteps.size(),
              bldgDone, unitsDone, cmdsOk, cmdsFail, g_t3Sec, g_t4Sec, g_mtDone, g_epRewardSum);
    }

    if (g_trajDir[0] == '\0') return false;
    CreateDirectoryA(g_trajDir, nullptr);
#ifdef COH2_GYM_TACTICAL
    if (!tactical.commit(winSign,ownVp,oppVp,gameSec)) {
        if (g_log) g_log("FATAL_TACTICAL_COMMIT");
        return false;
    }
#endif

    GymTrajHeader hdr{};
    hdr.magic      = GYM_TRAJ_MAGIC;
    hdr.faction    = g_faction;
    hdr.diff       = pair ? GYM_SELFPLAY_DIFF : g_diff;
    hdr.winner     = winSign;
    hdr.own_vp     = ownVp;
    hdr.opp_vp     = oppVp;
    hdr.game_sec   = gameSec;
    hdr.n_mac      = static_cast<int32_t>(g_macSteps.size());
    hdr.n_mic      = static_cast<int32_t>(g_micSteps.size());
    hdr.n_pt       = static_cast<int32_t>(g_ptSteps.size());
    hdr.k_sq       = g_prevKSq;
    hdr.l_sq       = g_prevLSq;
    hdr.k_veh      = g_prevKVeh;
    hdr.bldg_done  = bldgDone;
    hdr.units_done = unitsDone;
    hdr.t3_done    = (g_t3Sec > 0.0f) ? 1 : 0;
    hdr.t4_done    = (g_t4Sec > 0.0f) ? 1 : 0;
    hdr.mt_done    = g_mtDone;
    hdr.cmds_ok    = cmdsOk;
    hdr.cmds_fail  = cmdsFail;
    hdr.t3_sec     = g_t3Sec;
    hdr.t4_sec     = g_t4Sec;
    hdr.map_idx    = g_mapIdx;
    hdr.worker_id  = g_workerId;
    hdr.episode_id = g_episodeCounter;
    hdr.model_gen  = g_model.generation;
    hdr.temp_mac   = g_tMac;
    hdr.temp_mic   = g_tMic;
    hdr.temp_pt    = g_tPt;
    hdr.temp_gate  = g_tGate;
    hdr.total_reward = g_epRewardSum;

    char tmpPath[4096], finalPath[4096];
    const unsigned long long ts = static_cast<unsigned long long>(GetTickCount64());
    std::snprintf(finalPath, sizeof(finalPath), "%s\\traj_w%02d_p%lu_e%04d_%llu.traj",
                  g_trajDir, g_workerId, GetCurrentProcessId(), g_episodeCounter, ts);
    std::snprintf(tmpPath, sizeof(tmpPath), "%s.tmp", finalPath);

    FILE* f = _fsopen(tmpPath, "wb", _SH_DENYNO);
    if (f) {
        bool ok = std::fwrite(&hdr, sizeof(hdr), 1, f) == 1;
        ok = ok && std::fwrite(g_macSteps.data(), sizeof(GymMacStep), g_macSteps.size(), f) == g_macSteps.size();
        ok = ok && std::fwrite(g_micSteps.data(), sizeof(GymMicStep), g_micSteps.size(), f) == g_micSteps.size();
        ok = ok && std::fwrite(g_ptSteps.data(), sizeof(GymPtStep), g_ptSteps.size(), f) == g_ptSteps.size();
        if (std::fclose(f) != 0) ok = false;
        if (ok && MoveFileExA(tmpPath, finalPath, MOVEFILE_REPLACE_EXISTING)) {
            if (g_log) g_log("GYM_TRAJ_COMMIT ep=%d gen=%d", g_episodeCounter, g_model.generation);
            return true;
        }
        DeleteFileA(tmpPath);
    }
    if (g_log) g_log("GYM_TRAJ_ERROR ep=%d", g_episodeCounter);
    return false;
}

// Lua 5.1 C-function: local cmds = Gym_Step(obs_str)
template<class Observer = gym_engine::NoShadow>
inline int Lua_GymStep(void* L) {
    auto toLStr = reinterpret_cast<LuaToLStringFn>(g_base + kLuaToLStringRva);
    auto pushLStr = reinterpret_cast<LuaPushLStringFn>(g_base + kLuaPushLStringRva);
    uint32_t len = 0;
    const char* obs = toLStr(L, 1, &len);
    std::string cmds = RunGymStep<false,Observer>(obs);
    pushLStr(L, cmds.c_str(), cmds.size());
    return 1;
}

// Lua 5.1 C-function: Gym_End("winnerTeam|ownTeam|ownVp|oppVp|gameSec|bldgDone|unitsDone|cmdsOk|cmdsFail")
inline int Lua_GymEnd(void* L) {
    auto toLStr = reinterpret_cast<LuaToLStringFn>(g_base + kLuaToLStringRva);
    auto pushLStr = reinterpret_cast<LuaPushLStringFn>(g_base + kLuaPushLStringRva);
    uint32_t len = 0;
    const char* s = toLStr(L, 1, &len);
    int wt = 0, ot = 0, bd = 0, ud = 0, cok = 0, cfl = 0;
    float ovp = 0.0f, evp = 0.0f, gsec = 0.0f;
    if (s) {
        std::sscanf(s, "%d|%d|%f|%f|%f|%d|%d|%d|%d", &wt, &ot, &ovp, &evp, &gsec, &bd, &ud, &cok, &cfl);
    }
    FinishEpisode(wt, ot, ovp, evp, gsec, bd, ud, cok, cfl);
    pushLStr(L, "OK", 2);
    return 1;
}

// Lua 5.1 C-function: Gym_Log("msg")
inline int Lua_GymLog(void* L) {
    auto toLStr = reinterpret_cast<LuaToLStringFn>(g_base + kLuaToLStringRva);
    uint32_t len = 0;
    const char* s = toLStr(L, 1, &len);
    if (g_log && s) g_log("GYM_LUA: %s", s);
    return 0;
}

inline bool RegisterLuaFunctions(uintptr_t base, uintptr_t luaState, LogFn logger, bool shadow=false) {
    g_base = base;
    g_log = logger;
    if (!base || !luaState) return false;
    LoadConfigFromEnv();
    auto pushC = reinterpret_cast<LuaPushCClosureFn>(base + kLuaPushCClosureRva);
    auto setField = reinterpret_cast<LuaSetFieldFn>(base + kLuaSetFieldRva);
    void* L = reinterpret_cast<void*>(luaState);
    pushC(L, shadow ? &Lua_GymStep<gym_engine::Shadow> : &Lua_GymStep<>, 0);
    setField(L, kLuaGlobalsIndex, "Gym_Step");
    pushC(L, &Lua_GymEnd, 0);
    setField(L, kLuaGlobalsIndex, "Gym_End");
    pushC(L, &Lua_GymLog, 0);
    setField(L, kLuaGlobalsIndex, "Gym_Log");
    if (g_log) g_log("gym_engine: registered Gym_Step & Gym_End & Gym_Log in scarLua=%p fac=%d diff=%d", L, g_faction, g_diff);
    return true;
}

}  // namespace gym_engine
