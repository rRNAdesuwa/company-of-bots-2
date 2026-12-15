/*
   CoH2 Multi-Core Online Headless LNN-MoE Trainer & Self-Play Arms Race Engine
   ----------------------------------------------------------------------------
   Pure C11 + Win32 Thread Pool. Zero raw match logs on disk ("边打边训练，用过的数据直接清理").
   - Loads real extracted CoH2 maps (.coh2map) & unpacked AttribArchive stats (coh2_unit_table.h)
   - Stage 1: Independently trains Soviet LNN-MoE (vs Ostheer Easy->Std->Hard->Expert AI)
              and Ostheer LNN-MoE (vs Soviet Easy->Std->Hard->Expert AI).
   - Stage 2: Only after BOTH factions defeat the opposing faction's Expert AI 1v1,
              enters alternating Soviet vs Ostheer Self-Play + Hall-of-Fame + Expert Anchor.
   - Compact atomic checkpoints (~234 KB/faction) + 1-line CSV metrics ledger.
*/
#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "coh2_sim_core.h"
#include "coh2_ppo.h"

#define MAX_MAPS        8
#define MAX_THREADS     32
#define MAX_POP         256
#define HOF_CAP         6

static Coh2Map g_maps[MAX_MAPS];
static int g_num_maps = 0;

/* Fast deterministic Gaussian noise from (seed, param_index) — zero noise-matrix RAM! */
static inline float noise_at(uint64_t seed, int idx) {
  uint64_t x = seed ^ ((uint64_t)(idx + 1) * 0x9e3779b97f4a7c15ULL);
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  float u1 = (float)((x & 0xFFFFFFu) + 1u) / 16777217.0f;
  float u2 = (float)(((x >> 24) & 0xFFFFFFu) + 1u) / 16777217.0f;
  float u3 = (float)(((x >> 48) & 0xFFFFu) + 1u) / 65537.0f;
  /* Centered Irwin-Hall-like approx to N(0, 1), fast & branchless */
  return (u1 + u2 + u3 - 1.5f) * 2.0f;
}

static double wall_sec(void) {
  static LARGE_INTEGER freq = {0};
  if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
  LARGE_INTEGER now;
  QueryPerformanceCounter(&now);
  return (double)now.QuadPart / (double)freq.QuadPart;
}

static int load_maps_from_dir(const char *dir_path) {
  static const char *names[] = {
    "across_the_rhine_2v2.coh2map",
    "arnhem_checkpoint.coh2map",
    "crossing_in_the_woods.coh2map",
    "crossroads.coh2map",
    "angoville.coh2map"
  };
  g_num_maps = 0;
  for (int i = 0; i < 5 && g_num_maps < MAX_MAPS; ++i) {
    char p[512];
    snprintf(p, sizeof(p), "%s\\%s", dir_path, names[i]);
    if (coh2_map_load(p, &g_maps[g_num_maps])) {
      printf("[map] Loaded %-24s (%dx%d, %d pts, %d edges, %d gars)\n",
             g_maps[g_num_maps].map_id, g_maps[g_num_maps].gw, g_maps[g_num_maps].gh,
             g_maps[g_num_maps].n_pts, g_maps[g_num_maps].n_edges, g_maps[g_num_maps].n_gars);
      g_num_maps++;
    }
  }
  return g_num_maps;
}

/* Checked Win32 thread launcher (Astra E10): abort loudly on any thread/wait/worker failure
   so parallel evaluation or ES can NEVER average zero-initialized structs! */
static void run_win32_threads_checked(int nt, LPTHREAD_START_ROUTINE fn, void *arg, const char *ctx) {
  if (nt < 1 || nt > MAX_THREADS) {
    fprintf(stderr, "[FATAL] Invalid thread count %d in %s\n", nt, ctx);
    exit(2);
  }
  HANDLE th[MAX_THREADS];
  for (int i = 0; i < nt; ++i) {
    th[i] = CreateThread(NULL, 0, fn, arg, 0, NULL);
    if (!th[i]) {
      fprintf(stderr, "[FATAL] CreateThread failed (%d/%d) in %s (err=%lu)\n", i, nt, ctx, (unsigned long)GetLastError());
      exit(2);
    }
  }
  DWORD wr = WaitForMultipleObjects((DWORD)nt, th, TRUE, INFINITE);
  if (wr == WAIT_FAILED) {
    fprintf(stderr, "[FATAL] WaitForMultipleObjects failed in %s (err=%lu)\n", ctx, (unsigned long)GetLastError());
    exit(2);
  }
  for (int i = 0; i < nt; ++i) {
    DWORD ec = 0;
    if (!GetExitCodeThread(th[i], &ec) || ec != 0) {
      fprintf(stderr, "[FATAL] Worker thread %d failed in %s (exit_code=%lu)\n", i, ctx, (unsigned long)ec);
      exit(2);
    }
    CloseHandle(th[i]);
  }
}

/* ============================================================================
   Parallel Match Evaluation Job System (Win32 Threads)
   ============================================================================ */
typedef struct {
  int faction;              /* faction being trained (0=Soviet, 1=Ostheer) */
  int opp_ctrl;             /* CTRL_BUILTIN_AI or CTRL_LNN_MOE */
  int opp_diff;             /* 0..3 when vs AI */
  const Coh2LnnMoeModel *base_model;
  const Coh2LnnMoeModel *opp_model;
  const Coh2LnnMoeModel *hof_pool;
  int hof_count;
  bool use_expert_anchor;   /* 25% of matches vs Expert AI during Self-Play */

  int pop_pairs;            /* number of antithetic pairs (total evals = 2 * pop_pairs) */
  int matches_per_cand;     /* matches averaged per candidate */
  float sigma;
  float expert_ramp;        /* 0..1 ADC ramp for Expert training (1.0f = full 100% Expert AI) */
  int p_start;              /* Coordinate-Block ES start param index (0 or MAC_PARAMS) */
  int p_end;                /* Coordinate-Block ES end param index (MAC_PARAMS or total) */
  uint64_t gen_seed;
  uint64_t pair_seeds[MAX_POP];

  /* Outputs per candidate c in [0 .. 2*pop_pairs - 1] */
  float fit[MAX_POP * 2];
  float fit_anc[MAX_POP * 2]; /* separate anchor-tier fitness (e.g. Expert during Stage 4 ULTRA) for balanced CRN! */
  float wr[MAX_POP * 2];
  float moe_bal[MAX_POP * 2];
  volatile LONG next_cand;
  volatile LONG total_matches;
} EsJob;

static DWORD WINAPI es_worker_proc(LPVOID arg) {
  EsJob *job = (EsJob *)arg;
  Coh2LnnMoeModel *cand = (Coh2LnnMoeModel *)malloc(sizeof(Coh2LnnMoeModel));
  if (!cand) return 1;

  int total_cands = job->pop_pairs * 2;
  for (;;) {
    LONG c = InterlockedIncrement(&job->next_cand) - 1;
    if (c >= total_cands) break;

    int pair = c >> 1;
    float sign = (c & 1) ? -1.0f : 1.0f;
    uint64_t pseed = job->pair_seeds[pair];

    *cand = *job->base_model;
    float sc = sign * job->sigma;
    for (int i = job->p_start; i < job->p_end; ++i) {
      cand->w[i] += sc * noise_at(pseed, i);
    }

    float f_sum = 0.0f, f_anc = 0.0f, w_sum = 0.0f, b_sum = 0.0f;
    int n_main = 0, n_anc = 0;
    int my_fac = job->faction;
    int opp_fac = 1 - my_fac;

    for (int m = 0; m < job->matches_per_cand; ++m) {
      uint64_t mseed = srng_mix64(job->gen_seed ^ srng_mix64((uint64_t)(m + 1)) ^ ((uint64_t)pair * 0xa5a5a5a59e3779b9ULL));
      /* Cover ALL 5 real CoH2 maps and BOTH spawns uniformly (exact 50/50 swap even for odd mpc!) */
      int map_idx = (int)(((uint64_t)pair + (uint64_t)m) % (uint64_t)g_num_maps);
      bool swap = (((pair + m) & 1) != 0);

      int o_ctrl = job->opp_ctrl;
      int o_diff = job->opp_diff;
      const Coh2LnnMoeModel *o_mod = job->opp_model;
      bool is_anc_match = false;
      if (o_ctrl == CTRL_LNN_MOE) {
        if (job->use_expert_anchor && (m % 4 == 3)) {
          o_ctrl = CTRL_BUILTIN_AI;
          o_diff = AI_DIFF_EXPERT;
          o_mod = NULL;
          is_anc_match = true;
        } else if (job->hof_count > 0 && (m % 4 == 2)) {
          int hi = (int)(mseed % (uint64_t)job->hof_count);
          o_mod = &job->hof_pool[hi];
        }
      } else if (job->use_expert_anchor && o_diff > 0 && ((o_diff == AI_DIFF_ULTRA) ? ((m & 1) == 1) : (m % 3 == 2))) {
        /* Anti-forgetting curriculum anchor: 50% Full Expert + 50% ULTRA with SEPARATE unit-variance CRN! */
        o_diff = o_diff - 1;
        is_anc_match = true;
      }

      SimResult r = sim_run_match_ramp(&g_maps[map_idx],
                                       my_fac, CTRL_LNN_MOE, 0, cand,
                                       opp_fac, o_ctrl, o_diff, o_mod,
                                       mseed, swap, 0, job->expert_ramp, SIM_MAX_TICKS);
      if (is_anc_match) { f_anc += r.fitness[0]; n_anc++; }
      else              { f_sum += r.fitness[0]; n_main++; }
      w_sum += (r.winner == 0) ? 1.0f : 0.0f;
      b_sum += r.moe_balance[0];
      InterlockedIncrement(&job->total_matches);
    }
    job->fit[c] = (n_main > 0) ? (f_sum / (float)n_main) : 0.0f;
    job->fit_anc[c] = (n_anc > 0) ? (f_anc / (float)n_anc) : 0.0f;
    job->wr[c] = w_sum / (float)job->matches_per_cand;
    job->moe_bal[c] = b_sum / (float)job->matches_per_cand;
  }

  free(cand);
  return 0;
}

/* Parallel Deterministic Evaluation Suite (across all maps & both spawn sides) */
typedef struct {
  int fac0, ctrl0, diff0;
  const Coh2LnnMoeModel *m0;
  int fac1, ctrl1, diff1;
  const Coh2LnnMoeModel *m1;
  int n_games;
  int fixed_micro_period;
  int fixed_map_idx;        /* -1 = cycle all maps, >=0 = pin to specific map (e.g. 0=across_the_rhine) */
  uint64_t base_seed;
  SimResult results[200];
  volatile LONG next_game;
  volatile LONG completed;
} EvalJob;

static DWORD WINAPI eval_worker_proc(LPVOID arg) {
  EvalJob *ej = (EvalJob *)arg;
  for (;;) {
    LONG g = InterlockedIncrement(&ej->next_game) - 1;
    if (g >= ej->n_games) break;
    int map_idx = (ej->fixed_map_idx >= 0) ? ej->fixed_map_idx : (int)(g % g_num_maps);
    bool swap = (ej->fixed_map_idx >= 0) ? ((g & 1) != 0) : (((g / g_num_maps) & 1) != 0);
    uint64_t seed = srng_mix64(ej->base_seed ^ srng_mix64((uint64_t)(g + 1)));
    ej->results[g] = sim_run_match_ex(&g_maps[map_idx],
                                      ej->fac0, ej->ctrl0, ej->diff0, ej->m0,
                                      ej->fac1, ej->ctrl1, ej->diff1, ej->m1,
                                      seed, swap, ej->fixed_micro_period);
    InterlockedIncrement(&ej->completed);
  }
  return 0;
}

typedef struct {
  float win_rate;  /* natural P0 wins / all attempts, conservative for checkpoint selection */
  int wins, losses, draws, truncated;
  float avg_sec;
  float avg_vp_margin;
  float avg_kills;
  float avg_losses;
  float avg_veh_kills;
  float avg_med_tanks;
  float avg_caps;
  float avg_retreats;
  float avg_reinforces;
  float avg_cmd_callins;
  float avg_recrews;
  float avg_terrain_chg;
  float avg_gars_down;
  float avg_tech;
  float avg_fuel;
  float avg_upg_h;
  float avg_upg_s;
  float avg_moe_bal;
  float avg_fit;
  uint64_t mac_hits[MAC_EXPERTS];
  uint64_t mic_hits[MIC_EXPERTS];
} EvalSummary;

static EvalSummary run_parallel_eval_map(int n_threads, int n_games,
                                         int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                         int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                         uint64_t base_seed, int fixed_micro_period, int fixed_map_idx) {
  if (n_games > 200) n_games = 200;
  EvalJob *ej_ptr = (EvalJob *)calloc(1, sizeof(EvalJob));
  if (!ej_ptr) { fprintf(stderr, "[FATAL] OOM allocating EvalJob\n"); exit(2); }
  EvalJob *ejp = ej_ptr;
  ejp->fac0 = fac0; ejp->ctrl0 = ctrl0; ejp->diff0 = diff0; ejp->m0 = m0;
  ejp->fac1 = fac1; ejp->ctrl1 = ctrl1; ejp->diff1 = diff1; ejp->m1 = m1;
  ejp->n_games = n_games;
  ejp->fixed_micro_period = fixed_micro_period;
  ejp->fixed_map_idx = fixed_map_idx;
  ejp->base_seed = base_seed;

  int nt = n_threads < n_games ? n_threads : n_games;
  if (nt < 1) nt = 1;
  run_win32_threads_checked(nt, eval_worker_proc, ejp, "run_parallel_eval_map");
  if ((int)ejp->completed != n_games) {
    fprintf(stderr, "[FATAL] EvalJob completed=%ld != expected=%d\n", (long)ejp->completed, n_games);
    exit(2);
  }

  EvalSummary es;
  memset(&es, 0, sizeof(es));
  for (int g = 0; g < n_games; ++g) {
    const SimResult *r = &ejp->results[g];
    if (r->end_reason == SIM_END_TRUNCATED) es.truncated++;
    else if (r->winner == 0) es.wins++;
    else if (r->winner == 1) es.losses++;
    else es.draws++;
    es.avg_sec += r->sim_sec;
    es.avg_vp_margin += (r->vp[0] - r->vp[1]);
    es.avg_kills += (float)r->squads_killed[0];
    es.avg_losses += (float)r->squads_lost[0];
    es.avg_veh_kills += (float)r->vehicles_killed[0];
    es.avg_med_tanks += (float)r->med_tanks_built[0];
    es.avg_caps += (float)r->pts_captured[0];
    es.avg_retreats += (float)r->retreats_done[0];
    es.avg_reinforces += (float)r->reinforces_done[0];
    es.avg_cmd_callins += (float)r->cmd_callins_done[0];
    es.avg_recrews += (float)r->recrews_done[0];
    es.avg_terrain_chg += (float)r->terrain_changes;
    es.avg_gars_down += (float)r->gars_destroyed;
    es.avg_tech += r->tech_reached[0];
    es.avg_fuel += r->fuel_earned[0];
    es.avg_upg_h += (float)r->upg_heal[0];
    es.avg_upg_s += (float)r->upg_snare[0];
    es.avg_moe_bal += r->moe_balance[0];
    es.avg_fit += r->fitness[0];
    for (int e = 0; e < MAC_EXPERTS; ++e) es.mac_hits[e] += r->mac_hits[0][e];
    for (int e = 0; e < MIC_EXPERTS; ++e) es.mic_hits[e] += r->mic_hits[0][e];
  }
  float inv = 1.0f / (float)n_games;
  es.win_rate = (float)es.wins * 100.0f * inv;
  es.avg_sec *= inv; es.avg_vp_margin *= inv;
  es.avg_kills *= inv; es.avg_losses *= inv; es.avg_veh_kills *= inv; es.avg_med_tanks *= inv;
  es.avg_caps *= inv; es.avg_retreats *= inv; es.avg_reinforces *= inv;
  es.avg_cmd_callins *= inv; es.avg_recrews *= inv;
  es.avg_terrain_chg *= inv; es.avg_gars_down *= inv;
  es.avg_tech *= inv; es.avg_fuel *= inv; es.avg_upg_h *= inv; es.avg_upg_s *= inv;
  es.avg_moe_bal *= inv; es.avg_fit *= inv;
  free(ej_ptr);
  return es;
}

static EvalSummary run_parallel_eval_ex(int n_threads, int n_games,
                                        int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                        int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                        uint64_t base_seed, int fixed_micro_period) {
  return run_parallel_eval_map(n_threads, n_games, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, base_seed, fixed_micro_period, -1);
}

static EvalSummary run_parallel_eval(int n_threads, int n_games,
                                     int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                     int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                     uint64_t base_seed) {
  return run_parallel_eval_map(n_threads, n_games, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, base_seed, 0, -1);
}

static EvalSummary combine_eval_summaries(const EvalSummary *a, const EvalSummary *b) {
  EvalSummary c;
  memset(&c, 0, sizeof(c));
  c.wins = a->wins + b->wins;
  c.losses = a->losses + b->losses;
  c.draws = a->draws + b->draws;
  c.truncated = a->truncated + b->truncated;
  c.win_rate = 0.5f * (a->win_rate + b->win_rate);
  c.avg_sec = 0.5f * (a->avg_sec + b->avg_sec);
  c.avg_vp_margin = 0.5f * (a->avg_vp_margin + b->avg_vp_margin);
  c.avg_kills = 0.5f * (a->avg_kills + b->avg_kills);
  c.avg_losses = 0.5f * (a->avg_losses + b->avg_losses);
  c.avg_veh_kills = 0.5f * (a->avg_veh_kills + b->avg_veh_kills);
  c.avg_med_tanks = 0.5f * (a->avg_med_tanks + b->avg_med_tanks);
  c.avg_caps = 0.5f * (a->avg_caps + b->avg_caps);
  c.avg_retreats = 0.5f * (a->avg_retreats + b->avg_retreats);
  c.avg_reinforces = 0.5f * (a->avg_reinforces + b->avg_reinforces);
  c.avg_cmd_callins = 0.5f * (a->avg_cmd_callins + b->avg_cmd_callins);
  c.avg_recrews = 0.5f * (a->avg_recrews + b->avg_recrews);
  c.avg_terrain_chg = 0.5f * (a->avg_terrain_chg + b->avg_terrain_chg);
  c.avg_gars_down = 0.5f * (a->avg_gars_down + b->avg_gars_down);
  c.avg_tech = 0.5f * (a->avg_tech + b->avg_tech);
  c.avg_fuel = 0.5f * (a->avg_fuel + b->avg_fuel);
  c.avg_upg_h = 0.5f * (a->avg_upg_h + b->avg_upg_h);
  c.avg_upg_s = 0.5f * (a->avg_upg_s + b->avg_upg_s);
  c.avg_moe_bal = 0.5f * (a->avg_moe_bal + b->avg_moe_bal);
  c.avg_fit = 0.5f * (a->avg_fit + b->avg_fit);
  for (int e = 0; e < MAC_EXPERTS; ++e) c.mac_hits[e] = a->mac_hits[e] + b->mac_hits[e];
  for (int e = 0; e < MIC_EXPERTS; ++e) c.mic_hits[e] = a->mic_hits[e] + b->mic_hits[e];
  return c;
}

static EvalSummary run_dual_seed_eval(int n_threads,
                                      int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                      int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                      int seed_diff, EvalSummary *out_s1, EvalSummary *out_s2) {
  uint64_t sd1 = srng_mix64(0xD1B54A32D192ED03ULL ^ ((uint64_t)(seed_diff + 1) * 0x9E3779B97F4A7C15ULL));
  uint64_t sd2 = srng_mix64(0x94D049BB133111EBULL ^ ((uint64_t)(seed_diff + 1) * 0xBF58476D1CE4E5B9ULL));
  EvalSummary s1 = run_parallel_eval(n_threads, 200, fac0, ctrl0, diff0, m0,
                                     fac1, ctrl1, diff1, m1, sd1);
  EvalSummary s2 = run_parallel_eval(n_threads, 200, fac0, ctrl0, diff0, m0,
                                     fac1, ctrl1, diff1, m1, sd2);
  if (out_s1) *out_s1 = s1;
  if (out_s2) *out_s2 = s2;
  return combine_eval_summaries(&s1, &s2);
}

/* ============================================================================
   Adam State & Rank-Normalized Antithetic OpenAI-ES Step
   ============================================================================ */
typedef struct {
  float m[COH2_LNN_MOE_PARAMS];
  float v[COH2_LNN_MOE_PARAMS];
  int t_blk[24];
} AdamState;

/* Build Active-Expert coordinate-block ES slots (skipping <1.5% inactive experts):
   Slot 0=MacCfC, 1=MacRouter, 2..9=MacE0..7, 10=MicCfC, 11=MicRouter, 12..19=MicE0..7, 20=PT_SCORER(1489); -1=Full Joint */
static int build_active_es_blocks(const EvalSummary *ev, int out_slots[24]) {
  int n = 0;
  uint64_t mac_tot = 0, mic_tot = 0;
  for (int e = 0; e < MAC_EXPERTS; ++e) mac_tot += ev->mac_hits[e];
  for (int e = 0; e < MIC_EXPERTS; ++e) mic_tot += ev->mic_hits[e];
  int mac_act[8], nm = 0, mic_act[8], ni = 0;
  for (int e = 0; e < MAC_EXPERTS; ++e)
    if (mac_tot == 0 || (double)ev->mac_hits[e] >= 0.015 * (double)mac_tot) mac_act[nm++] = 2 + e;
  for (int e = 0; e < MIC_EXPERTS; ++e)
    if (mic_tot == 0 || (double)ev->mic_hits[e] >= 0.015 * (double)mic_tot) mic_act[ni++] = 12 + e;
  /* Interleave Macro, Micro & Per-Point Scorer blocks evenly for balanced map-control + combat co-evolution! */
  out_slots[n++] = 20; /* Per-Point Residual Scorer (1,489 params) */
  out_slots[n++] = 0;  /* Macro CfC */
  out_slots[n++] = 10; /* Micro CfC */
  out_slots[n++] = 1;  /* Macro Router */
  out_slots[n++] = 11; /* Micro Router */
  int max_k = nm > ni ? nm : ni;
  for (int k = 0; k < max_k; ++k) {
    if (k == max_k / 2 && n < 23) out_slots[n++] = 20; /* 2nd PT_SCORER touch per cycle */
    if (k < nm && n < 24) out_slots[n++] = mac_act[k];
    if (k < ni && n < 24) out_slots[n++] = mic_act[k];
  }
  return n;
}

static void es_generation_step(Coh2LnnMoeModel *model, AdamState *adam,
                               int n_threads, int pop_pairs, int matches_per_cand,
                               int opp_ctrl, int opp_diff, const Coh2LnnMoeModel *opp_model,
                               const Coh2LnnMoeModel *hof_pool, int hof_count, bool expert_anchor,
                               float expert_ramp, int block_mode,
                               float sigma, float lr, float weight_decay, uint64_t gen_seed,
                               float *out_mean_wr, float *out_mean_fit, float *out_moe_bal,
                               int *out_matches_run) {
  EsJob *job = (EsJob *)calloc(1, sizeof(EsJob));
  if (!job) { fprintf(stderr, "[FATAL] OOM allocating EsJob\n"); exit(2); }
  job->faction = model->faction;
  job->opp_ctrl = opp_ctrl;
  job->opp_diff = opp_diff;
  job->base_model = model;
  job->opp_model = opp_model;
  job->hof_pool = hof_pool;
  job->hof_count = hof_count;
  job->use_expert_anchor = expert_anchor;
  job->expert_ramp = expert_ramp;
  /* Coordinate-Block ES slots (0..20 or -1=Full Joint) */
  int mac_cfc_end = MAC_WF + MAC_BF + MAC_WG + MAC_BG;
  int mac_ex0 = mac_cfc_end + MAC_RW + MAC_RB;
  int mic_cfc_end = MAC_PARAMS + MIC_WF + MIC_BF + MIC_WG + MIC_BG;
  int mic_ex0 = mic_cfc_end + MIC_RW + MIC_RB;
  if (block_mode == 0)                            { job->p_start = 0;           job->p_end = mac_cfc_end; }
  else if (block_mode == 1)                       { job->p_start = mac_cfc_end; job->p_end = mac_ex0; }
  else if (block_mode >= 2 && block_mode <= 9)    { int e = block_mode - 2;  job->p_start = mac_ex0 + e * MAC_E_STRIDE; job->p_end = job->p_start + MAC_E_STRIDE; }
  else if (block_mode == 10)                      { job->p_start = MAC_PARAMS;  job->p_end = mic_cfc_end; }
  else if (block_mode == 11)                      { job->p_start = mic_cfc_end; job->p_end = mic_ex0; }
  else if (block_mode >= 12 && block_mode <= 19)  { int e = block_mode - 12; job->p_start = mic_ex0 + e * MIC_E_STRIDE; job->p_end = job->p_start + MIC_E_STRIDE; }
  else if (block_mode == 20)                      { job->p_start = COH2_BASE_PARAMS; job->p_end = COH2_LNN_MOE_PARAMS; }
  else                                            { job->p_start = 0;           job->p_end = COH2_LNN_MOE_PARAMS; }
  job->pop_pairs = pop_pairs;
  job->matches_per_cand = matches_per_cand;
  job->sigma = sigma;
  job->gen_seed = gen_seed;

  SimRng r = { gen_seed ^ 0x7777777712345678ULL };
  for (int p = 0; p < pop_pairs; ++p) job->pair_seeds[p] = srng_next(&r);

  int nt = n_threads < (pop_pairs * 2) ? n_threads : (pop_pairs * 2);
  if (nt < 1) nt = 1;
  run_win32_threads_checked(nt, es_worker_proc, job, "es_generation_step");

  /* Exact Within-Tier CRN Pairwise-Difference Standardization (Astra E09):
     Normalize main-tier diffs & anchor-tier diffs SEPARATELY whenever anchor matches exist
     (opp_ctrl == CTRL_LNN_MOE or opp_diff > 0 with use_expert_anchor)! */
  int N = pop_pairs * 2;
  float diff[MAX_POP], diff_a[MAX_POP];
  float w_sum = 0.0f, f_sum = 0.0f, b_sum = 0.0f;
  double d_sq = 0.0, da_sq = 0.0;
  bool split_anc = job->use_expert_anchor && (job->opp_ctrl == CTRL_LNN_MOE || job->opp_diff > 0);
  for (int p = 0; p < pop_pairs; ++p) {
    float dp = job->fit[2 * p] - job->fit[2 * p + 1];
    float da = job->fit_anc[2 * p] - job->fit_anc[2 * p + 1];
    diff[p] = dp;
    diff_a[p] = da;
    d_sq += (double)dp * (double)dp;
    da_sq += (double)da * (double)da;
    w_sum += job->wr[2 * p] + job->wr[2 * p + 1];
    f_sum += job->fit[2 * p] + job->fit[2 * p + 1];
    b_sum += job->moe_bal[2 * p] + job->moe_bal[2 * p + 1];
  }
  float d_rms = sqrtf((float)(d_sq / (double)(pop_pairs > 0 ? pop_pairs : 1)) + 1e-6f);
  float da_rms = sqrtf((float)(da_sq / (double)(pop_pairs > 0 ? pop_pairs : 1)) + 1e-6f);
  float w_anc = (job->opp_ctrl == CTRL_LNN_MOE) ? 0.30f : ((job->opp_diff >= AI_DIFF_ULTRA) ? 0.50f : 0.33f);
  for (int p = 0; p < pop_pairs; ++p) {
    float nm = (d_sq > 1e-12) ? coh2_clampf(diff[p] / d_rms, -2.5f, 2.5f) : 0.0f;
    if (split_anc && da_sq > 1e-5) {
      float na = coh2_clampf(diff_a[p] / da_rms, -2.5f, 2.5f);
      diff[p] = ((1.0f - w_anc) * nm + w_anc * na) * 0.5f;
    } else {
      diff[p] = nm * 0.5f;
    }
  }
  *out_mean_wr = (w_sum / (float)N) * 100.0f;
  *out_mean_fit = f_sum / (float)N;
  *out_moe_bal = b_sum / (float)N;
  *out_matches_run = (int)job->total_matches;

  /* Adam ascent step (maximize shaped fitness; exact per-block bias correction!) */
  int bidx = (block_mode >= 0 && block_mode <= 20) ? block_mode : 21;
  adam->t_blk[bidx]++;
  const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
  float bc1 = 1.0f - powf(b1, (float)adam->t_blk[bidx]);
  float bc2 = 1.0f - powf(b2, (float)adam->t_blk[bidx]);
  float norm = 1.0f / ((float)pop_pairs * sigma);

  for (int i = job->p_start; i < job->p_end; ++i) {
    float g = 0.0f;
    for (int p = 0; p < pop_pairs; ++p) {
      g += diff[p] * noise_at(job->pair_seeds[p], i);
    }
    g = g * norm - weight_decay * model->w[i];
    adam->m[i] = b1 * adam->m[i] + (1.0f - b1) * g;
    adam->v[i] = b2 * adam->v[i] + (1.0f - b2) * g * g;
    float mhat = adam->m[i] / bc1;
    float vhat = adam->v[i] / bc2;
    /* Damped-RMS Adam (v_floor=0.25): suppresses Step-1 ±1.0 sign explosion on noisy zero-gradient coords! */
    model->w[i] = coh2_clampf(model->w[i] + lr * mhat / (sqrtf(vhat + 0.25f) + eps), -4.0f, 4.0f);
  }
  model->generation++;

  /* Ephemeral rollout buffer immediately freed — ZERO disk writes! */
  free(job);
}

static char g_run_id[64] = "run_default";
static uint64_t g_eval_seed_base = 0;
static float g_log_lr = 0.0f;
static float g_log_kl = -1.0f;

static bool g_scorer_only = false;
static bool g_freeze_mic = false;
static bool g_freeze_mic_cfc = false;
static bool g_freeze_mac = false;
static bool g_freeze_mac_cfc = false;
static float g_exp_bridge_ramp = 0.0f;
static float g_sp_lambda = 0.002f;
static int g_ppo_warmup = 10;
static float g_ppo_ent_ovr = -1.0f;
static float g_ppo_l2_ovr = -1.0f;
static float g_ppo_mix_prev_ovr = -1.0f;
static float g_ppo_temp_lo_ovr = -1.0f;
static float g_ppo_t_mac_s = -1.0f, g_ppo_t_mac_e = -1.0f;
static float g_ppo_t_mic_s = -1.0f, g_ppo_t_mic_e = -1.0f;
static float g_ppo_t_pt_s  = -1.0f, g_ppo_t_pt_e  = -1.0f;
static float g_ppo_t_gt_s  = -1.0f, g_ppo_t_gt_e  = -1.0f;
static int   g_ppo_temp_decay_iters = 60;
static float g_ppo_lr_mac_mult = 1.0f;
static float g_ppo_rhine_weight = 0.0f;
static int g_eval_max_ticks = SIM_EVAL_MAX_TICKS;

static void append_csv(const char *csv_path, const char *phase, const char *fac, int gen,
                       const char *opp, float train_wr, float eval_wr, float vp_margin,
                       float kills, float losses, float tech, float moe_bal, double ms_per_match) {
  if (!csv_path || !csv_path[0]) return;
  bool exists = false;
  FILE *chk = fopen(csv_path, "r");
  if (chk) { exists = true; fclose(chk); }
  FILE *f = fopen(csv_path, "a");
  if (!f) {
    fprintf(stderr, "[ERROR] Failed to open metrics CSV for append: %s\n", csv_path);
    return;
  }
  if (!exists) {
    fprintf(f, "timestamp,run_id,sim_ver,eval_seed,phase,faction,gen,opponent,train_wr,eval_wr,vp_margin,kills,losses,tech,moe_bal,lr,kl,ms_per_match\n");
  }
  fprintf(f, "%lld,%s,v8.1_r4,%llu,%s,%s,%d,%s,%.2f,%.2f,%.1f,%.2f,%.2f,%.2f,%.3f,%.6f,%.5f,%.2f\n",
          (long long)time(NULL), g_run_id, (unsigned long long)g_eval_seed_base, phase, fac, gen, opp,
          train_wr, eval_wr, vp_margin, kills, losses, tech, moe_bal, g_log_lr, g_log_kl, ms_per_match);
  fclose(f);
}

/* Per-tier mastery gates: Easy -> Standard -> Hard -> Expert -> ULTRA (2x Expert Nightmare!) */
static const float TIER_TARGET_WR[COH2_NUM_AI_DIFFS] = { 95.0f, 90.0f, 85.0f, 80.0f, 75.0f };
static const float TIER_MIN_VP[COH2_NUM_AI_DIFFS]    = { 300.0f, 200.0f, 120.0f, 80.0f, 40.0f };

/* Stage 1: Train one faction's LNN-MoE steadily up the ladder Easy -> Standard -> Hard -> Expert -> ULTRA */
static bool train_faction_vs_ai(Coh2LnnMoeModel *model, const char *ckpt_dir, const char *ckpt_path,
                                const char *csv_path, int n_threads, int pop_pairs, int max_gens,
                                int max_tier, int min_gens_per_tier, float target_expert_wr,
                                float lr, float sigma) {
  const char *fac_name = (model->faction == COH2_FAC_SOVIET) ? "SOVIET" : "OSTHEER";
  const char *fac_slug = (model->faction == COH2_FAC_SOVIET) ? "soviet" : "ostheer";
  const char *opp_name = (model->faction == COH2_FAC_SOVIET) ? "OSTHEER" : "SOVIET";
  int opp_fac = 1 - model->faction;
  AdamState *adam = (AdamState *)calloc(1, sizeof(AdamState));
  if (!adam) return false;

  if (max_tier < 0) max_tier = 0;
  if (max_tier >= COH2_NUM_AI_DIFFS) max_tier = COH2_NUM_AI_DIFFS - 1;
  int diff = model->stage;
  if (diff < 0) diff = 0;
  if (diff > max_tier) {
    printf("[%s] Already graduated past requested --max-tier %s (current stage=%d).\n",
           fac_name, COH2_AI_DIFFS[max_tier].name, model->stage);
    free(adam);
    return (model->stage > max_tier);
  }

  printf("\n================================================================================\n");
  printf("[LADDER] Training %s LNN-MoE (%d params, Commander+LatencyDR) vs %s Built-in AI\n",
         fac_name, COH2_LNN_MOE_PARAMS, opp_name);
  printf("         Ladder: %s -> %s | MinGens/Tier=%d | Threads=%d | Pop=%d\n",
         COH2_AI_DIFFS[diff].name, COH2_AI_DIFFS[max_tier].name,
         min_gens_per_tier, n_threads, pop_pairs * 2);
  printf("================================================================================\n");
  fflush(stdout);

  /* Baseline check before updates (400 games = Dual-Seed 200g+200g across all 5 maps & both spawns!) */
  EvalSummary base_s1, base_s2;
  EvalSummary base_ev = run_dual_seed_eval(n_threads, model->faction, CTRL_LNN_MOE, 0, model,
                                           opp_fac, CTRL_BUILTIN_AI, diff, NULL, diff, &base_s1, &base_s2);
  bool has_base_exp = (diff == AI_DIFF_EXPERT || diff == AI_DIFF_ULTRA);
  float base_exp_wr = (diff == AI_DIFF_EXPERT) ? base_ev.win_rate : -1.0f;
  if (diff == AI_DIFF_ULTRA) {
    EvalSummary bexp = run_dual_seed_eval(n_threads, model->faction, CTRL_LNN_MOE, 0, model,
                                          opp_fac, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, AI_DIFF_EXPERT, NULL, NULL);
    base_exp_wr = bexp.win_rate;
  }
  if (has_base_exp) model->best_vs_expert_wr = base_exp_wr;
  char exp_str[24];
  if (has_base_exp) snprintf(exp_str, sizeof(exp_str), "%.1f%%", base_exp_wr);
  else snprintf(exp_str, sizeof(exp_str), "N/A");
  printf("[%s] Init eval(400g: S1=%4.1f%% S2=%4.1f%%) vs %s %s: WR=%.1f%% VP=%+.0f K/L=%.1f/%.1f VK=%.1f Fuel=%.0f T=%.1f Upg=%.0f%%/%.0f%% MoE=%.3f (EXP=%s)\n",
         fac_name, base_s1.win_rate, base_s2.win_rate, opp_name, COH2_AI_DIFFS[diff].name,
         base_ev.win_rate, base_ev.avg_vp_margin, base_ev.avg_kills, base_ev.avg_losses,
         base_ev.avg_veh_kills, base_ev.avg_fuel, base_ev.avg_tech,
         base_ev.avg_upg_h * 100.0f, base_ev.avg_upg_s * 100.0f, base_ev.avg_moe_bal, exp_str);
  fflush(stdout);

  bool passed_target_tier = false;
  float best_stage_wr = base_ev.win_rate;
  float best_stage_fit = (diff == AI_DIFF_ULTRA)
                         ? (base_ev.win_rate * 2.2f + base_exp_wr * 1.0f + base_ev.avg_vp_margin * 0.03f)
                         : ((diff == AI_DIFF_EXPERT)
                            ? (base_ev.win_rate + base_ev.avg_vp_margin * 0.015f)
                            : base_ev.avg_fit);
  int gens_on_tier = 0;
  float expert_ramp = 1.0f;
  int low_wr_streak = 0;
  int drift_streak = 0;
  float sigma_scale = 1.0f;
  if (diff == AI_DIFF_EXPERT) {
    /* Stay >= 0.65f (ALWAYS 3-tick 1.5s Expert replan, zero 4-tick cliff!) and 100% Full Expert whenever >= 3%! */
    expert_ramp = (base_ev.win_rate < 3.0f) ? 0.65f : 1.0f;
  }
  if (diff == AI_DIFF_EXPERT && expert_ramp < 1.0f) {
    printf(">>> [%s] Starting high-floor ADC Expert Curriculum at ramp=%.0f%% (evals ALWAYS 100%% full Expert AI!) <<<\n",
           fac_name, expert_ramp * 100.0f);
    fflush(stdout);
  }
  Coh2LnnMoeModel *best_snap = (Coh2LnnMoeModel *)malloc(sizeof(Coh2LnnMoeModel));
  if (best_snap) *best_snap = *model;
  int act_slots[24];
  int n_act_slots = build_active_es_blocks(&base_ev, act_slots);
  if (g_scorer_only) {
    printf("[%s] FROZEN-BASE SCORER-ONLY ES: training ONLY PT_SCORER (%d params; %d base params 100%% FROZEN!)\n",
           fac_name, PT_PARAMS, COH2_BASE_PARAMS);
  } else {
    printf("[%s] Active-Expert Coordinate-Block ES: %d active blocks (incl. PT_SCORER=%d params)\n",
           fac_name, n_act_slots, PT_PARAMS);
  }
  fflush(stdout);

  for (int g = 1; g <= max_gens; ++g) {
    gens_on_tier++;
    double t0 = wall_sec();
    float tr_wr = 0.0f, tr_fit = 0.0f, tr_bal = 0.0f;
    int m_run = 0;
    int mpc = (diff >= AI_DIFF_ULTRA) ? 6 : ((diff >= AI_DIFF_EXPERT) ? 5 : ((diff >= AI_DIFF_HARD) ? 3 : 2));
    uint64_t gseed = srng_mix64(0x10000001ULL * (uint64_t)(model->generation + 1) ^ ((uint64_t)model->faction << 40) ^ g_eval_seed_base);
    float prog = (max_gens > 1) ? ((float)(g - 1) / (float)(max_gens - 1)) : 0.0f;
    float exp_anneal = 0.65f + 0.50f * 0.5f * (1.0f + cosf(3.14159265f * prog)); /* 1.15x -> 0.65x smooth cosine */
    float lr_warm = (gens_on_tier <= 6) ? ((float)gens_on_tier / 6.0f) : 1.0f;
    float cur_sigma = sigma * sigma_scale * (diff >= AI_DIFF_EXPERT ? exp_anneal : (diff >= AI_DIFF_HARD ? 0.92f : 1.0f));
    float cur_lr = lr * lr_warm * (diff >= AI_DIFF_EXPERT ? (0.75f + 0.35f * (1.0f - prog)) : (diff >= AI_DIFF_HARD ? 0.92f : 1.0f));

    bool mix_prev = (diff >= AI_DIFF_ULTRA);
    float use_ramp = (diff == AI_DIFF_EXPERT) ? expert_ramp : 1.0f;
    int block_mode = g_scorer_only ? 20
                     : ((diff >= AI_DIFF_HARD && n_act_slots > 0) ? act_slots[(g - 1) % n_act_slots] : -1);
    es_generation_step(model, adam, n_threads, pop_pairs, mpc,
                       CTRL_BUILTIN_AI, diff, NULL, NULL, 0, mix_prev, use_ramp, block_mode,
                       cur_sigma, cur_lr, 0.0005f, gseed,
                       &tr_wr, &tr_fit, &tr_bal, &m_run);
    if (diff == AI_DIFF_EXPERT) {
      if (expert_ramp < 1.0f && tr_wr >= 35.0f) {
        expert_ramp = fminf(1.0f, expert_ramp + 0.15f);
        low_wr_streak = 0;
        printf(">>> [%s gen=%03d] ADC Curriculum Ramp UP   -> %.0f%% (trWR=%.1f%%)! <<<\n",
               fac_name, model->generation, expert_ramp * 100.0f, tr_wr);
        fflush(stdout);
      } else if (expert_ramp > 0.60f && tr_wr < 10.0f) {
        low_wr_streak++;
        if (low_wr_streak >= 4) {
          expert_ramp = fmaxf(0.60f, expert_ramp - 0.10f);
          low_wr_streak = 0;
          printf(">>> [%s gen=%03d] ADC Curriculum Ramp DOWN -> %.0f%% (trWR=%.1f%%, keeping 3-tick Expert!) <<<\n",
                 fac_name, model->generation, expert_ramp * 100.0f, tr_wr);
          fflush(stdout);
        }
      } else {
        low_wr_streak = 0;
      }
    }
    double dt_s = wall_sec() - t0;
    double ms_m = (dt_s * 1000.0) / (double)(m_run > 0 ? m_run : 1);

    if (g % 5 == 0 || g == 1 || g == max_gens) {
      EvalSummary ev1, ev2;
      EvalSummary ev = run_dual_seed_eval(n_threads, model->faction, CTRL_LNN_MOE, 0, model,
                                          opp_fac, CTRL_BUILTIN_AI, diff, NULL, diff, &ev1, &ev2);
      EvalSummary ul = {0};
      bool ran_sec = false;
      if (diff == AI_DIFF_EXPERT) {
        ul = run_parallel_eval(n_threads, 100, model->faction, CTRL_LNN_MOE, 0, model,
                               opp_fac, CTRL_BUILTIN_AI, AI_DIFF_ULTRA, NULL, 9000ULL + AI_DIFF_ULTRA);
        ran_sec = true;
      } else if (diff == AI_DIFF_ULTRA) {
        ul = run_dual_seed_eval(n_threads, model->faction, CTRL_LNN_MOE, 0, model,
                                opp_fac, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, AI_DIFF_EXPERT, NULL, NULL);
        ran_sec = true;
      }
      char sec_str[24];
      if (ran_sec) snprintf(sec_str, sizeof(sec_str), "%4.1f%%", ul.win_rate);
      else snprintf(sec_str, sizeof(sec_str), "  N/A");
      printf("[%s gen=%03d (t%d:%02d) vs %s %-6s] trWR=%5.1f%% evalWR=%5.1f%% (S1=%4.1f%% S2=%4.1f%%) VP=%+5.0f K/L=%4.1f/%4.1f "
             "VK=%3.1f MT=%3.1f Fuel=%3.0f Cmd=%3.1f T=%.1f Upg=%.0f%% %s=%s MoE=%.3f | %.2f ms/m\n",
             fac_name, model->generation, diff, gens_on_tier, opp_name, COH2_AI_DIFFS[diff].name,
             tr_wr, ev.win_rate, ev1.win_rate, ev2.win_rate, ev.avg_vp_margin, ev.avg_kills, ev.avg_losses,
             ev.avg_veh_kills, ev.avg_med_tanks, ev.avg_fuel, ev.avg_cmd_callins, ev.avg_tech,
             ev.avg_upg_h * 100.0f, (diff == AI_DIFF_ULTRA) ? "EXP" : "ULT", sec_str, ev.avg_moe_bal, ms_m);
      fflush(stdout);

      g_log_lr = cur_lr;
      g_log_kl = -1.0f;
      append_csv(csv_path, "vs_ai", fac_name, model->generation, COH2_AI_DIFFS[diff].name,
                 tr_wr, ev.win_rate, ev.avg_vp_margin, ev.avg_kills, ev.avg_losses,
                 ev.avg_tech, ev.avg_moe_bal, ms_m);

      if (diff == AI_DIFF_EXPERT && expert_ramp < 1.0f && ev.win_rate >= 15.0f) {
        expert_ramp = 1.0f;
        printf(">>> [%s gen=%03d] Eval vs Full Expert hit %.1f%% -> snapping ADC ramp to 100%%! <<<\n",
               fac_name, model->generation, ev.win_rate);
        fflush(stdout);
      }

      bool improved = false;
      float cur_combo = (diff == AI_DIFF_ULTRA)
                        ? (ev.win_rate * 2.2f + ul.win_rate * 1.0f + ev.avg_vp_margin * 0.03f + ul.avg_med_tanks * 1.5f)
                        : ((diff == AI_DIFF_EXPERT)
                           ? (ev.win_rate + ev.avg_vp_margin * 0.015f)
                           : ev.win_rate);
      float exp_save_min = fminf(72.0f, base_exp_wr - 4.0f);
      float exp_rb_min   = fminf(68.0f, base_exp_wr - 14.0f);
      if (diff == AI_DIFF_ULTRA) {
        improved = (cur_combo > best_stage_fit) && (ul.win_rate >= exp_save_min);
      } else if (diff == AI_DIFF_EXPERT) {
        /* Strict non-decreasing WR + combined WR/VP gain gate (zero -1pp WR drift!) */
        improved = (cur_combo > best_stage_fit) && (ev.win_rate >= best_stage_wr) && (ev.win_rate > 0.0f);
      } else {
        improved = ((ev.win_rate > best_stage_wr) ||
                    (fabsf(ev.win_rate - best_stage_wr) < 0.01f && ev.avg_fit > best_stage_fit)) &&
                   (ev.win_rate > 0.0f || diff == 0);
      }
      if (improved) {
        best_stage_wr = ev.win_rate;
        best_stage_fit = (diff >= AI_DIFF_EXPERT) ? cur_combo : ev.avg_fit;
        drift_streak = 0;
        n_act_slots = build_active_es_blocks(&ev, act_slots);
        if (diff == AI_DIFF_EXPERT && ev.win_rate > model->best_vs_expert_wr) {
          model->best_vs_expert_wr = ev.win_rate;
        } else if (diff == AI_DIFF_ULTRA && ul.win_rate > model->best_vs_expert_wr) {
          model->best_vs_expert_wr = ul.win_rate;
        }
        model->stage = diff;
        if (best_snap) *best_snap = *model;
        coh2_model_save(ckpt_path, model);
        if (diff == AI_DIFF_ULTRA && ul.win_rate >= 80.0f) {
          char e_path[512];
          snprintf(e_path, sizeof(e_path), "%s\\%s_tier3_expert.bin", ckpt_dir, fac_slug);
          coh2_model_save(e_path, model);
        }
        if (diff == AI_DIFF_ULTRA && ev.win_rate >= 3.0f && ul.win_rate >= 70.0f) {
          char u_path[512];
          snprintf(u_path, sizeof(u_path), "%s\\%s_tier4_ultra.bin", ckpt_dir, fac_slug);
          coh2_model_save(u_path, model);
        }
      } else if (diff >= AI_DIFF_EXPERT && best_snap &&
                 ((diff == AI_DIFF_EXPERT && best_stage_wr >= 10.0f && (ev.win_rate < best_stage_wr - 8.0f || cur_combo < best_stage_fit - 5.0f)) ||
                  (diff == AI_DIFF_ULTRA && (ul.win_rate < exp_rb_min || (best_stage_wr >= 15.0f && ev.win_rate < best_stage_wr - 12.0f))))) {
        drift_streak++;
        if (drift_streak >= 3) {
          int cur_gen = model->generation;
          *model = *best_snap;
          model->generation = cur_gen;
          memset(adam, 0, sizeof(*adam));
          sigma_scale = fmaxf(0.68f, sigma_scale * 0.88f);
          drift_streak = 0;
          printf(">>> [%s gen=%03d] Elitist Rollback to bestWR=%.1f%% (sigma_scale=%.2f) <<<\n",
                 fac_name, model->generation, best_stage_wr, sigma_scale);
          fflush(stdout);
        }
      } else {
        drift_streak = 0;
      }

      /* Steady tier graduation: fast graduation past Easy(5)/Std(10) so model preserves plasticity for Hard/Expert! */
      float tier_wr_req = (diff == AI_DIFF_EXPERT) ? target_expert_wr : TIER_TARGET_WR[diff];
      float tier_vp_req = TIER_MIN_VP[diff];
      int eff_min_gens = (diff == 0) ? 5 : ((diff == 1) ? 10 : min_gens_per_tier);
      if (gens_on_tier >= eff_min_gens && ev.win_rate >= tier_wr_req && ev.avg_vp_margin >= tier_vp_req) {
        /* Always verify the EXACT checkpoint object that will be saved (zero verified-vs-saved weight mismatch!) */
        Coh2LnnMoeModel *cand_grad = (best_snap && best_stage_wr > ev.win_rate + 2.5f) ? best_snap : model;
        EvalSummary verify = run_parallel_eval(n_threads, 100, cand_grad->faction, CTRL_LNN_MOE, 0, cand_grad,
                                               opp_fac, CTRL_BUILTIN_AI, diff, NULL,
                                               srng_mix64(0x77770000ULL + (uint64_t)diff * 1009ULL + (uint64_t)cand_grad->generation));
        printf(">>> [%s] 100-GAME UNSEEN VERIFY (gen=%d) vs %s %s AI: WR=%.1f%% VP=%+.0f K/L=%.1f/%.1f VK=%.1f Cmd=%.1f T=%.1f MoE=%.3f <<<\n",
               fac_name, cand_grad->generation, opp_name, COH2_AI_DIFFS[diff].name, verify.win_rate, verify.avg_vp_margin,
               verify.avg_kills, verify.avg_losses, verify.avg_veh_kills, verify.avg_cmd_callins, verify.avg_tech, verify.avg_moe_bal);
        fflush(stdout);
        if (verify.win_rate >= tier_wr_req && verify.avg_vp_margin >= tier_vp_req * 0.8f) {
          static const char *tier_slugs[COH2_NUM_AI_DIFFS] = {
            "tier0_easy", "tier1_standard", "tier2_hard", "tier3_expert", "tier4_ultra"
          };
          char mile_path[512];
          snprintf(mile_path, sizeof(mile_path), "%s\\%s_%s.bin", ckpt_dir, fac_slug, tier_slugs[diff]);
          if (diff >= AI_DIFF_EXPERT && verify.win_rate > cand_grad->best_vs_expert_wr) {
            cand_grad->best_vs_expert_wr = verify.win_rate;
          }
          cand_grad->stage = diff + 1;
          *model = *cand_grad;
          if (best_snap) *best_snap = *cand_grad;
          coh2_model_save(mile_path, model);
          coh2_model_save(ckpt_path, model);
          printf("================================================================================\n");
          printf("[TIER CLEARED] %s mastered %s %s AI (%.1f%% >= %.1f%%, VP %+.0f) -> %s\n",
                 fac_name, opp_name, COH2_AI_DIFFS[diff].name, verify.win_rate, tier_wr_req,
                 verify.avg_vp_margin, mile_path);
          printf("================================================================================\n");
          fflush(stdout);

          if (diff >= max_tier) {
            passed_target_tier = true;
            break;
          }
          diff++;
          gens_on_tier = 0;
          low_wr_streak = 0;
          expert_ramp = (diff == AI_DIFF_EXPERT) ? 0.20f : 1.0f;
          best_stage_wr = -1.0f;
          best_stage_fit = -1e9f;
          memset(adam, 0, sizeof(*adam));
          printf(">>> [%s] Advancing to next ladder tier: %s (MPx%.2f Fuelx%.2f Muni=%.2f Catchup=%.2f RetDelay=%.1fs Dodge=%.0f%%) <<<\n",
                 fac_name, COH2_AI_DIFFS[diff].name, COH2_AI_DIFFS[diff].mp_mult,
                 COH2_AI_DIFFS[diff].fuel_mult, COH2_AI_DIFFS[diff].muni_mult,
                 COH2_AI_DIFFS[diff].catchup_mult, COH2_AI_DIFFS[diff].retreat_delay,
                 COH2_AI_DIFFS[diff].dodge_chance * 100.0f);
          fflush(stdout);
        }
      }
    }
  }

  if (best_snap && !passed_target_tier) *model = *best_snap;
  if (best_snap) free(best_snap);
  free(adam);
  return passed_target_tier;
}

/* Stage 2: Alternating Soviet vs Ostheer Self-Play Arms Race + Hall-of-Fame + Expert Anchor */
static void train_selfplay_arms_race(Coh2LnnMoeModel *sov, const char *sov_path,
                                     Coh2LnnMoeModel *ger, const char *ger_path,
                                     const char *csv_path, int n_threads, int pop_pairs,
                                     int rounds, int gens_per_phase, float target_sp_wr,
                                     float lr, float sigma) {
  Coh2LnnMoeModel *hof_sov = (Coh2LnnMoeModel *)calloc(HOF_CAP, sizeof(Coh2LnnMoeModel));
  Coh2LnnMoeModel *hof_ger = (Coh2LnnMoeModel *)calloc(HOF_CAP, sizeof(Coh2LnnMoeModel));
  if (!hof_sov || !hof_ger) { free(hof_sov); free(hof_ger); return; }
  int hof_sov_n = 1, hof_ger_n = 1;
  hof_sov[0] = *sov;
  hof_ger[0] = *ger;

  printf("\n################################################################################\n");
  printf("[STAGE 2] SOVIET vs OSTHEER SELF-PLAY ARMS RACE (PFSP Hall-of-Fame + Expert Anchor)\n");
  printf("          Rounds=%d | Gens/Phase=%d | Target=%.1f%% | Threads=%d\n",
         rounds, gens_per_phase, target_sp_wr, n_threads);
  printf("################################################################################\n");
  fflush(stdout);

  AdamState *adam = (AdamState *)calloc(1, sizeof(AdamState));
  if (!adam) { free(hof_sov); free(hof_ger); return; }

  for (int r = 1; r <= rounds; ++r) {
    for (int side = 0; side < 2; ++side) {
      Coh2LnnMoeModel *me = (side == 0) ? sov : ger;
      const Coh2LnnMoeModel *opp = (side == 0) ? ger : sov;
      const char *me_path = (side == 0) ? sov_path : ger_path;
      const char *me_name = (side == 0) ? "SOVIET" : "OSTHEER";
      const char *opp_name = (side == 0) ? "OSTHEER" : "SOVIET";
      Coh2LnnMoeModel *opp_hof = (side == 0) ? hof_ger : hof_sov;
      int opp_hof_n = (side == 0) ? hof_ger_n : hof_sov_n;

      memset(adam, 0, sizeof(*adam));
      printf("\n--- [Self-Play Round %d] Optimizing %s vs frozen %s (HoF=%d + 25%% Expert Anchor) ---\n",
             r, me_name, opp_name, opp_hof_n);
      fflush(stdout);

      EvalSummary sp_init = run_parallel_eval(n_threads, 20, me->faction, CTRL_LNN_MOE, 0, me,
                                              opp->faction, CTRL_LNN_MOE, 0, opp, 0xABCD0000ULL + (uint64_t)r);
      int sp_slots[24];
      int n_sp_slots = build_active_es_blocks(&sp_init, sp_slots);
      EvalSummary base_ex = run_parallel_eval(n_threads, 40, me->faction, CTRL_LNN_MOE, 0, me,
                                              opp->faction, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 0xFACE0000ULL);
      float min_anchor_wr = fmaxf(0.0f, base_ex.win_rate - 5.0f);
      float best_sp_wr = -1.0f;
      char sp_cand_path[528];
      snprintf(sp_cand_path, sizeof(sp_cand_path), "%s.sp_cand", me_path);

      for (int g = 1; g <= gens_per_phase; ++g) {
        double t0 = wall_sec();
        float tr_wr = 0.0f, tr_fit = 0.0f, tr_bal = 0.0f;
        int m_run = 0;
        uint64_t gseed = 0x55550001ULL * (uint64_t)(me->generation + 1) ^ ((uint64_t)r << 32);

        es_generation_step(me, adam, n_threads, pop_pairs, 5,
                           CTRL_LNN_MOE, 0, opp, opp_hof, opp_hof_n, true, 1.0f, sp_slots[(g - 1) % n_sp_slots],
                           sigma * 0.70f, lr * 0.70f, 0.0005f, gseed,
                           &tr_wr, &tr_fit, &tr_bal, &m_run);
        double dt_s = wall_sec() - t0;
        double ms_m = (dt_s * 1000.0) / (double)(m_run > 0 ? m_run : 1);

        if (g % 5 == 0 || g == gens_per_phase) {
          EvalSummary sp = run_parallel_eval(n_threads, 20, me->faction, CTRL_LNN_MOE, 0, me,
                                             opp->faction, CTRL_LNN_MOE, 0, opp, 0xABCD0000ULL + (uint64_t)r);
          EvalSummary ex = run_parallel_eval(n_threads, 20, me->faction, CTRL_LNN_MOE, 0, me,
                                             opp->faction, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 0xFACE0000ULL + (uint64_t)r);
          printf("[SP R%02d %s gen=%03d] vsModelWR=%5.1f%% vsExpertWR=%5.1f%% VP=%+5.0f K/L=%4.1f/%4.1f MoE=%.3f | %.2f ms/m\n",
                 r, me_name, me->generation, sp.win_rate, ex.win_rate,
                 sp.avg_vp_margin, sp.avg_kills, sp.avg_losses, sp.avg_moe_bal, ms_m);
          fflush(stdout);

          append_csv(csv_path, "selfplay", me_name, me->generation, opp_name,
                     tr_wr, sp.win_rate, sp.avg_vp_margin, sp.avg_kills, sp.avg_losses,
                     sp.avg_tech, sp.avg_moe_bal, ms_m);

          if (ex.win_rate >= min_anchor_wr && sp.win_rate >= best_sp_wr) {
            best_sp_wr = sp.win_rate;
            coh2_model_save(sp_cand_path, me);
            if (ex.win_rate >= 70.0f) {
              me->best_vs_expert_wr = ex.win_rate;
              coh2_model_save(me_path, me);
            }
          }
          if (sp.win_rate >= target_sp_wr && ex.win_rate >= min_anchor_wr) {
            printf(">>> [SP R%02d] %s reached %.1f%% vs %s (Expert anchor %.1f%% >= %.1f%%) — switching side! <<<\n",
                   r, me_name, sp.win_rate, opp_name, ex.win_rate, min_anchor_wr);
            fflush(stdout);
            break;
          }
        }
      }
      /* Reload best Expert-anchored self-play candidate (or baseline if none beat anchor guard) */
      if (!coh2_model_load(sp_cand_path, me)) coh2_model_load(me_path, me);
      /* Push newly evolved champion into Hall-of-Fame ring buffer */
      if (side == 0) {
        hof_sov[hof_sov_n < HOF_CAP ? hof_sov_n++ : (r % HOF_CAP)] = *sov;
      } else {
        hof_ger[hof_ger_n < HOF_CAP ? hof_ger_n++ : (r % HOF_CAP)] = *ger;
      }
    }
  }
  free(hof_sov);
  free(hof_ger);
  free(adam);
}

/* ============================================================================
   Stage 1 (v6.0): Exact-Gradient C11 Actor-Critic PPO + GAE + Switch-MoE
   ============================================================================ */
static bool train_faction_vs_ai_ppo(Coh2LnnMoeModel *model, const char *ckpt_dir, const char *ckpt_path,
                                    const char *csv_path, int n_threads, int batch_eps, int ppo_epochs,
                                    int max_iters, int max_tier, float target_expert_wr,
                                    float lr_actor, float temp_start, float ultra_mix, float aux_coef) {
  const char *fac_name = (model->faction == COH2_FAC_SOVIET) ? "SOVIET" : "OSTHEER";
  const char *fac_slug = (model->faction == COH2_FAC_SOVIET) ? "soviet" : "ostheer";
  const char *opp_name = (model->faction == COH2_FAC_SOVIET) ? "OSTHEER" : "SOVIET";
  int opp_fac = 1 - model->faction;

  if (max_tier < 0) max_tier = 0;
  if (max_tier >= COH2_NUM_AI_DIFFS) max_tier = COH2_NUM_AI_DIFFS - 1;
  int diff = model->stage;
  if (diff < 0) diff = 0;
  if (diff > max_tier) diff = max_tier;

  PpoWorkspace *ws = ppo_workspace_alloc(batch_eps, n_threads);
  PpoAdam *adam = (PpoAdam *)calloc(1, sizeof(PpoAdam));
  Coh2PpoCritic *critic = (Coh2PpoCritic *)calloc(1, sizeof(Coh2PpoCritic));
  Coh2LnnMoeModel *best_snap = (Coh2LnnMoeModel *)malloc(sizeof(Coh2LnnMoeModel));
  Coh2LnnMoeModel *init_snap = (Coh2LnnMoeModel *)malloc(sizeof(Coh2LnnMoeModel));
  if (!ws || !adam || !critic || !best_snap || !init_snap) {
    ppo_workspace_free(ws); free(adam); free(critic); free(best_snap); free(init_snap);
    return false;
  }
  ppo_critic_init(critic, 0x99887766ULL ^ ((uint64_t)model->faction << 32) ^ (uint64_t)model->generation);
  *best_snap = *model;
  *init_snap = *model;

  printf("\n================================================================================\n");
  printf("[PPO v6.0] Exact-Gradient C11 Actor-Critic PPO+GAE+SwitchMoE (%d params)\n", COH2_LNN_MOE_PARAMS);
  printf("           %s vs %s %s | Batch=%d eps | Epochs=%d | LR=%.5f | Temp=%.2f | Threads=%d\n",
         fac_name, opp_name, COH2_AI_DIFFS[diff].name, batch_eps, ppo_epochs, lr_actor, temp_start, n_threads);
  printf("================================================================================\n");
  fflush(stdout);

  EvalSummary base_s1, base_s2;
  EvalSummary base_ev = run_dual_seed_eval(n_threads, model->faction, CTRL_LNN_MOE, 0, model,
                                           opp_fac, CTRL_BUILTIN_AI, diff, NULL, diff, &base_s1, &base_s2);
  EvalSummary base_exp = (diff == AI_DIFF_EXPERT)
                         ? base_ev
                         : run_dual_seed_eval(n_threads, model->faction, CTRL_LNN_MOE, 0, model,
                                              opp_fac, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL,
                                              AI_DIFF_EXPERT, NULL, NULL);
  EvalSummary base_ul = (diff == AI_DIFF_ULTRA)
                        ? base_ev
                        : run_parallel_eval(n_threads, 100, model->faction, CTRL_LNN_MOE, 0, model,
                                            opp_fac, CTRL_BUILTIN_AI, AI_DIFF_ULTRA, NULL, 9000ULL + AI_DIFF_ULTRA);
  model->best_vs_expert_wr = base_exp.win_rate;
  printf("[%s PPO Init(400g: S1=%4.1f%% S2=%4.1f%%)] vs %-6s WR=%5.1f%% VP=%+4.0f K/L=%.1f/%.1f VK=%.1f MT=%.1f F=%3.0f T=%.1f Upg=%.0f%% MoE=%.3f | EXP=%5.1f%% ULT=%4.1f%%\n",
         fac_name, base_s1.win_rate, base_s2.win_rate, COH2_AI_DIFFS[diff].name, base_ev.win_rate, base_ev.avg_vp_margin,
         base_ev.avg_kills, base_ev.avg_losses, base_ev.avg_veh_kills, base_ev.avg_med_tanks,
         base_ev.avg_fuel, base_ev.avg_tech, base_ev.avg_upg_h * 100.0f, base_ev.avg_moe_bal,
         base_exp.win_rate, base_ul.win_rate);
  fflush(stdout);

  float best_score = (diff == AI_DIFF_ULTRA)
                     ? (base_exp.win_rate * 0.7f + base_ul.win_rate * 2.2f + base_ul.avg_vp_margin * 0.03f + base_exp.avg_med_tanks * 1.5f)
                     : ((diff == AI_DIFF_EXPERT)
                        ? (base_exp.win_rate + base_ul.win_rate * 0.8f + base_exp.avg_vp_margin * 0.03f + base_exp.avg_med_tanks * 1.5f)
                        : (base_ev.win_rate + base_ev.avg_vp_margin * 0.03f + base_ev.avg_med_tanks * 1.5f));
  float best_wr = base_ev.win_rate;
  float best_ul_wr = base_ul.win_rate;
  bool passed = false;

  /* Structured Expert Mixture (Astra P1-5): 60% Full Expert + 20% 75%-Ramp (3-tick!) + 20% Hard
     with independent per-tier advantage normalization — NEVER drops into 4-tick cliff! */
  int drift_streak = 0;
  float lr_scale = 1.0f;
  int warmup_until = g_ppo_warmup;
  int tier_start_it = 1;
  bool use_structured_exp_mix = (diff == AI_DIFF_EXPERT && ultra_mix <= 0.0f);
  if (use_structured_exp_mix) {
    if (g_exp_bridge_ramp >= 0.55f && g_exp_bridge_ramp < 0.99f) {
      printf(">>> [%s PPO v8.0] 3-Tick Bridge Mix (50%% %.0f%%-3tick + 30%% Full Expert + 20%% Hard, per-tier adv norm, L2-SP=%.4f%s) <<<\n",
             fac_name, g_exp_bridge_ramp * 100.0f, g_sp_lambda, g_scorer_only ? ", SCORER-ONLY" : "");
    } else {
      printf(">>> [%s PPO v8.0] Differentiable PT_SCORER + Structured Mix (60%% Full Expert + 20%% 75%%-3tick + 20%% Hard, per-tier adv norm, L2-SP=%.4f%s) <<<\n",
             fac_name, g_sp_lambda, g_scorer_only ? ", SCORER-ONLY" : "");
    }
    fflush(stdout);
  }

  for (int it = 1; it <= max_iters; ++it) {
    double t0 = wall_sec();
    float prog = (max_iters > 1) ? ((float)(it - 1) / (float)(max_iters - 1)) : 0.0f;
    float cos_f = 0.5f * (1.0f + cosf(3.14159265f * prog));
    float decay_span = (float)(g_ppo_temp_decay_iters > 1 ? g_ppo_temp_decay_iters : 60);
    float t_prog = fminf(1.0f, (float)(it - tier_start_it) / decay_span);
    float t_cos = 0.5f * (1.0f + cosf(3.14159265f * t_prog));

    PpoHparams hp;
    memset(&hp, 0, sizeof(hp));
    float t_hi = fmaxf(0.10f, temp_start);
    float t_lo = (g_ppo_temp_lo_ovr > 0.0f) ? fmaxf(0.08f, fminf(t_hi, g_ppo_temp_lo_ovr)) : fmaxf(0.12f, temp_start * 0.65f);
    float tm_s = (g_ppo_t_mac_s > 0.0f) ? g_ppo_t_mac_s : t_hi;
    float tm_e = (g_ppo_t_mac_e > 0.0f) ? g_ppo_t_mac_e : t_lo;
    float ti_s = (g_ppo_t_mic_s > 0.0f) ? g_ppo_t_mic_s : (t_hi * 0.80f);
    float ti_e = (g_ppo_t_mic_e > 0.0f) ? g_ppo_t_mic_e : (t_lo * 0.82f);
    float tp_s = (g_ppo_t_pt_s  > 0.0f) ? g_ppo_t_pt_s  : (t_hi * 0.90f);
    float tp_e = (g_ppo_t_pt_e  > 0.0f) ? g_ppo_t_pt_e  : (t_lo * 0.90f);
    float tg_s = (g_ppo_t_gt_s  > 0.0f) ? g_ppo_t_gt_s  : (t_hi * 0.68f);
    float tg_e = (g_ppo_t_gt_e  > 0.0f) ? g_ppo_t_gt_e  : (t_lo * 0.72f);
    hp.t_mac  = fmaxf(0.08f, tm_e + (tm_s - tm_e) * t_cos);
    hp.t_mic  = fmaxf(0.08f, ti_e + (ti_s - ti_e) * t_cos);
    hp.t_pt   = fmaxf(0.08f, tp_e + (tp_s - tp_e) * t_cos);
    hp.t_gate = fmaxf(0.08f, tg_e + (tg_s - tg_e) * t_cos);
    hp.sigma_c = fmaxf(0.25f, (t_lo * 0.72f) + (t_hi * 0.72f - t_lo * 0.72f) * t_cos);
    hp.lr_mac_mult = g_ppo_lr_mac_mult;
    hp.rhine_weight = g_ppo_rhine_weight;
    hp.clip_eps = 0.20f;
    hp.ent_coef = (g_ppo_ent_ovr >= 0.0f) ? (g_ppo_ent_ovr * (0.25f + 0.75f * cos_f))
                  : ((model->generation > 50 || aux_coef <= 0.0f) ? (0.00005f + 0.00010f * cos_f) : (0.0015f + 0.0035f * cos_f));
    hp.vf_coef = 0.50f;
    hp.aux_coef = aux_coef;
    hp.l2_logit = (g_ppo_l2_ovr >= 0.0f) ? g_ppo_l2_ovr
                  : ((model->generation > 50 || aux_coef <= 0.0f) ? 0.00001f : 0.0002f);
    /* Extended RTS credit horizon + GRPO hybrid: covers full Minute 0-20 arc! */
    hp.gamma_mac = 0.9998f;
    hp.gamma_mic = 0.9994f;
    hp.gae_lam = 0.997f;
    hp.freeze_base = g_scorer_only;
    hp.freeze_mic = g_freeze_mic;
    hp.freeze_mic_cfc = g_freeze_mic_cfc;
    hp.freeze_mac = g_freeze_mac;
    hp.freeze_mac_cfc = g_freeze_mac_cfc;
    hp.ref_w = init_snap->w;
    hp.sp_lambda = g_sp_lambda;

    float cur_lr = (it <= warmup_until) ? 0.0f : (lr_actor * lr_scale * (0.30f + 0.70f * cos_f));
    float cur_cr_lr = (it <= warmup_until) ? 0.0035f : fmaxf(0.0015f, lr_actor * 8.0f * (0.45f + 0.55f * cos_f));

    float mix_prev = 0.0f;
    int run_diff = diff;
    float use_ramp = 1.0f;
    if (diff == AI_DIFF_ULTRA) {
      mix_prev = (ultra_mix > 0.0f) ? (1.0f - ultra_mix) : 0.45f;
    } else if (diff == AI_DIFF_EXPERT && ultra_mix > 0.0f) {
      run_diff = AI_DIFF_ULTRA;
      mix_prev = 1.0f - ultra_mix;
    } else if (use_structured_exp_mix) {
      use_ramp = (g_exp_bridge_ramp >= 0.55f && g_exp_bridge_ramp < 0.99f) ? (-2.0f - g_exp_bridge_ramp) : -1.0f;
      mix_prev = 0.0f;
    } else if (diff == AI_DIFF_HARD && g_exp_bridge_ramp > 0.0f && g_exp_bridge_ramp < 0.999f) {
      use_ramp = g_exp_bridge_ramp;
      mix_prev = (g_ppo_mix_prev_ovr >= 0.0f) ? g_ppo_mix_prev_ovr : 0.0f;
    } else if (diff == AI_DIFF_HARD && g_ppo_mix_prev_ovr >= 0.0f) {
      mix_prev = g_ppo_mix_prev_ovr;
    } else if (diff == AI_DIFF_HARD && best_wr < 35.0f) {
      mix_prev = 0.25f;
    }

    float tr_wr = 0.0f, tr_bal = 0.0f, kl = 0.0f, ent = 0.0f;
    uint64_t iseed = srng_mix64(0x31415926ULL * (uint64_t)(model->generation + 1) ^ ((uint64_t)model->faction << 40) ^ g_eval_seed_base);
    ppo_iteration_step(ws, g_maps, g_num_maps, model, adam, critic, n_threads, batch_eps, ppo_epochs,
                       CTRL_BUILTIN_AI, run_diff, mix_prev, NULL, NULL, 0, false, use_ramp,
                       &hp, cur_lr, cur_cr_lr, iseed, &tr_wr, &tr_bal, &kl, &ent);

    double dt_s = wall_sec() - t0;
    double ms_m = (dt_s * 1000.0) / (double)batch_eps;

    if (it % 5 == 0 || it == 1 || it == max_iters) {
      EvalSummary ev1 = {0}, ev2 = {0}, tgt1 = {0}, tgt2 = {0};
      EvalSummary ev = {0}, ul = {0}, ev_tgt = {0};
      if (diff < AI_DIFF_EXPERT) {
        ev_tgt = run_dual_seed_eval(n_threads, model->faction, CTRL_LNN_MOE, 0, model,
                                    opp_fac, CTRL_BUILTIN_AI, diff, NULL, diff, &tgt1, &tgt2);
        if (it % 20 == 0 || it == max_iters) {
          ev = run_parallel_eval(n_threads, 100, model->faction, CTRL_LNN_MOE, 0, model,
                                 opp_fac, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 9000ULL + AI_DIFF_EXPERT);
        }
      } else {
        ev = run_dual_seed_eval(n_threads, model->faction, CTRL_LNN_MOE, 0, model,
                                opp_fac, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL,
                                AI_DIFF_EXPERT, &ev1, &ev2);
        ul = run_parallel_eval(n_threads, 100, model->faction, CTRL_LNN_MOE, 0, model,
                               opp_fac, CTRL_BUILTIN_AI, AI_DIFF_ULTRA, NULL,
                               9000ULL + AI_DIFF_ULTRA);
        ev_tgt = (diff == AI_DIFF_ULTRA) ? ul : ev;
      }

      const char *t_lbl = (diff < AI_DIFF_EXPERT) ? COH2_AI_DIFFS[diff].name : "EXP";
      const EvalSummary *ev_show = (diff < AI_DIFF_EXPERT) ? &ev_tgt : &ev;
      float s1_w = (diff < AI_DIFF_EXPERT) ? tgt1.win_rate : ev1.win_rate;
      float s2_w = (diff < AI_DIFF_EXPERT) ? tgt2.win_rate : ev2.win_rate;
      printf("[%s PPO it=%03d gen=%04d] trWR=%5.1f%% | %-4s=%5.1f%% (S1=%4.1f%% S2=%4.1f%% VP%+4.0f K/L=%.1f/%.1f VK=%.1f MT=%.1f F=%3.0f T=%.1f Upg=%.0f%%) "
             "| EXP=%5.1f%% | ULT=%4.1f%% (VP%+4.0f) | MoE=%.3f KL=%.4f(m=%.4f,i=%.4f,p=%.4f) H=%.2f | %.1fms/m\n",
             fac_name, it, model->generation, tr_wr, t_lbl,
             ev_show->win_rate, s1_w, s2_w, ev_show->avg_vp_margin, ev_show->avg_kills, ev_show->avg_losses,
             ev_show->avg_veh_kills, ev_show->avg_med_tanks, ev_show->avg_fuel, ev_show->avg_tech,
             ev_show->avg_upg_h * 100.0f,
             ev.win_rate, ul.win_rate, ul.avg_vp_margin, ev_show->avg_moe_bal,
             kl, g_ppo_last_mac_kl, g_ppo_last_mic_kl, g_ppo_last_pt_kl, ent, ms_m);
      fflush(stdout);

      g_log_lr = cur_lr;
      g_log_kl = kl;
      append_csv(csv_path, "ppo_vs_ai", fac_name, model->generation, COH2_AI_DIFFS[diff].name,
                 tr_wr, ev_tgt.win_rate, ev_tgt.avg_vp_margin, ev_tgt.avg_kills, ev_tgt.avg_losses,
                 ev_tgt.avg_tech, ev_tgt.avg_moe_bal, ms_m);

      float cur_score = (diff == AI_DIFF_ULTRA)
                        ? (ev.win_rate * 0.7f + ul.win_rate * 2.2f + ul.avg_vp_margin * 0.03f + ev.avg_med_tanks * 1.5f)
                        : ((diff == AI_DIFF_EXPERT)
                           ? (ev.win_rate + ul.win_rate * 0.8f + ev.avg_vp_margin * 0.03f + ev.avg_med_tanks * 1.5f)
                           : (ev_tgt.win_rate + ev_tgt.avg_vp_margin * 0.03f + ev_tgt.avg_med_tanks * 1.5f));
      bool ppo_exp_ok = (diff < AI_DIFF_ULTRA) || (ev.win_rate >= 72.0f);
      if (cur_score > best_score && ppo_exp_ok) {
        best_score = cur_score;
        best_wr = ev_tgt.win_rate;
        best_ul_wr = ul.win_rate;
        drift_streak = 0;
        if (ev.win_rate > model->best_vs_expert_wr) model->best_vs_expert_wr = ev.win_rate;
        model->stage = (ev.win_rate >= target_expert_wr) ? 4 : diff;
        *best_snap = *model;
        coh2_model_save(ckpt_path, model);
        if (ev.win_rate >= target_expert_wr) {
          char mile_path[512];
          snprintf(mile_path, sizeof(mile_path), "%s\\%s_tier3_expert.bin", ckpt_dir, fac_slug);
          coh2_model_save(mile_path, model);
          passed = true;
        }
        if (ul.win_rate >= 10.0f && ev.win_rate >= 75.0f) {
          char u_path[512];
          snprintf(u_path, sizeof(u_path), "%s\\%s_tier4_ultra.bin", ckpt_dir, fac_slug);
          coh2_model_save(u_path, model);
        }
      } else if (it > warmup_until + 10 &&
                 (cur_score < best_score - 8.5f || (best_wr >= 20.0f && ev_tgt.win_rate < best_wr - 14.0f))) {
        drift_streak++;
        if (drift_streak >= 2) {
          int cgen = model->generation;
          *model = *best_snap;
          model->generation = cgen;
          memset(adam, 0, sizeof(*adam));
          lr_scale = fmaxf(0.35f, lr_scale * 0.72f);
          drift_streak = 0;
          printf(">>> [%s PPO it=%03d] Safety Rollback -> bestWR=%.1f%% bestSc=%.1f (lr_scale=%.2f) <<<\n",
                 fac_name, it, best_wr, best_score, lr_scale);
          fflush(stdout);
        }
      } else {
        drift_streak = 0;
      }
      /* Auto-promote ladder stage during long PPO runs (Standard -> Hard -> Expert -> ULTRA!) */
      if (diff < max_tier && (it - tier_start_it) >= 15) {
        bool promo = (diff == AI_DIFF_EASY && ev_tgt.win_rate >= 90.0f) ||
                     (diff == AI_DIFF_STANDARD && ev_tgt.win_rate >= 85.0f) ||
                     (diff == AI_DIFF_HARD && ev_tgt.win_rate >= 85.0f) ||
                     (diff == AI_DIFF_EXPERT && ev.win_rate >= target_expert_wr);
        if (promo) {
          static const char *tslugs[COH2_NUM_AI_DIFFS] = { "tier0_easy", "tier1_standard", "tier2_hard", "tier3_expert", "tier4_ultra" };
          char mp_mile[512];
          snprintf(mp_mile, sizeof(mp_mile), "%s\\%s_%s.bin", ckpt_dir, fac_slug, tslugs[diff]);
          coh2_model_save(mp_mile, best_snap);
          diff++;
          best_score = -1e9f;
          best_wr = (diff == AI_DIFF_EXPERT) ? ev.win_rate : ul.win_rate;
          drift_streak = 0;
          lr_scale = 1.0f;
          tier_start_it = it;
          warmup_until = it + 3;
          printf(">>> [%s PPO it=%03d] AUTO-PROMOTING LADDER -> %s (saved %s | EXP=%.1f%% ULT=%.1f%%) <<<\n",
                 fac_name, it, COH2_AI_DIFFS[diff].name, mp_mile, ev.win_rate, ul.win_rate);
          fflush(stdout);
        }
      }
      /* Early stop only if BOTH Expert >= target + 5% AND ULTRA >= 25% */
      if (diff >= AI_DIFF_EXPERT && max_tier <= AI_DIFF_EXPERT && ultra_mix <= 0.0f &&
          it >= 25 && ev.win_rate >= target_expert_wr + 5.0f && ul.win_rate >= 25.0f) {
        printf(">>> [%s PPO] CRUSHED EXPERT (%.1f%%) AND STOLE ULTRA (%.1f%%)! <<<\n", fac_name, ev.win_rate, ul.win_rate);
        passed = true;
        break;
      }
    }
  }

  *model = *best_snap;
  printf("[%s PPO Done] Restored best checkpoint: gen=%d bestExpWR=%.1f%% bestUltWR=%.1f%%\n",
         fac_name, model->generation, best_wr, best_ul_wr);
  fflush(stdout);
  ppo_workspace_free(ws);
  free(adam);
  free(critic);
  free(best_snap);
  free(init_snap);
  return passed;
}

/* Stage 2 (v6.0): PPO Soviet vs Ostheer Self-Play Arms Race + Hall-of-Fame + Expert Anchor */
static void train_selfplay_arms_race_ppo(Coh2LnnMoeModel *sov, const char *sov_path,
                                         Coh2LnnMoeModel *ger, const char *ger_path,
                                         const char *csv_path, int n_threads, int batch_eps,
                                         int ppo_epochs, int rounds, int iters_per_phase,
                                         float target_sp_wr, float lr_actor) {
  Coh2LnnMoeModel *hof_sov = (Coh2LnnMoeModel *)calloc(HOF_CAP, sizeof(Coh2LnnMoeModel));
  Coh2LnnMoeModel *hof_ger = (Coh2LnnMoeModel *)calloc(HOF_CAP, sizeof(Coh2LnnMoeModel));
  PpoWorkspace *ws = ppo_workspace_alloc(batch_eps, n_threads);
  PpoAdam *adam = (PpoAdam *)calloc(1, sizeof(PpoAdam));
  Coh2PpoCritic *critic = (Coh2PpoCritic *)calloc(1, sizeof(Coh2PpoCritic));
  if (!hof_sov || !hof_ger || !ws || !adam || !critic) {
    free(hof_sov); free(hof_ger); ppo_workspace_free(ws); free(adam); free(critic); return;
  }
  int hof_sov_n = 1, hof_ger_n = 1;
  hof_sov[0] = *sov;
  hof_ger[0] = *ger;

  printf("\n################################################################################\n");
  printf("[STAGE 2 PPO] SOVIET vs OSTHEER SELF-PLAY ARMS RACE (PFSP HoF + 25%% Expert Anchor)\n");
  printf("              Rounds=%d | Iters/Phase=%d | Batch=%d | LR=%.5f\n", rounds, iters_per_phase, batch_eps, lr_actor);
  printf("################################################################################\n");
  fflush(stdout);

  for (int r = 1; r <= rounds; ++r) {
    for (int side = 0; side < 2; ++side) {
      Coh2LnnMoeModel *me = (side == 0) ? sov : ger;
      const Coh2LnnMoeModel *opp = (side == 0) ? ger : sov;
      const char *me_path = (side == 0) ? sov_path : ger_path;
      const char *me_name = (side == 0) ? "SOVIET" : "OSTHEER";
      const char *opp_name = (side == 0) ? "OSTHEER" : "SOVIET";
      Coh2LnnMoeModel *opp_hof = (side == 0) ? hof_ger : hof_sov;
      int opp_hof_n = (side == 0) ? hof_ger_n : hof_sov_n;

      memset(adam, 0, sizeof(*adam));
      ppo_critic_init(critic, 0x55AA0000ULL ^ ((uint64_t)r << 16) ^ (uint64_t)side);
      printf("\n--- [PPO Self-Play R%02d] Optimizing %s vs frozen %s (HoF=%d + 25%% Expert Anchor) ---\n",
             r, me_name, opp_name, opp_hof_n);
      fflush(stdout);

      EvalSummary base_ex = run_parallel_eval(n_threads, 40, me->faction, CTRL_LNN_MOE, 0, me,
                                              opp->faction, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 0xFACE0000ULL);
      float min_anchor_wr = fmaxf(0.0f, base_ex.win_rate - 5.0f);
      float best_sp_wr = -1.0f;
      char sp_cand_path[528];
      snprintf(sp_cand_path, sizeof(sp_cand_path), "%s.sp_cand", me_path);

      for (int it = 1; it <= iters_per_phase; ++it) {
        double t0 = wall_sec();
        PpoHparams hp = { 0.55f, 0.55f, 0.70f, 0.50f, 0.25f, 0.20f, 0.0005f, 0.50f, 0.005f, 0.00005f, 0.9995f, 0.9975f, 0.990f, false, NULL, 0.0f, false, false, false, false, 1.0f, 0.0f };
        float tr_wr = 0.0f, tr_bal = 0.0f, kl = 0.0f, ent = 0.0f;
        uint64_t iseed = 0x55550001ULL * (uint64_t)(me->generation + 1) ^ ((uint64_t)r << 32);
        ppo_iteration_step(ws, g_maps, g_num_maps, me, adam, critic, n_threads, batch_eps, ppo_epochs,
                           CTRL_LNN_MOE, 0, 0.0f, opp, opp_hof, opp_hof_n, true, 1.0f,
                           &hp, (it <= 2 ? lr_actor * 0.3f : lr_actor), lr_actor * 2.5f, iseed,
                           &tr_wr, &tr_bal, &kl, &ent);
        double ms_m = ((wall_sec() - t0) * 1000.0) / (double)batch_eps;

        if (it % 5 == 0 || it == iters_per_phase) {
          EvalSummary sp = run_parallel_eval(n_threads, 40, me->faction, CTRL_LNN_MOE, 0, me,
                                             opp->faction, CTRL_LNN_MOE, 0, opp, 0xABCD0000ULL + (uint64_t)r);
          EvalSummary ex = run_parallel_eval(n_threads, 40, me->faction, CTRL_LNN_MOE, 0, me,
                                             opp->faction, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 0xFACE0000ULL + (uint64_t)r);
          EvalSummary ul = run_parallel_eval(n_threads, 40, me->faction, CTRL_LNN_MOE, 0, me,
                                             opp->faction, CTRL_BUILTIN_AI, AI_DIFF_ULTRA, NULL, 9000ULL + AI_DIFF_ULTRA);
          printf("[SP-PPO R%02d %s gen=%04d] vsModel=%5.1f%% | vsEXP=%5.1f%% | vsULT=%4.1f%% | VP=%+4.0f MoE=%.3f | %.1fms/m\n",
                 r, me_name, me->generation, sp.win_rate, ex.win_rate, ul.win_rate,
                 sp.avg_vp_margin, sp.avg_moe_bal, ms_m);
          fflush(stdout);
          g_log_lr = lr_actor; g_log_kl = kl;
          append_csv(csv_path, "ppo_selfplay", me_name, me->generation, opp_name,
                     tr_wr, sp.win_rate, sp.avg_vp_margin, sp.avg_kills, sp.avg_losses,
                     sp.avg_tech, sp.avg_moe_bal, ms_m);
          if (ex.win_rate >= min_anchor_wr && sp.win_rate >= best_sp_wr) {
            best_sp_wr = sp.win_rate;
            coh2_model_save(sp_cand_path, me);
            if (ex.win_rate >= 75.0f) {
              me->best_vs_expert_wr = ex.win_rate;
              coh2_model_save(me_path, me);
            }
          }
          if (sp.win_rate >= target_sp_wr && ex.win_rate >= min_anchor_wr) break;
        }
      }
      if (!coh2_model_load(sp_cand_path, me)) coh2_model_load(me_path, me);
      if (side == 0) hof_sov[hof_sov_n < HOF_CAP ? hof_sov_n++ : (r % HOF_CAP)] = *sov;
      else           hof_ger[hof_ger_n < HOF_CAP ? hof_ger_n++ : (r % HOF_CAP)] = *ger;
    }
  }
  free(hof_sov); free(hof_ger); ppo_workspace_free(ws); free(adam); free(critic);
}

static void run_match_trace(const Coh2Map *map, const Coh2LnnMoeModel *m0, int fac0, int ctrl0, int diff0,
                            const Coh2LnnMoeModel *m1, int fac1, int ctrl1, int diff1,
                            uint64_t trace_seed) {
  SimState st;
  sim_init_match(&st, map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, trace_seed, false);
  int mic_p = st.model_micro_period;
  int mac_p = (mic_p > 4) ? mic_p : 4;
  printf("\n=== MATCH TRACE on %s (%s %s vs %s %s | model_dt=%.1fs | cmd=%d) ===\n", map->map_id,
         fac0 == 0 ? "SOVIET" : "OSTHEER", ctrl0 == CTRL_LNN_MOE ? "LNN-MoE" : COH2_AI_DIFFS[diff0].name,
         fac1 == 0 ? "SOVIET" : "OSTHEER", ctrl1 == CTRL_LNN_MOE ? "LNN-MoE" : COH2_AI_DIFFS[diff1].name,
         SIM_DT * (float)mic_p, st.p[0].cmd_available ? 1 : 0);
  for (st.tick = 0; st.tick < SIM_EVAL_MAX_TICKS; ++st.tick) {
    st.sim_sec = (float)st.tick * SIM_DT;
    if ((st.tick & 3) == 0) sim_update_supply(&st);
    sim_refresh_visibility(&st);
    int dec_first = st.tick & 1;
    for (int k = 0; k < 2; ++k) {
      int side = dec_first ^ k;
      if (st.p[side].ctrl_type == CTRL_LNN_MOE) {
        if ((st.tick % mac_p) == 0) sim_model_macro_step(&st, side, SIM_DT * (float)mac_p);
        if ((st.tick % mic_p) == 0) sim_model_micro_step(&st, side, SIM_DT * (float)mic_p);
      } else {
        int period = (st.p[side].ai_diff >= AI_DIFF_ULTRA) ? 2 :
                     ((st.p[side].ai_diff == AI_DIFF_EXPERT) ? 3 :
                     ((st.p[side].ai_diff == AI_DIFF_HARD) ? 4 :
                     ((st.p[side].ai_diff == AI_DIFF_STANDARD) ? 6 : 14)));
        if ((st.tick % period) == 0) sim_builtin_ai_step(&st, side);
      }
    }
    sim_step_combat_and_world(&st);
    bool ended = sim_check_terminal(&st);
    if (st.tick % 240 == 0 || ended) {
      printf("t=%4.0fs | P0: VP=%3.0f HQ=%4.0f CP=%2.0f MP=%4.0f F=%3.0f Pop=%3.0f T=%.0f K/L=%2d/%2d VK=%d Cmd=%d [",
             st.sim_sec, st.p[0].vp, st.p[0].bldg_hp[0], st.p[0].cp, st.p[0].mp, st.p[0].fuel, st.p[0].pop_used, st.p[0].tech_reached,
             st.p[0].squads_killed, st.p[0].squads_lost, st.p[0].vehicles_killed, st.p[0].cmd_callins_done);
      int c0[COH2_NUM_UNITS] = {0}, c1[COH2_NUM_UNITS] = {0};
      for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
        if (st.p[0].sq[i].alive) c0[st.p[0].sq[i].unit_idx]++;
        if (st.p[1].sq[i].alive) c1[st.p[1].sq[i].unit_idx]++;
      }
      for (int u = 0; u < COH2_NUM_UNITS; ++u) if (c0[u]) printf("%s:%d ", COH2_UNITS[fac0][u].name + 4, c0[u]);
      printf("] || P1: VP=%3.0f HQ=%4.0f CP=%2.0f Pop=%3.0f T=%.0f K/L=%2d/%2d Cmd=%d [",
             st.p[1].vp, st.p[1].bldg_hp[0], st.p[1].cp, st.p[1].pop_used, st.p[1].tech_reached,
             st.p[1].squads_killed, st.p[1].squads_lost, st.p[1].cmd_callins_done);
      for (int u = 0; u < COH2_NUM_UNITS; ++u) if (c1[u]) printf("%s:%d ", COH2_UNITS[fac1][u].name + 4, c1[u]);
      printf("]\n");
    }
    if (ended) break;
  }
  printf("Outcome=%s (winner=%d)\n", st.end_reason == SIM_END_ONGOING ? "TRUNCATED" :
         (st.end_reason == SIM_END_VP ? "VP" : "ANNIHILATION"), st.winner);
  printf("Terrain Deformations=%d | Garrisons Collapsed=%d | P0 Reinf=%d Ret=%d Cmd=%d Recrew=%d FuelEarned=%.0f PeakF=%.0f Upg(H=%d,S=%d) Ord(VP=%d,F=%d,T=%d,Cov=%d) | P1 Reinf=%d Ret=%d Cmd=%d Recrew=%d FuelEarned=%.0f\n",
         st.terrain_changes, st.gars_destroyed,
         st.p[0].reinforces_done, st.p[0].retreats_done, st.p[0].cmd_callins_done, st.p[0].recrews_done,
         st.p[0].fuel_earned, st.p[0].peak_fuel, st.p[0].global_upg_heal ? 1 : 0, st.p[0].global_upg_snare ? 1 : 0,
         st.p[0].ord_cap_vp, st.p[0].ord_cap_fuel, st.p[0].ord_cap_terr, st.p[0].ord_hold_cover,
         st.p[1].reinforces_done, st.p[1].retreats_done, st.p[1].cmd_callins_done, st.p[1].recrews_done,
         st.p[1].fuel_earned);
  printf("MoE Expert Hits P0 Macro: ");
  for (int e = 0; e < MAC_EXPERTS; ++e) printf("E%d=%d ", e, st.p[0].moe_usage.mac_hits[e]);
  printf("\nMoE Expert Hits P0 Micro: ");
  for (int e = 0; e < MIC_EXPERTS; ++e) printf("E%d=%d ", e, st.p[0].moe_usage.mic_hits[e]);
  printf("\n");
}

static void run_benchmark(int n_threads) {
  printf("\n================================================================================\n");
  printf("[BENCHMARK] CoH2 Headless Fidelity Simulator v3 Speed & AI Tier Balance Audit\n");
  printf("================================================================================\n");

  /* 1. Single-thread latency benchmark (LNN-MoE vs Expert AI) */
  Coh2LnnMoeModel dummy;
  coh2_model_init(&dummy, COH2_FAC_SOVIET, 42ULL);
  double t0 = wall_sec();
  const int n_single = 20;
  for (int i = 0; i < n_single; ++i) {
    sim_run_match(&g_maps[i % g_num_maps],
                  COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, &dummy,
                  COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL,
                  1000ULL + (uint64_t)i, (i & 1) != 0);
  }
  double single_ms = (wall_sec() - t0) * 1000.0 / (double)n_single;

  /* 2. Multi-thread throughput benchmark (64 matches across all cores) */
  t0 = wall_sec();
  EvalSummary mt = run_parallel_eval(n_threads, 64,
                                     COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, &dummy,
                                     COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 2026ULL);
  double multi_sec = wall_sec() - t0;
  double amort_ms = (multi_sec * 1000.0) / 64.0;
  double mpm = 64.0 / (multi_sec / 60.0);

  printf("[SPEED] Single-core: %.2f ms/match | %d-thread amortized: %.2f ms/match (%.0f matches/min!)\n",
         single_ms, n_threads, amort_ms, mpm);
  printf("[INIT ] Untrained random Soviet LNN-MoE vs Ostheer Expert AI: WR=%.1f%% VP=%+.0f K/L=%.1f/%.1f T=%.1f\n",
         mt.win_rate, mt.avg_vp_margin, mt.avg_kills, mt.avg_losses, mt.avg_tech);

  /* 3. AI-vs-AI Sanity Checks (verify Easy < Standard < Hard < Expert << ULTRA!) */
  EvalSummary e_vs_e = run_parallel_eval(n_threads, 20, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL,
                                         COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 3001ULL);
  EvalSummary s_vs_e = run_parallel_eval(n_threads, 20, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_STANDARD, NULL,
                                         COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 3002ULL);
  EvalSummary e_vs_s = run_parallel_eval(n_threads, 20, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL,
                                         COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_STANDARD, NULL, 3003ULL);
  EvalSummary e_vs_u = run_parallel_eval(n_threads, 20, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL,
                                         COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_ULTRA, NULL, 3004ULL);
  EvalSummary u_vs_e = run_parallel_eval(n_threads, 20, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_ULTRA, NULL,
                                         COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 3005ULL);
  EvalSummary u_vs_u = run_parallel_eval(n_threads, 20, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_ULTRA, NULL,
                                         COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_ULTRA, NULL, 3006ULL);
  printf("[AI-BAL] Soviet Expert   vs Ostheer Expert:   SovWR=%5.1f%% avgSec=%5.0fs K/L=%.1f/%.1f Cmd=%.1f T=%.1f\n",
         e_vs_e.win_rate, e_vs_e.avg_sec, e_vs_e.avg_kills, e_vs_e.avg_losses, e_vs_e.avg_cmd_callins, e_vs_e.avg_tech);
  printf("[AI-BAL] Soviet Standard vs Ostheer Expert:   SovWR=%5.1f%% avgSec=%5.0fs (should be << 50%%)\n",
         s_vs_e.win_rate, s_vs_e.avg_sec);
  printf("[AI-BAL] Soviet Expert   vs Ostheer Standard: SovWR=%5.1f%% avgSec=%5.0fs (should be >> 50%%)\n",
         e_vs_s.win_rate, e_vs_s.avg_sec);
  printf("[AI-BAL] Soviet Expert   vs Ostheer ULTRA:    SovWR=%5.1f%% avgSec=%5.0fs (ULTRA nightmare << 20%%!)\n",
         e_vs_u.win_rate, e_vs_u.avg_sec);
  printf("[AI-BAL] Soviet ULTRA    vs Ostheer Expert:   SovWR=%5.1f%% avgSec=%5.0fs (ULTRA nightmare >> 80%%!)\n",
         u_vs_e.win_rate, u_vs_e.avg_sec);
  printf("[AI-BAL] Soviet ULTRA    vs Ostheer ULTRA:    SovWR=%5.1f%% avgSec=%5.0fs K/L=%.1f/%.1f Cmd=%.1f\n",
         u_vs_u.win_rate, u_vs_u.avg_sec, u_vs_u.avg_kills, u_vs_u.avg_losses, u_vs_u.avg_cmd_callins);
  fflush(stdout);
}

/* ============================================================================
   Stratified Full-Factorial Blind Evaluation Suite (Astra Ch. 15 P0-4 / Ch. 16.2)
   5 maps x 2 spawns x 2 slots x 4 AI personalities x (4 periods or 1 fixed) x reps
   Default reps=12 -> 3,840 balanced games/faction in ~9s on 24 threads!
   ============================================================================ */
typedef struct {
  int faction;
  int opp_diff;
  const Coh2LnnMoeModel *model;
  int n_periods;
  int fixed_period; /* 0 = full {1,2,3,4}, 1..4 = pinned */
  int reps;
  int total_games;
  uint64_t base_seed;
  SimResult *results;
  int *m_map;
  int *m_spawn;
  int *m_slot;
  int *m_pers;
  int *m_per;
  uint64_t *m_seed;
  int max_ticks;
  volatile LONG next_game;
  volatile LONG completed;
} BlindEvalJob;

static DWORD WINAPI blind_eval_worker(LPVOID arg) {
  BlindEvalJob *bj = (BlindEvalJob *)arg;
  int opp_fac = 1 - bj->faction;
  for (;;) {
    LONG g = InterlockedIncrement(&bj->next_game) - 1;
    if (g >= bj->total_games) break;
    int idx = (int)g;
    int cell = idx / bj->reps;
    int per_i = cell % bj->n_periods; cell /= bj->n_periods;
    int pers  = cell % 4;             cell /= 4;
    int slot  = cell % 2;             cell /= 2;
    int spawn = cell % 2;             cell /= 2;
    int map_i = cell % g_num_maps;
    int per = (bj->fixed_period > 0) ? bj->fixed_period : (per_i + 1);
    uint64_t mseed = srng_mix64(bj->base_seed ^ srng_mix64((uint64_t)(idx + 1)));

    bj->m_map[idx] = map_i;
    bj->m_spawn[idx] = spawn;
    bj->m_slot[idx] = slot;
    bj->m_pers[idx] = pers;
    bj->m_per[idx] = per;
    bj->m_seed[idx] = mseed;

    bool swap_spawns = (slot == 0) ? (spawn != 0) : (spawn == 0);
    if (slot == 0) {
      bj->results[idx] = sim_run_match_stratified(
          &g_maps[map_i],
          bj->faction, CTRL_LNN_MOE, 0, bj->model,
          opp_fac, CTRL_BUILTIN_AI, bj->opp_diff, NULL,
          mseed, swap_spawns, pers, per, 1.0f, bj->max_ticks);
    } else {
      bj->results[idx] = sim_run_match_stratified(
          &g_maps[map_i],
          opp_fac, CTRL_BUILTIN_AI, bj->opp_diff, NULL,
          bj->faction, CTRL_LNN_MOE, 0, bj->model,
          mseed, swap_spawns, pers, per, 1.0f, bj->max_ticks);
    }
    InterlockedIncrement(&bj->completed);
  }
  return 0;
}

static void wilson_ci95(int k, int n, double *lo_pct, double *hi_pct) {
  if (n <= 0) { *lo_pct = *hi_pct = 0.0; return; }
  double z = 1.959963984540054;
  double p = (double)k / (double)n;
  double z2 = z * z;
  double denom = 1.0 + z2 / (double)n;
  double center = (p + z2 / (2.0 * (double)n)) / denom;
  double half = (z * sqrt((p * (1.0 - p) + z2 / (4.0 * (double)n)) / (double)n)) / denom;
  *lo_pct = 100.0 * fmax(0.0, center - half);
  *hi_pct = 100.0 * fmin(1.0, center + half);
}

static double moe_effective_experts(const uint64_t *hits, int n_exp) {
  double tot = 0.0;
  for (int e = 0; e < n_exp; ++e) tot += (double)hits[e];
  if (tot <= 0.0) return 0.0;
  double ent = 0.0;
  for (int e = 0; e < n_exp; ++e) {
    double p = (double)hits[e] / tot;
    if (p > 1e-12) ent -= p * log(p);
  }
  return exp(ent);
}

static void run_blind_stratified_eval(int n_threads, int faction, int opp_diff,
                                      const Coh2LnnMoeModel *model, const char *ckpt_path,
                                      int reps, int fixed_period, uint64_t base_seed,
                                      const char *csv_out_path, bool append_csv_file) {
  const char *fac_name = (faction == COH2_FAC_SOVIET) ? "SOVIET" : "OSTHEER";
  int n_per = (fixed_period > 0) ? 1 : 4;
  int total_games = g_num_maps * 2 * 2 * 4 * n_per * reps;
  double t0 = wall_sec();

  BlindEvalJob bj;
  memset(&bj, 0, sizeof(bj));
  bj.faction = faction;
  bj.opp_diff = opp_diff;
  bj.model = model;
  bj.n_periods = n_per;
  bj.fixed_period = fixed_period;
  bj.reps = reps;
  bj.total_games = total_games;
  bj.base_seed = base_seed;
  bj.max_ticks = g_eval_max_ticks;
  bj.results = (SimResult *)calloc((size_t)total_games, sizeof(SimResult));
  bj.m_map   = (int *)calloc((size_t)total_games, sizeof(int));
  bj.m_spawn = (int *)calloc((size_t)total_games, sizeof(int));
  bj.m_slot  = (int *)calloc((size_t)total_games, sizeof(int));
  bj.m_pers  = (int *)calloc((size_t)total_games, sizeof(int));
  bj.m_per   = (int *)calloc((size_t)total_games, sizeof(int));
  bj.m_seed  = (uint64_t *)calloc((size_t)total_games, sizeof(uint64_t));
  if (!bj.results || !bj.m_map || !bj.m_spawn || !bj.m_slot || !bj.m_pers || !bj.m_per || !bj.m_seed) {
    fprintf(stderr, "[FATAL] OOM allocating BlindEvalJob buffers (total_games=%d)\n", total_games);
    exit(2);
  }

  int nt = n_threads < total_games ? n_threads : total_games;
  if (nt < 1) nt = 1;
  run_win32_threads_checked(nt, blind_eval_worker, &bj, "run_blind_stratified_eval");
  if ((int)bj.completed != total_games) {
    fprintf(stderr, "[FATAL] BlindEvalJob completed=%ld != expected=%d\n", (long)bj.completed, total_games);
    exit(2);
  }
  double elapsed = wall_sec() - t0;

  FILE *cf = NULL;
  if (csv_out_path && csv_out_path[0]) {
    cf = fopen(csv_out_path, append_csv_file ? "a" : "w");
    if (!cf) {
      fprintf(stderr, "[FATAL] Failed to open blind-eval CSV output: %s\n", csv_out_path);
      exit(2);
    }
    if (!append_csv_file) {
      fprintf(cf, "match_idx,seed,faction,diff,home_fuel_bias,map_id,spawn,slot,ai_pers,mic_period,"
                  "model_win,model_loss,draw,truncated,end_reason,sim_sec,vp_model,vp_ai,"
                  "kills,losses,veh_kills,med_tanks,at_guns,phase_reached,bldg_reached,"
                  "phase2_sec,phase3_sec,bldg1_sec,bldg2_sec,bldg3_sec,bldg4_sec,"
                  "first_at_sec,first_mt_sec,fuel_earned,upg_heal,upg_snare,ai_double_hmg,moe_bal\n");
    }
  }

  int w = 0, l = 0, d = 0, tr = 0;
  int map_w[MAX_MAPS] = {0}, map_n[MAX_MAPS] = {0};
  double map_vp[MAX_MAPS] = {0};
  int sp_w[2] = {0}, sp_n[2] = {0}, sl_w[2] = {0}, sl_n[2] = {0};
  int pers_w[4] = {0}, pers_n[4] = {0}, per_w[5] = {0}, per_n[5] = {0};
  int dhmg_w[2] = {0}, dhmg_n[2] = {0};
  double vp_sum = 0.0, sec_sum = 0.0, k_sum = 0.0, lo_sum = 0.0, vk_sum = 0.0, mt_sum = 0.0, at_sum = 0.0, f_sum = 0.0;
  int uh_cnt = 0, us_cnt = 0;
  int ph_cnt[COH2_NUM_BLDGS] = {0}, bl_cnt[COH2_NUM_BLDGS] = {0};
  double ph_sec[COH2_NUM_BLDGS] = {0}, bl_sec[COH2_NUM_BLDGS] = {0};
  int at1_cnt = 0, mt1_cnt = 0;
  double at1_sec = 0.0, mt1_sec = 0.0;
  uint64_t mac_hits[MAC_EXPERTS] = {0}, mic_hits[MIC_EXPERTS] = {0};

  for (int i = 0; i < total_games; ++i) {
    const SimResult *r = &bj.results[i];
    int ms = bj.m_slot[i];
    int es = 1 - ms;
    bool is_tr = (r->end_reason == SIM_END_TRUNCATED);
    bool is_w  = (!is_tr && r->winner == ms);
    bool is_l  = (!is_tr && r->winner == es);
    bool is_d  = (!is_tr && r->winner < 0);
    if (is_tr) tr++; else if (is_w) w++; else if (is_l) l++; else d++;

    double vpm = (double)(r->vp[ms] - r->vp[es]);
    vp_sum += vpm; sec_sum += (double)r->sim_sec;
    k_sum += (double)r->squads_killed[ms]; lo_sum += (double)r->squads_lost[ms];
    vk_sum += (double)r->vehicles_killed[ms]; mt_sum += (double)r->med_tanks_built[ms];
    at_sum += (double)r->at_guns_built[ms]; f_sum += (double)r->fuel_earned[ms];
    if (r->upg_heal[ms]) uh_cnt++;
    if (r->upg_snare[ms]) us_cnt++;

    int mi = bj.m_map[i], sp = bj.m_spawn[i], ps = bj.m_pers[i], pr = bj.m_per[i];
    map_n[mi]++; map_vp[mi] += vpm; if (is_w) map_w[mi]++;
    sp_n[sp]++; if (is_w) sp_w[sp]++;
    sl_n[ms]++; if (is_w) sl_w[ms]++;
    pers_n[ps]++; if (is_w) pers_w[ps]++;
    if (pr >= 1 && pr <= 4) { per_n[pr]++; if (is_w) per_w[pr]++; }
    int dh = (r->early_hmg_built[es] >= 2) ? 1 : 0;
    dhmg_n[dh]++; if (is_w) dhmg_w[dh]++;

    for (int t = 1; t < COH2_NUM_BLDGS; ++t) {
      if (r->phase_done_sec[ms][t] >= 0.0f) { ph_cnt[t]++; ph_sec[t] += (double)r->phase_done_sec[ms][t]; }
      if (r->bldg_done_sec[ms][t]  >= 0.0f) { bl_cnt[t]++; bl_sec[t] += (double)r->bldg_done_sec[ms][t]; }
    }
    if (r->first_at_sec[ms] >= 0.0f) { at1_cnt++; at1_sec += (double)r->first_at_sec[ms]; }
    if (r->first_med_tank_sec[ms] >= 0.0f) { mt1_cnt++; mt1_sec += (double)r->first_med_tank_sec[ms]; }
    for (int e = 0; e < MAC_EXPERTS; ++e) mac_hits[e] += r->mac_hits[ms][e];
    for (int e = 0; e < MIC_EXPERTS; ++e) mic_hits[e] += r->mic_hits[ms][e];

    if (cf) {
      fprintf(cf, "%d,%llu,%s,%s,%.2f,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.1f,%.1f,%.1f,%d,%d,%d,%d,%d,%d,%d,"
                  "%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%.4f\n",
              i, (unsigned long long)bj.m_seed[i], fac_name, COH2_AI_DIFFS[opp_diff].name, g_sim_home_fuel_bias,
              g_maps[mi].map_id, sp, ms, ps, pr,
              is_w ? 1 : 0, is_l ? 1 : 0, is_d ? 1 : 0, is_tr ? 1 : 0, r->end_reason, r->sim_sec,
              r->vp[ms], r->vp[es], r->squads_killed[ms], r->squads_lost[ms], r->vehicles_killed[ms],
              r->med_tanks_built[ms], r->at_guns_built[ms], r->phase_reached[ms], r->bldg_reached[ms],
              r->phase_done_sec[ms][2], r->phase_done_sec[ms][3],
              r->bldg_done_sec[ms][1], r->bldg_done_sec[ms][2], r->bldg_done_sec[ms][3], r->bldg_done_sec[ms][4],
              r->first_at_sec[ms], r->first_med_tank_sec[ms], r->fuel_earned[ms],
              r->upg_heal[ms], r->upg_snare[ms], dh, r->moe_balance[ms]);
    }
  }
  if (cf) fclose(cf);

  double wr = 100.0 * (double)w / (double)total_games;
  double ci_lo = 0.0, ci_hi = 0.0;
  wilson_ci95(w, total_games, &ci_lo, &ci_hi);
  double inv = 1.0 / (double)total_games;

  printf("\n================================================================================\n");
  printf("[BLIND-EVAL] %s (gen=%d, ckpt=%s) vs %s AI | N=%d (reps=%d, period=%s, homeFuel=%.2f, seed=0x%llX)\n",
         fac_name, model->generation, ckpt_path, COH2_AI_DIFFS[opp_diff].name,
         total_games, reps, fixed_period > 0 ? "FIXED" : "ALL_4", g_sim_home_fuel_bias, (unsigned long long)base_seed);
  printf("================================================================================\n");
  printf("  OVERALL : WR=%6.2f%% [95%% Wilson: %.2f%%..%.2f%%] | W/L/D=%d/%d/%d Trunc=%d | VP=%+6.1f | Sec=%.0fs (%.2fs wall, %.2fms/m)\n",
         wr, ci_lo, ci_hi, w, l, d, tr, vp_sum * inv, sec_sum * inv, elapsed, elapsed * 1000.0 * inv);
  printf("  COMBAT  : K/L=%.2f/%.2f | VK=%.2f | MT=%.2f | AT=%.2f | Fuel=%.0f | UpgHeal=%.1f%% UpgSnare=%.1f%%\n",
         k_sum * inv, lo_sum * inv, vk_sum * inv, mt_sum * inv, at_sum * inv, f_sum * inv,
         100.0 * (double)uh_cnt * inv, 100.0 * (double)us_cnt * inv);
  double worst_map = 100.0;
  printf("  PER-MAP : ");
  for (int mi = 0; mi < g_num_maps; ++mi) {
    double mw = map_n[mi] > 0 ? (100.0 * (double)map_w[mi] / (double)map_n[mi]) : 0.0;
    if (mw < worst_map) worst_map = mw;
    printf("%s=%.1f%%(%+.0f) ", g_maps[mi].map_id, mw, map_n[mi] > 0 ? map_vp[mi] / (double)map_n[mi] : 0.0);
  }
  printf("| WORST=%.2f%%\n", worst_map);
  double sp0 = sp_n[0] ? 100.0 * sp_w[0] / sp_n[0] : 0.0, sp1 = sp_n[1] ? 100.0 * sp_w[1] / sp_n[1] : 0.0;
  double sl0 = sl_n[0] ? 100.0 * sl_w[0] / sl_n[0] : 0.0, sl1 = sl_n[1] ? 100.0 * sl_w[1] / sl_n[1] : 0.0;
  printf("  SYMMETRY: Spawn0=%.2f%% Spawn1=%.2f%% (gap=%.2fpp) | Slot0=%.2f%% Slot1=%.2f%% (gap=%.2fpp)\n",
         sp0, sp1, fabs(sp0 - sp1), sl0, sl1, fabs(sl0 - sl1));
  printf("  AI-PERS : P0=%.1f%%(%d) P1=%.1f%%(%d) P2=%.1f%%(%d) P3=%.1f%%(%d) | DoubleHMG<=300s: NO=%.1f%%(%d) YES=%.1f%%(%d)\n",
         pers_n[0] ? 100.0 * pers_w[0] / pers_n[0] : 0.0, pers_n[0],
         pers_n[1] ? 100.0 * pers_w[1] / pers_n[1] : 0.0, pers_n[1],
         pers_n[2] ? 100.0 * pers_w[2] / pers_n[2] : 0.0, pers_n[2],
         pers_n[3] ? 100.0 * pers_w[3] / pers_n[3] : 0.0, pers_n[3],
         dhmg_n[0] ? 100.0 * dhmg_w[0] / dhmg_n[0] : 0.0, dhmg_n[0],
         dhmg_n[1] ? 100.0 * dhmg_w[1] / dhmg_n[1] : 0.0, dhmg_n[1]);
  printf("  PERIODS : ");
  for (int pr = 1; pr <= 4; ++pr) {
    if (per_n[pr] > 0) printf("%.1fs=%.1f%%(%d) ", pr * 0.5, 100.0 * per_w[pr] / per_n[pr], per_n[pr]);
  }
  printf("\n");
  printf("  TECH    : Ph2=%.1f%%(%.0fs) Ph3=%.1f%%(%.0fs) | T1=%.1f%%(%.0fs) T2=%.1f%%(%.0fs) T3=%.1f%%(%.0fs) T4=%.1f%%(%.0fs) | 1stAT=%.1f%%(%.0fs) 1stMT=%.1f%%(%.0fs)\n",
         100.0 * ph_cnt[2] * inv, ph_cnt[2] ? ph_sec[2] / ph_cnt[2] : -1.0,
         100.0 * ph_cnt[3] * inv, ph_cnt[3] ? ph_sec[3] / ph_cnt[3] : -1.0,
         100.0 * bl_cnt[1] * inv, bl_cnt[1] ? bl_sec[1] / bl_cnt[1] : -1.0,
         100.0 * bl_cnt[2] * inv, bl_cnt[2] ? bl_sec[2] / bl_cnt[2] : -1.0,
         100.0 * bl_cnt[3] * inv, bl_cnt[3] ? bl_sec[3] / bl_cnt[3] : -1.0,
         100.0 * bl_cnt[4] * inv, bl_cnt[4] ? bl_sec[4] / bl_cnt[4] : -1.0,
         100.0 * at1_cnt * inv, at1_cnt ? at1_sec / at1_cnt : -1.0,
         100.0 * mt1_cnt * inv, mt1_cnt ? mt1_sec / mt1_cnt : -1.0);
  double mac_neff = moe_effective_experts(mac_hits, MAC_EXPERTS);
  double mic_neff = moe_effective_experts(mic_hits, MIC_EXPERTS);
  double mac_tot = 0.0, mic_tot = 0.0;
  for (int e = 0; e < MAC_EXPERTS; ++e) mac_tot += (double)mac_hits[e];
  for (int e = 0; e < MIC_EXPERTS; ++e) mic_tot += (double)mic_hits[e];
  printf("  MOE-MAC (Neff=%.2f): ", mac_neff);
  for (int e = 0; e < MAC_EXPERTS; ++e) printf("E%d=%.1f%% ", e, mac_tot > 0 ? 100.0 * mac_hits[e] / mac_tot : 0.0);
  printf("\n  MOE-MIC (Neff=%.2f): ", mic_neff);
  for (int e = 0; e < MIC_EXPERTS; ++e) printf("E%d=%.1f%% ", e, mic_tot > 0 ? 100.0 * mic_hits[e] / mic_tot : 0.0);
  printf("\n");
  fflush(stdout);

  free(bj.results); free(bj.m_map); free(bj.m_spawn); free(bj.m_slot);
  free(bj.m_pers); free(bj.m_per); free(bj.m_seed);
}

/* Empirical ES Gradient Cosine Similarity Diagnostic (Astra P1-5: measure real cos(g1, g2) across pop & blocks!) */
static void compute_es_grad_vec(const Coh2LnnMoeModel *model, int n_threads, int pop_pairs, int mpc,
                                int opp_diff, int block_mode, float sigma, uint64_t gseed, float *grad_out) {
  EsJob *job = (EsJob *)calloc(1, sizeof(EsJob));
  if (!job) { fprintf(stderr, "[FATAL] OOM allocating EsJob\n"); exit(2); }
  job->faction = model->faction;
  job->opp_ctrl = CTRL_BUILTIN_AI;
  job->opp_diff = opp_diff;
  job->base_model = model;
  job->expert_ramp = 1.0f;
  int mac_cfc_end = MAC_WF + MAC_BF + MAC_WG + MAC_BG;
  int mac_ex0 = mac_cfc_end + MAC_RW + MAC_RB;
  int mic_cfc_end = MAC_PARAMS + MIC_WF + MIC_BF + MIC_WG + MIC_BG;
  int mic_ex0 = mic_cfc_end + MIC_RW + MIC_RB;
  if (block_mode == 0)       { job->p_start = 0; job->p_end = mac_cfc_end; }
  else if (block_mode == 10) { job->p_start = MAC_PARAMS; job->p_end = mic_cfc_end; }
  else if (block_mode == 20) { job->p_start = COH2_BASE_PARAMS; job->p_end = COH2_LNN_MOE_PARAMS; }
  else                       { job->p_start = 0; job->p_end = COH2_LNN_MOE_PARAMS; }
  (void)mac_ex0; (void)mic_ex0;
  job->pop_pairs = pop_pairs;
  job->matches_per_cand = mpc;
  job->sigma = sigma;
  job->gen_seed = gseed;
  SimRng r = { srng_mix64(gseed ^ 0x7777777712345678ULL) };
  for (int p = 0; p < pop_pairs; ++p) job->pair_seeds[p] = srng_next(&r);
  int nt = n_threads < (pop_pairs * 2) ? n_threads : (pop_pairs * 2);
  if (nt < 1) nt = 1;
  run_win32_threads_checked(nt, es_worker_proc, job, "compute_es_grad_vec");

  float diff[MAX_POP];
  double d_sq = 0.0;
  for (int p = 0; p < pop_pairs; ++p) {
    float dp = job->fit[2 * p] - job->fit[2 * p + 1];
    diff[p] = dp;
    d_sq += (double)dp * (double)dp;
  }
  float d_rms = sqrtf((float)(d_sq / (double)(pop_pairs > 0 ? pop_pairs : 1)) + 1e-6f);
  for (int p = 0; p < pop_pairs; ++p) diff[p] = coh2_clampf(diff[p] / d_rms, -2.5f, 2.5f) * 0.5f;

  memset(grad_out, 0, sizeof(float) * COH2_LNN_MOE_PARAMS);
  float norm = 1.0f / ((float)pop_pairs * sigma);
  for (int i = job->p_start; i < job->p_end; ++i) {
    float g = 0.0f;
    for (int p = 0; p < pop_pairs; ++p) g += diff[p] * noise_at(job->pair_seeds[p], i);
    grad_out[i] = g * norm;
  }
  free(job);
}

static void run_es_snr_diagnostic(int n_threads, const Coh2LnnMoeModel *model, int opp_diff, float sigma, uint64_t seed) {
  const char *fac = (model->faction == COH2_FAC_SOVIET) ? "SOVIET" : "OSTHEER";
  static const int pops[3] = { 48, 96, 192 };
  static const int blks[4] = { 20, 0, 10, -1 };
  static const char *bnames[4] = { "PT_SCORER(1489)", "MacCfC(14976)", "MicCfC(8184)", "FULL(97961)" };
  float *g1 = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);
  float *g2 = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);
  printf("\n[ES-SNR] %s vs %s AI (sigma=%.4f, mpc=5): Independent Gradient Cosine cos(g1, g2)\n",
         fac, COH2_AI_DIFFS[opp_diff].name, sigma);
  for (int bi = 0; bi < 4; ++bi) {
    printf("  Block %-16s: ", bnames[bi]);
    for (int pi = 0; pi < 3; ++pi) {
      int pp = pops[pi] / 2;
      compute_es_grad_vec(model, n_threads, pp, 5, opp_diff, blks[bi], sigma, srng_mix64(seed + (uint64_t)(bi * 100 + pi * 10 + 1)), g1);
      compute_es_grad_vec(model, n_threads, pp, 5, opp_diff, blks[bi], sigma, srng_mix64(seed + (uint64_t)(bi * 100 + pi * 10 + 2)), g2);
      double dot = 0.0, n1 = 0.0, n2 = 0.0;
      for (int i = 0; i < COH2_LNN_MOE_PARAMS; ++i) {
        dot += (double)g1[i] * (double)g2[i];
        n1 += (double)g1[i] * (double)g1[i];
        n2 += (double)g2[i] * (double)g2[i];
      }
      double cos_s = (n1 > 1e-12 && n2 > 1e-12) ? (dot / sqrt(n1 * n2)) : 0.0;
      printf("pop=%3d cos=%+.4f  ", pops[pi], cos_s);
    }
    printf("\n");
    fflush(stdout);
  }
  free(g1); free(g2);
}

int main(int argc, char **argv) {
  const char *maps_dir = "coh2_sim_lab\\maps";
  const char *ckpt_dir = "coh2_sim_lab\\checkpoints";
  const char *mode = "both"; /* benchmark | test-grad | soviet | german | both | selfplay | eval | blind-eval | es-snr | trace */
  const char *algo = "es";   /* es | ppo */
  const char *max_tier_str = "easy"; /* easy | standard | hard | expert | ultra | selfplay */
  const char *ckpt_sov_ovr = NULL;
  const char *ckpt_ger_ovr = NULL;
  const char *blind_faction = "both";
  const char *csv_out_path = NULL;
  int blind_reps = 12;
  int blind_period = 0;
  int trace_diff = AI_DIFF_EXPERT;
  int trace_map = 0;
  int start_stage_ovr = -1;
  uint64_t init_seed = 0x2026120901ULL;
  int pop = 48;              /* total candidates (24 antithetic pairs) */
  int max_gens = 120;
  int min_tier_gens = 20;    /* minimum polish generations on each tier before promoting */
  int sp_rounds = 10;
  int sp_gens = 30;
  int ppo_batch = 48;
  int ppo_epochs = 4;
  int bc_epochs = 0;
  float ppo_lr = 0.0005f;
  float ppo_temp = 0.85f;
  float ppo_ultra_mix = 0.0f;
  float ppo_aux = 0.012f;
  float target_wr = 80.0f;
  float lr = 0.025f;
  float sigma = 0.045f;
  bool resume = true;

  SYSTEM_INFO si;
  GetSystemInfo(&si);
  int n_threads = (int)si.dwNumberOfProcessors;
  if (n_threads > 24) n_threads = 24;
  if (n_threads < 1) n_threads = 1;

  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--maps-dir") && i + 1 < argc) maps_dir = argv[++i];
    else if (!strcmp(argv[i], "--ckpt-dir") && i + 1 < argc) ckpt_dir = argv[++i];
    else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
    else if (!strcmp(argv[i], "--algo") && i + 1 < argc) algo = argv[++i];
    else if (!strcmp(argv[i], "--max-tier") && i + 1 < argc) max_tier_str = argv[++i];
    else if (!strcmp(argv[i], "--min-tier-gens") && i + 1 < argc) min_tier_gens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pop") && i + 1 < argc) pop = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--max-gens") && i + 1 < argc) max_gens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--sp-rounds") && i + 1 < argc) sp_rounds = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--sp-gens") && i + 1 < argc) sp_gens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-batch") && i + 1 < argc) ppo_batch = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-epochs") && i + 1 < argc) ppo_epochs = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--bc-epochs") && i + 1 < argc) bc_epochs = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-lr") && i + 1 < argc) ppo_lr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-temp") && i + 1 < argc) ppo_temp = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-ultra-mix") && i + 1 < argc) ppo_ultra_mix = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-aux") && i + 1 < argc) ppo_aux = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--target") && i + 1 < argc) target_wr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--sigma") && i + 1 < argc) sigma = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ckpt-sov") && i + 1 < argc) ckpt_sov_ovr = argv[++i];
    else if (!strcmp(argv[i], "--ckpt-ger") && i + 1 < argc) ckpt_ger_ovr = argv[++i];
    else if (!strcmp(argv[i], "--diff") && i + 1 < argc) trace_diff = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--map") && i + 1 < argc) trace_map = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--start-stage") && i + 1 < argc) start_stage_ovr = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
      const char *sarg = argv[++i];
      char *endp = NULL;
      init_seed = (uint64_t)strtoull(sarg, &endp, 0);
      if (!endp || *endp != '\0') {
        fprintf(stderr, "ERROR: Invalid --seed '%s' (accepts decimal or 0x hex)\n", sarg);
        return 1;
      }
    }
    else if (!strcmp(argv[i], "--home-fuel-bias") && i + 1 < argc) g_sim_home_fuel_bias = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--blind-faction") && i + 1 < argc) blind_faction = argv[++i];
    else if (!strcmp(argv[i], "--blind-reps") && i + 1 < argc) blind_reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--blind-period") && i + 1 < argc) blind_period = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--csv-out") && i + 1 < argc) csv_out_path = argv[++i];
    else if (!strcmp(argv[i], "--run-id") && i + 1 < argc) snprintf(g_run_id, sizeof(g_run_id), "%s", argv[++i]);
    else if (!strcmp(argv[i], "--scorer-only")) g_scorer_only = true;
    else if (!strcmp(argv[i], "--freeze-mic")) g_freeze_mic = true;
    else if (!strcmp(argv[i], "--freeze-mic-cfc")) g_freeze_mic_cfc = true;
    else if (!strcmp(argv[i], "--freeze-mac")) g_freeze_mac = true;
    else if (!strcmp(argv[i], "--freeze-mac-cfc")) g_freeze_mac_cfc = true;
    else if (!strcmp(argv[i], "--exp-ramp") && i + 1 < argc) g_exp_bridge_ramp = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--sp-lambda") && i + 1 < argc) g_sp_lambda = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) g_ppo_warmup = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-ent") && i + 1 < argc) g_ppo_ent_ovr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-l2") && i + 1 < argc) g_ppo_l2_ovr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--mix-prev") && i + 1 < argc) g_ppo_mix_prev_ovr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-temp-lo") && i + 1 < argc) g_ppo_temp_lo_ovr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-t-mac-start") && i + 1 < argc) g_ppo_t_mac_s = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-t-mac-end") && i + 1 < argc) g_ppo_t_mac_e = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-t-mic-start") && i + 1 < argc) g_ppo_t_mic_s = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-t-mic-end") && i + 1 < argc) g_ppo_t_mic_e = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-t-pt-start") && i + 1 < argc) g_ppo_t_pt_s = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-t-pt-end") && i + 1 < argc) g_ppo_t_pt_e = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-t-gate-start") && i + 1 < argc) g_ppo_t_gt_s = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-t-gate-end") && i + 1 < argc) g_ppo_t_gt_e = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-temp-decay-iters") && i + 1 < argc) g_ppo_temp_decay_iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ppo-lr-mac-mult") && i + 1 < argc) g_ppo_lr_mac_mult = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--rhine-weight") && i + 1 < argc) g_ppo_rhine_weight = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--eval-max-sec") && i + 1 < argc) {
      int tks = (int)roundf((float)atof(argv[++i]) / SIM_DT);
      if (tks >= 200) g_eval_max_ticks = tks;
    }
    else if (!strcmp(argv[i], "--fresh")) resume = false;
  }
  if (!strcmp(g_run_id, "run_default")) {
    snprintf(g_run_id, sizeof(g_run_id), "%s_%s_%lld", algo, mode, (long long)time(NULL));
  }
  g_eval_seed_base = init_seed;
  g_log_lr = !strcmp(algo, "ppo") ? ppo_lr : lr;
  int max_tier = 0;
  bool allow_selfplay = false;
  if (!strcmp(max_tier_str, "easy")) max_tier = AI_DIFF_EASY;
  else if (!strcmp(max_tier_str, "standard")) max_tier = AI_DIFF_STANDARD;
  else if (!strcmp(max_tier_str, "hard")) max_tier = AI_DIFF_HARD;
  else if (!strcmp(max_tier_str, "expert")) max_tier = AI_DIFF_EXPERT;
  else if (!strcmp(max_tier_str, "ultra")) max_tier = AI_DIFF_ULTRA;
  else if (!strcmp(max_tier_str, "selfplay")) { max_tier = AI_DIFF_ULTRA; allow_selfplay = true; }
  if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
  int pop_pairs = pop / 2;
  if (pop_pairs < 4) pop_pairs = 4;
  if (pop_pairs > MAX_POP) pop_pairs = MAX_POP;

  if (!strcmp(mode, "test-grad")) {
    return ppo_verify_gradients() ? 0 : 1;
  }

  CreateDirectoryA(ckpt_dir, NULL);
  if (load_maps_from_dir(maps_dir) <= 0) {
    fprintf(stderr, "ERROR: No .coh2map files found in %s\n", maps_dir);
    return 1;
  }

  if (!strcmp(mode, "benchmark")) {
    run_benchmark(n_threads);
    return 0;
  }

  if (!strcmp(mode, "test-ppo-replay")) {
    return ppo_verify_unchanged_replay(g_maps, g_num_maps) ? 0 : 1;
  }

  char sov_path[512], ger_path[512], csv_path[512];
  snprintf(sov_path, sizeof(sov_path), "%s", ckpt_sov_ovr ? ckpt_sov_ovr : "");
  if (!sov_path[0]) snprintf(sov_path, sizeof(sov_path), "%s\\soviet_lnn_moe.bin", ckpt_dir);
  snprintf(ger_path, sizeof(ger_path), "%s", ckpt_ger_ovr ? ckpt_ger_ovr : "");
  if (!ger_path[0]) snprintf(ger_path, sizeof(ger_path), "%s\\ostheer_lnn_moe.bin", ckpt_dir);
  snprintf(csv_path, sizeof(csv_path), "%s\\train_metrics.csv", ckpt_dir);

  bool require_ckpts = (!strcmp(mode, "eval") || !strcmp(mode, "blind-eval") || !strcmp(mode, "es-snr") || !strcmp(mode, "trace"));
  Coh2LnnMoeModel *sov = (Coh2LnnMoeModel *)calloc(1, sizeof(Coh2LnnMoeModel));
  Coh2LnnMoeModel *ger = (Coh2LnnMoeModel *)calloc(1, sizeof(Coh2LnnMoeModel));
  if (resume && coh2_model_load(sov_path, sov)) {
    if (sov->faction != COH2_FAC_SOVIET) {
      fprintf(stderr, "ERROR: Checkpoint %s has faction=%d, expected SOVIET(%d)!\n", sov_path, sov->faction, COH2_FAC_SOVIET);
      free(sov); free(ger); return 1;
    }
    printf("[resume] Loaded SOVIET  model: gen=%d stage=%d bestExpertWR=%.1f%% (%s)\n",
           sov->generation, sov->stage, sov->best_vs_expert_wr, sov_path);
  } else if (require_ckpts) {
    fprintf(stderr, "ERROR: Failed to load SOVIET checkpoint %s in %s mode (refusing silent random init)!\n", sov_path, mode);
    free(sov); free(ger); return 1;
  } else {
    coh2_model_init(sov, COH2_FAC_SOVIET, init_seed);
  }
  if (resume && coh2_model_load(ger_path, ger)) {
    if (ger->faction != COH2_FAC_GERMAN) {
      fprintf(stderr, "ERROR: Checkpoint %s has faction=%d, expected OSTHEER(%d)!\n", ger_path, ger->faction, COH2_FAC_GERMAN);
      free(sov); free(ger); return 1;
    }
    printf("[resume] Loaded OSTHEER model: gen=%d stage=%d bestExpertWR=%.1f%% (%s)\n",
           ger->generation, ger->stage, ger->best_vs_expert_wr, ger_path);
  } else if (require_ckpts) {
    fprintf(stderr, "ERROR: Failed to load OSTHEER checkpoint %s in %s mode (refusing silent random init)!\n", ger_path, mode);
    free(sov); free(ger); return 1;
  } else {
    coh2_model_init(ger, COH2_FAC_GERMAN, init_seed ^ 0x9E3779B97F4A7C15ULL);
  }

  if (start_stage_ovr >= 0 && start_stage_ovr < COH2_NUM_AI_DIFFS) {
    if (!strcmp(mode, "soviet") || !strcmp(mode, "both")) sov->stage = start_stage_ovr;
    if (!strcmp(mode, "german") || !strcmp(mode, "both")) ger->stage = start_stage_ovr;
  }

  if (!strcmp(mode, "blind-eval")) {
    if (trace_diff < 0) trace_diff = 0;
    if (trace_diff >= COH2_NUM_AI_DIFFS) trace_diff = COH2_NUM_AI_DIFFS - 1;
    if (blind_reps < 1) blind_reps = 1;
    bool do_sov = (!strcmp(blind_faction, "soviet") || !strcmp(blind_faction, "both"));
    bool do_ger = (!strcmp(blind_faction, "german") || !strcmp(blind_faction, "both"));
    if (do_sov) {
      run_blind_stratified_eval(n_threads, COH2_FAC_SOVIET, trace_diff, sov, sov_path,
                                blind_reps, blind_period, init_seed, csv_out_path, false);
    }
    if (do_ger) {
      run_blind_stratified_eval(n_threads, COH2_FAC_GERMAN, trace_diff, ger, ger_path,
                                blind_reps, blind_period, init_seed ^ 0x5A5A5A5A5A5A5A5AULL,
                                csv_out_path, do_sov);
    }
    free(sov); free(ger);
    return 0;
  }

  if (!strcmp(mode, "es-snr")) {
    if (trace_diff < 0) trace_diff = 0;
    if (trace_diff >= COH2_NUM_AI_DIFFS) trace_diff = COH2_NUM_AI_DIFFS - 1;
    bool do_sov = (!strcmp(blind_faction, "soviet") || !strcmp(blind_faction, "both"));
    bool do_ger = (!strcmp(blind_faction, "german") || !strcmp(blind_faction, "both"));
    if (do_sov) run_es_snr_diagnostic(n_threads, sov, trace_diff, sigma, init_seed);
    if (do_ger) run_es_snr_diagnostic(n_threads, ger, trace_diff, sigma, init_seed ^ 0x13579BDFULL);
    free(sov); free(ger);
    return 0;
  }

  if (!strcmp(mode, "trace")) {
    if (trace_diff < 0) trace_diff = 0;
    if (trace_diff >= COH2_NUM_AI_DIFFS) trace_diff = COH2_NUM_AI_DIFFS - 1;
    if (trace_map < 0 || trace_map >= g_num_maps) trace_map = 0;
    run_match_trace(&g_maps[trace_map], sov, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, NULL, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, trace_diff, init_seed);
    run_match_trace(&g_maps[trace_map], ger, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, NULL, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, trace_diff, init_seed ^ 0x12345678ULL);
    run_match_trace(&g_maps[trace_map], NULL, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, trace_diff, init_seed ^ 0x99999999ULL);
    free(sov); free(ger);
    return 0;
  }

  if (!strcmp(mode, "bc") || !strcmp(mode, "bc-soviet") || !strcmp(mode, "bc-german") ||
      !strcmp(mode, "macro-bc") || !strcmp(mode, "macro-unlock")) {
    bool pres_open = (!strcmp(mode, "macro-unlock"));
    bool mac_only = (!strcmp(mode, "macro-bc") || pres_open);
    int be = (bc_epochs > 0) ? bc_epochs : (pres_open ? 35 : (mac_only ? 45 : 40));
    float bc_lr = pres_open ? 0.0025f : 0.0045f;
    if (!strcmp(mode, "bc") || !strcmp(mode, "bc-soviet") || mac_only) {
      ppo_bc_warmstart_ex(g_maps, g_num_maps, sov, n_threads, be, 24, AI_DIFF_EXPERT, bc_lr, mac_only, pres_open);
      sov->stage = AI_DIFF_EXPERT;
      coh2_model_save(sov_path, sov);
    }
    if (!strcmp(mode, "bc") || !strcmp(mode, "bc-german") || mac_only) {
      ppo_bc_warmstart_ex(g_maps, g_num_maps, ger, n_threads, be, 24, AI_DIFF_EXPERT, bc_lr, mac_only, pres_open);
      ger->stage = AI_DIFF_EXPERT;
      coh2_model_save(ger_path, ger);
    }
    for (int d = 0; d < COH2_NUM_AI_DIFFS; ++d) {
      EvalSummary s = run_parallel_eval(n_threads, 40, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                        COH2_FAC_GERMAN, CTRL_BUILTIN_AI, d, NULL, 9000ULL + d);
      EvalSummary g = run_parallel_eval(n_threads, 40, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger,
                                        COH2_FAC_SOVIET, CTRL_BUILTIN_AI, d, NULL, 9100ULL + d);
      printf("[BC-EVAL40 vs %-8s] SOV WR=%5.1f%% (VP%+4.0f VK=%.1f MT=%.1f C=%.1f T=%.1f F=%3.0f U=%2.0f%% MoE=%.3f) | GER WR=%5.1f%% (VP%+4.0f VK=%.1f MT=%.1f C=%.1f T=%.1f F=%3.0f U=%2.0f%% MoE=%.3f)\n",
             COH2_AI_DIFFS[d].name, s.win_rate, s.avg_vp_margin, s.avg_veh_kills, s.avg_med_tanks, s.avg_cmd_callins, s.avg_tech, s.avg_fuel, s.avg_upg_h * 100.0f, s.avg_moe_bal,
             g.win_rate, g.avg_vp_margin, g.avg_veh_kills, g.avg_med_tanks, g.avg_cmd_callins, g.avg_tech, g.avg_fuel, g.avg_upg_h * 100.0f, g.avg_moe_bal);
    }
    free(sov); free(ger);
    return 0;
  }

  if (!strcmp(mode, "eval")) {
    uint64_t s_off = (init_seed == 20261004ULL) ? 0ULL : (init_seed * 1315423911ULL);
    printf("[eval] seed=%llu (seed_offset=%llu)\n", (unsigned long long)init_seed, (unsigned long long)s_off);
    for (int d = 0; d < COH2_NUM_AI_DIFFS; ++d) {
      EvalSummary s = run_parallel_eval(n_threads, 40, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                        COH2_FAC_GERMAN, CTRL_BUILTIN_AI, d, NULL, (9000ULL + d) ^ s_off);
      EvalSummary g = run_parallel_eval(n_threads, 40, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger,
                                        COH2_FAC_SOVIET, CTRL_BUILTIN_AI, d, NULL, (9100ULL + d) ^ s_off);
      printf("[EVAL40 vs %-8s] SOV WR=%5.1f%% (VP%+4.0f VK=%.1f MT=%.1f C=%.1f T=%.1f F=%3.0f U=%.0f%%) | GER WR=%5.1f%% (VP%+4.0f VK=%.1f MT=%.1f C=%.1f T=%.1f F=%3.0f U=%.0f%%)\n",
             COH2_AI_DIFFS[d].name, s.win_rate, s.avg_vp_margin, s.avg_veh_kills, s.avg_med_tanks, s.avg_cmd_callins, s.avg_tech, s.avg_fuel, s.avg_upg_h * 100.0f,
             g.win_rate, g.avg_vp_margin, g.avg_veh_kills, g.avg_med_tanks, g.avg_cmd_callins, g.avg_tech, g.avg_fuel, g.avg_upg_h * 100.0f);
      printf("  natural W/L/D, truncated: SOV %d/%d/%d, %d | GER %d/%d/%d, %d\n",
             s.wins, s.losses, s.draws, s.truncated, g.wins, g.losses, g.draws, g.truncated);
    }
    /* Explicit Fast-Direct Live-Latency Stress Test: @1.5s (3 ticks) */
    EvalSummary s15h = run_parallel_eval_ex(n_threads, 40, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                            COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_HARD, NULL, 9501ULL ^ s_off, 3);
    EvalSummary s15e = run_parallel_eval_ex(n_threads, 40, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                            COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 9502ULL ^ s_off, 3);
    EvalSummary g15e = run_parallel_eval_ex(n_threads, 40, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger,
                                            COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 9503ULL ^ s_off, 3);
    printf("[EVAL40 @1.5s-SIM  ] SOV vs HARD=%5.1f%% (VP%+4.0f) | SOV vs EXPERT=%5.1f%% (VP%+4.0f) | GER vs EXPERT=%5.1f%% (VP%+4.0f)\n",
           s15h.win_rate, s15h.avg_vp_margin, s15e.win_rate, s15e.avg_vp_margin, g15e.win_rate, g15e.avg_vp_margin);
    printf("  truncated: SOV HARD=%d EXPERT=%d | GER EXPERT=%d\n", s15h.truncated, s15e.truncated, g15e.truncated);
    EvalSummary rh = run_parallel_eval_map(n_threads, 20, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                           COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_HARD, NULL, 9601ULL ^ s_off, 3, 0);
    printf("[EVAL20 RHINE-SIM  ] SOV vs HARD=%5.1f%% (VP%+4.0f MT=%.1f T=%.1f F=%3.0f Ret=%.1f VK=%.1f)\n",
           rh.win_rate, rh.avg_vp_margin, rh.avg_med_tanks, rh.avg_tech, rh.avg_fuel, rh.avg_retreats, rh.avg_veh_kills);
    printf("  natural W/L/D=%d/%d/%d, truncated=%d\n", rh.wins, rh.losses, rh.draws, rh.truncated);
    for (int mi = 0; mi < g_num_maps; ++mi) {
      EvalSummary ms = run_parallel_eval_map(n_threads, 20, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                             COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, (9701ULL + mi) ^ s_off, 0, mi);
      EvalSummary mg = run_parallel_eval_map(n_threads, 20, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger,
                                             COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, (9801ULL + mi) ^ s_off, 0, mi);
      printf("[MAP20 %-22s] SOV vs EXP=%5.1f%% (VP%+4.0f F=%3.0f T=%.1f) | GER vs EXP=%5.1f%% (VP%+4.0f F=%3.0f T=%.1f)\n",
             g_maps[mi].map_id, ms.win_rate, ms.avg_vp_margin, ms.avg_fuel, ms.avg_tech,
             mg.win_rate, mg.avg_vp_margin, mg.avg_fuel, mg.avg_tech);
      printf("  truncated: SOV=%d GER=%d\n", ms.truncated, mg.truncated);
    }
    /* Balanced 4-way slot+spawn Self-Play Eval: 20g (Side0=SOV) + 20g (Side0=GER) */
    EvalSummary sp0 = run_parallel_eval(n_threads, 20, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                        COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger, 9999ULL ^ s_off);
    EvalSummary sp1 = run_parallel_eval(n_threads, 20, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger,
                                        COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov, 9999ULL ^ s_off);
    int sp_sov_w = sp0.wins + sp1.losses;
    int sp_ger_w = sp0.losses + sp1.wins;
    int sp_draws = sp0.draws + sp1.draws;
    int sp_trunc = sp0.truncated + sp1.truncated;
    printf("[EVAL40 SELF-PLAY  ] SOVIET vs OSTHEER (4-way balanced): SovWR=%5.1f%% GerWR=%5.1f%% draws=%d truncated=%d avgSec=%.0fs\n",
           2.5f * (float)sp_sov_w, 2.5f * (float)sp_ger_w, sp_draws, sp_trunc, 0.5f * (sp0.avg_sec + sp1.avg_sec));
    free(sov); free(ger);
    return 0;
  }

  bool sov_ok = (sov->stage > max_tier);
  bool ger_ok = (ger->stage > max_tier);
  bool use_ppo = (!strcmp(algo, "ppo"));

  if (!strcmp(mode, "soviet") || !strcmp(mode, "both")) {
    if (use_ppo) {
      sov_ok = train_faction_vs_ai_ppo(sov, ckpt_dir, sov_path, csv_path, n_threads, ppo_batch, ppo_epochs,
                                       max_gens, max_tier, target_wr, ppo_lr, ppo_temp, ppo_ultra_mix, ppo_aux);
    } else if (!sov_ok) {
      sov_ok = train_faction_vs_ai(sov, ckpt_dir, sov_path, csv_path, n_threads, pop_pairs,
                                   max_gens, max_tier, min_tier_gens, target_wr, lr, sigma);
    }
  }
  if (!strcmp(mode, "german") || !strcmp(mode, "both")) {
    if (use_ppo) {
      ger_ok = train_faction_vs_ai_ppo(ger, ckpt_dir, ger_path, csv_path, n_threads, ppo_batch, ppo_epochs,
                                       max_gens, max_tier, target_wr, ppo_lr, ppo_temp, ppo_ultra_mix, ppo_aux);
    } else if (!ger_ok) {
      ger_ok = train_faction_vs_ai(ger, ckpt_dir, ger_path, csv_path, n_threads, pop_pairs,
                                   max_gens, max_tier, min_tier_gens, target_wr, lr, sigma);
    }
  }

  if (!strcmp(mode, "selfplay") || (!strcmp(mode, "both") && allow_selfplay && sov->stage >= 4 && ger->stage >= 4)) {
    if (sp_rounds > 0) {
      if (use_ppo) {
        train_selfplay_arms_race_ppo(sov, sov_path, ger, ger_path, csv_path, n_threads, ppo_batch,
                                     ppo_epochs, sp_rounds, sp_gens, 70.0f, ppo_lr * 0.6f);
      } else {
        train_selfplay_arms_race(sov, sov_path, ger, ger_path, csv_path, n_threads,
                                 pop_pairs, sp_rounds, sp_gens, 70.0f, lr, sigma);
      }
    }
  } else if (!strcmp(mode, "both")) {
    printf("\n[LADDER PAUSED AT --max-tier %s] SOVIET stage=%d | OSTHEER stage=%d\n",
           max_tier_str, sov->stage, ger->stage);
    printf("  Next tier command: --max-tier %s (resumes seamlessly from checkpoints!)\n",
           max_tier == 0 ? "standard" : (max_tier == 1 ? "hard" : (max_tier == 2 ? "expert" : (max_tier == 3 ? "ultra" : "selfplay"))));
  }

  free(sov);
  free(ger);
  return 0;
}
