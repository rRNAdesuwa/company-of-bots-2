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

#define MAX_MAPS        8
#define MAX_THREADS     32
#define MAX_POP         128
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

    float f_sum = 0.0f, w_sum = 0.0f, b_sum = 0.0f;
    int my_fac = job->faction;
    int opp_fac = 1 - my_fac;

    for (int m = 0; m < job->matches_per_cand; ++m) {
      uint64_t mseed = job->gen_seed ^ ((uint64_t)(m + 1) * 0xd6e8feb86659fd93ULL) ^ ((uint64_t)pair * 0xa5a5a5a5ULL);
      /* Cover ALL 5 real CoH2 maps uniformly every generation (each antithetic pair shares identical map+seed!) */
      int map_idx = (int)(((uint64_t)pair + (uint64_t)m) % (uint64_t)g_num_maps);
      bool swap = ((m & 1) != 0);

      int o_ctrl = job->opp_ctrl;
      int o_diff = job->opp_diff;
      const Coh2LnnMoeModel *o_mod = job->opp_model;
      if (o_ctrl == CTRL_LNN_MOE) {
        if (job->use_expert_anchor && (m % 4 == 3)) {
          o_ctrl = CTRL_BUILTIN_AI;
          o_diff = AI_DIFF_EXPERT;
          o_mod = NULL;
        } else if (job->hof_count > 0 && (m % 4 == 2)) {
          int hi = (int)(mseed % (uint64_t)job->hof_count);
          o_mod = &job->hof_pool[hi];
        }
      } else if (job->use_expert_anchor && o_diff > 0 && (m % 3 == 2)) {
        /* Anti-forgetting curriculum anchor: 1/3 matches against previous tier prevents forgetting & 0%-WR plateaus! */
        o_diff = o_diff - 1;
      }

      SimResult r = sim_run_match_ramp(&g_maps[map_idx],
                                       my_fac, CTRL_LNN_MOE, 0, cand,
                                       opp_fac, o_ctrl, o_diff, o_mod,
                                       mseed, swap, 0, job->expert_ramp);
      f_sum += r.fitness[0];
      w_sum += (r.winner == 0) ? 1.0f : 0.0f;
      b_sum += r.moe_balance[0];
      InterlockedIncrement(&job->total_matches);
    }
    job->fit[c] = f_sum / (float)job->matches_per_cand;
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
  SimResult results[64];
  volatile LONG next_game;
} EvalJob;

static DWORD WINAPI eval_worker_proc(LPVOID arg) {
  EvalJob *ej = (EvalJob *)arg;
  for (;;) {
    LONG g = InterlockedIncrement(&ej->next_game) - 1;
    if (g >= ej->n_games) break;
    int map_idx = (ej->fixed_map_idx >= 0) ? ej->fixed_map_idx : (int)(g % g_num_maps);
    bool swap = (ej->fixed_map_idx >= 0) ? ((g & 1) != 0) : (((g / g_num_maps) & 1) != 0);
    uint64_t seed = ej->base_seed ^ ((uint64_t)(g + 1) * 0x9e3779b97f4a7c15ULL);
    ej->results[g] = sim_run_match_ex(&g_maps[map_idx],
                                      ej->fac0, ej->ctrl0, ej->diff0, ej->m0,
                                      ej->fac1, ej->ctrl1, ej->diff1, ej->m1,
                                      seed, swap, ej->fixed_micro_period);
  }
  return 0;
}

typedef struct {
  float win_rate;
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
} EvalSummary;

static EvalSummary run_parallel_eval_map(int n_threads, int n_games,
                                         int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                         int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                         uint64_t base_seed, int fixed_micro_period, int fixed_map_idx) {
  if (n_games > 64) n_games = 64;
  EvalJob ej;
  memset(&ej, 0, sizeof(ej));
  ej.fac0 = fac0; ej.ctrl0 = ctrl0; ej.diff0 = diff0; ej.m0 = m0;
  ej.fac1 = fac1; ej.ctrl1 = ctrl1; ej.diff1 = diff1; ej.m1 = m1;
  ej.n_games = n_games;
  ej.fixed_micro_period = fixed_micro_period;
  ej.fixed_map_idx = fixed_map_idx;
  ej.base_seed = base_seed;

  int nt = n_threads < n_games ? n_threads : n_games;
  if (nt < 1) nt = 1;
  HANDLE th[MAX_THREADS];
  for (int i = 0; i < nt; ++i) th[i] = CreateThread(NULL, 0, eval_worker_proc, &ej, 0, NULL);
  WaitForMultipleObjects((DWORD)nt, th, TRUE, INFINITE);
  for (int i = 0; i < nt; ++i) CloseHandle(th[i]);

  EvalSummary es;
  memset(&es, 0, sizeof(es));
  for (int g = 0; g < n_games; ++g) {
    const SimResult *r = &ej.results[g];
    if (r->winner == 0) es.win_rate += 1.0f;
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
  }
  float inv = 1.0f / (float)n_games;
  es.win_rate *= 100.0f * inv;
  es.avg_sec *= inv; es.avg_vp_margin *= inv;
  es.avg_kills *= inv; es.avg_losses *= inv; es.avg_veh_kills *= inv; es.avg_med_tanks *= inv;
  es.avg_caps *= inv; es.avg_retreats *= inv; es.avg_reinforces *= inv;
  es.avg_cmd_callins *= inv; es.avg_recrews *= inv;
  es.avg_terrain_chg *= inv; es.avg_gars_down *= inv;
  es.avg_tech *= inv; es.avg_fuel *= inv; es.avg_upg_h *= inv; es.avg_upg_s *= inv;
  es.avg_moe_bal *= inv; es.avg_fit *= inv;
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

/* ============================================================================
   Adam State & Rank-Normalized Antithetic OpenAI-ES Step
   ============================================================================ */
typedef struct {
  float m[COH2_LNN_MOE_PARAMS];
  float v[COH2_LNN_MOE_PARAMS];
  int t_mac;
  int t_mic;
} AdamState;

static void es_generation_step(Coh2LnnMoeModel *model, AdamState *adam,
                               int n_threads, int pop_pairs, int matches_per_cand,
                               int opp_ctrl, int opp_diff, const Coh2LnnMoeModel *opp_model,
                               const Coh2LnnMoeModel *hof_pool, int hof_count, bool expert_anchor,
                               float expert_ramp, int block_mode,
                               float sigma, float lr, float weight_decay, uint64_t gen_seed,
                               float *out_mean_wr, float *out_mean_fit, float *out_moe_bal,
                               int *out_matches_run) {
  EsJob *job = (EsJob *)calloc(1, sizeof(EsJob));
  job->faction = model->faction;
  job->opp_ctrl = opp_ctrl;
  job->opp_diff = opp_diff;
  job->base_model = model;
  job->opp_model = opp_model;
  job->hof_pool = hof_pool;
  job->hof_count = hof_count;
  job->use_expert_anchor = expert_anchor;
  job->expert_ramp = expert_ramp;
  job->p_start = (block_mode == 2) ? MAC_PARAMS : 0;
  job->p_end   = (block_mode == 1) ? MAC_PARAMS : COH2_LNN_MOE_PARAMS;
  job->pop_pairs = pop_pairs;
  job->matches_per_cand = matches_per_cand;
  job->sigma = sigma;
  job->gen_seed = gen_seed;

  SimRng r = { gen_seed ^ 0x7777777712345678ULL };
  for (int p = 0; p < pop_pairs; ++p) job->pair_seeds[p] = srng_next(&r);

  int nt = n_threads < (pop_pairs * 2) ? n_threads : (pop_pairs * 2);
  if (nt < 1) nt = 1;
  HANDLE th[MAX_THREADS];
  for (int i = 0; i < nt; ++i) th[i] = CreateThread(NULL, 0, es_worker_proc, job, 0, NULL);
  WaitForMultipleObjects((DWORD)nt, th, TRUE, INFINITE);
  for (int i = 0; i < nt; ++i) CloseHandle(th[i]);

  /* Centered Rank Normalization across all 2*pop_pairs candidates (robust to outlier games!) */
  int N = pop_pairs * 2;
  int order[MAX_POP * 2];
  for (int i = 0; i < N; ++i) order[i] = i;
  for (int i = 0; i < N; ++i) {
    for (int j = i + 1; j < N; ++j) {
      if (job->fit[order[j]] < job->fit[order[i]]) {
        int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
      }
    }
  }
  float shaped[MAX_POP * 2];
  for (int rnk = 0; rnk < N; ++rnk) {
    shaped[order[rnk]] = ((float)rnk / (float)(N - 1)) - 0.5f;
  }

  /* Antithetic pair weights: diff[p] = shaped[2p] - shaped[2p+1] */
  float diff[MAX_POP];
  float w_sum = 0.0f, f_sum = 0.0f, b_sum = 0.0f;
  for (int p = 0; p < pop_pairs; ++p) {
    diff[p] = shaped[2 * p] - shaped[2 * p + 1];
    w_sum += job->wr[2 * p] + job->wr[2 * p + 1];
    f_sum += job->fit[2 * p] + job->fit[2 * p + 1];
    b_sum += job->moe_bal[2 * p] + job->moe_bal[2 * p + 1];
  }
  *out_mean_wr = (w_sum / (float)N) * 100.0f;
  *out_mean_fit = f_sum / (float)N;
  *out_moe_bal = b_sum / (float)N;
  *out_matches_run = (int)job->total_matches;

  /* Adam ascent step (maximize shaped fitness; per-block exact bias correction!) */
  if (job->p_start < MAC_PARAMS) adam->t_mac++;
  if (job->p_end > MAC_PARAMS) adam->t_mic++;
  const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
  float bc1_mac = 1.0f - powf(b1, (float)(adam->t_mac > 0 ? adam->t_mac : 1));
  float bc2_mac = 1.0f - powf(b2, (float)(adam->t_mac > 0 ? adam->t_mac : 1));
  float bc1_mic = 1.0f - powf(b1, (float)(adam->t_mic > 0 ? adam->t_mic : 1));
  float bc2_mic = 1.0f - powf(b2, (float)(adam->t_mic > 0 ? adam->t_mic : 1));
  float norm = 1.0f / ((float)pop_pairs * sigma);

  for (int i = job->p_start; i < job->p_end; ++i) {
    float g = 0.0f;
    for (int p = 0; p < pop_pairs; ++p) {
      g += diff[p] * noise_at(job->pair_seeds[p], i);
    }
    g = g * norm - weight_decay * model->w[i];
    adam->m[i] = b1 * adam->m[i] + (1.0f - b1) * g;
    adam->v[i] = b2 * adam->v[i] + (1.0f - b2) * g * g;
    float bc1 = (i < MAC_PARAMS) ? bc1_mac : bc1_mic;
    float bc2 = (i < MAC_PARAMS) ? bc2_mac : bc2_mic;
    float mhat = adam->m[i] / bc1;
    float vhat = adam->v[i] / bc2;
    model->w[i] = coh2_clampf(model->w[i] + lr * mhat / (sqrtf(vhat) + eps), -4.0f, 4.0f);
  }
  model->generation++;

  /* Ephemeral rollout buffer immediately freed — ZERO disk writes! */
  free(job);
}

static void append_csv(const char *csv_path, const char *phase, const char *fac, int gen,
                       const char *opp, float train_wr, float eval_wr, float vp_margin,
                       float kills, float losses, float tech, float moe_bal, double ms_per_match) {
  if (!csv_path || !csv_path[0]) return;
  bool exists = false;
  FILE *chk = fopen(csv_path, "r");
  if (chk) { exists = true; fclose(chk); }
  FILE *f = fopen(csv_path, "a");
  if (!f) return;
  if (!exists) {
    fprintf(f, "timestamp,phase,faction,gen,opponent,train_wr,eval_wr,vp_margin,kills,losses,tech,moe_bal,ms_per_match\n");
  }
  fprintf(f, "%lld,%s,%s,%d,%s,%.1f,%.1f,%.1f,%.2f,%.2f,%.2f,%.3f,%.2f\n",
          (long long)time(NULL), phase, fac, gen, opp,
          train_wr, eval_wr, vp_margin, kills, losses, tech, moe_bal, ms_per_match);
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

  /* Baseline check before updates (40 games across all 5 maps & both spawns for low variance!) */
  EvalSummary base_ev = run_parallel_eval(n_threads, 40, model->faction, CTRL_LNN_MOE, 0, model,
                                          opp_fac, CTRL_BUILTIN_AI, diff, NULL, 0xBEEF0001ULL + (uint64_t)diff);
  printf("[%s] Init eval(40g) vs %s %s: WR=%.1f%% VP=%+.0f K/L=%.1f/%.1f VK=%.1f Fuel=%.0f T=%.1f Upg=%.0f%%/%.0f%% MoE=%.3f\n",
         fac_name, opp_name, COH2_AI_DIFFS[diff].name,
         base_ev.win_rate, base_ev.avg_vp_margin, base_ev.avg_kills, base_ev.avg_losses,
         base_ev.avg_veh_kills, base_ev.avg_fuel, base_ev.avg_tech,
         base_ev.avg_upg_h * 100.0f, base_ev.avg_upg_s * 100.0f, base_ev.avg_moe_bal);
  fflush(stdout);

  bool passed_target_tier = false;
  float best_stage_wr = base_ev.win_rate;
  float best_stage_fit = base_ev.avg_fit;
  int gens_on_tier = 0;
  float expert_ramp = 1.0f;
  int low_wr_streak = 0;
  if (diff == AI_DIFF_EXPERT) {
    if (base_ev.win_rate < 35.0f) expert_ramp = 0.20f;
    else if (base_ev.win_rate < 55.0f) expert_ramp = 0.50f;
    else if (base_ev.win_rate < 70.0f) expert_ramp = 0.80f;
    else expert_ramp = 1.0f;
  }
  if (diff == AI_DIFF_EXPERT && expert_ramp < 1.0f) {
    printf(">>> [%s] Starting smooth full-dim ADC Expert Curriculum at ramp=%.0f%% (evals ALWAYS 100%% full Expert AI!) <<<\n",
           fac_name, expert_ramp * 100.0f);
    fflush(stdout);
  }
  Coh2LnnMoeModel *best_snap = (Coh2LnnMoeModel *)malloc(sizeof(Coh2LnnMoeModel));
  if (best_snap) *best_snap = *model;

  for (int g = 1; g <= max_gens; ++g) {
    gens_on_tier++;
    double t0 = wall_sec();
    float tr_wr = 0.0f, tr_fit = 0.0f, tr_bal = 0.0f;
    int m_run = 0;
    int mpc = (diff >= AI_DIFF_EXPERT) ? 4 : ((diff >= AI_DIFF_HARD) ? 3 : 2);
    uint64_t gseed = 0x10000001ULL * (uint64_t)(model->generation + 1) ^ ((uint64_t)model->faction << 40);
    float cur_sigma = sigma * (diff >= AI_DIFF_EXPERT ? 0.90f : (diff >= AI_DIFF_HARD ? 0.92f : 1.0f));
    float cur_lr = lr * (diff >= AI_DIFF_EXPERT ? 0.90f : (diff >= AI_DIFF_HARD ? 0.92f : 1.0f));

    bool mix_prev = (diff >= AI_DIFF_ULTRA);
    float use_ramp = (diff == AI_DIFF_EXPERT) ? expert_ramp : 1.0f;
    /* Coordinate-Block ES on Hard/Expert: alternate Joint (0) -> Macro-only (1) -> Micro-only (2) for 2.5x lower variance! */
    int block_mode = (diff >= AI_DIFF_HARD) ? (g % 3) : 0;
    es_generation_step(model, adam, n_threads, pop_pairs, mpc,
                       CTRL_BUILTIN_AI, diff, NULL, NULL, 0, mix_prev, use_ramp, block_mode,
                       cur_sigma, cur_lr, 0.0005f, gseed,
                       &tr_wr, &tr_fit, &tr_bal, &m_run);
    if (diff == AI_DIFF_EXPERT) {
      if (expert_ramp < 1.0f && tr_wr >= 60.0f) {
        expert_ramp = fminf(1.0f, expert_ramp + 0.10f);
        low_wr_streak = 0;
        printf(">>> [%s gen=%03d] ADC Curriculum Ramp UP   -> %.0f%% (trWR=%.1f%%)! <<<\n",
               fac_name, model->generation, expert_ramp * 100.0f, tr_wr);
        fflush(stdout);
      } else if (expert_ramp > 0.15f && tr_wr < 28.0f) {
        low_wr_streak++;
        if (low_wr_streak >= 3) {
          expert_ramp = fmaxf(0.15f, expert_ramp - 0.10f);
          low_wr_streak = 0;
          printf(">>> [%s gen=%03d] ADC Curriculum Ramp DOWN -> %.0f%% (trWR=%.1f%%, keeping dense ES gradient!) <<<\n",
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
      EvalSummary ev = run_parallel_eval(n_threads, 40, model->faction, CTRL_LNN_MOE, 0, model,
                                         opp_fac, CTRL_BUILTIN_AI, diff, NULL,
                                         0xCAFE0000ULL + (uint64_t)diff * 97ULL);
      printf("[%s gen=%03d (t%d:%02d) vs %s %-8s] trWR=%5.1f%% evalWR=%5.1f%% VP=%+5.0f K/L=%4.1f/%4.1f "
             "VK=%3.1f MT=%3.1f Fuel=%3.0f Cmd=%3.1f T=%.1f Upg=%.0f%% MoE=%.3f | %.2f ms/m\n",
             fac_name, model->generation, diff, gens_on_tier, opp_name, COH2_AI_DIFFS[diff].name,
             tr_wr, ev.win_rate, ev.avg_vp_margin, ev.avg_kills, ev.avg_losses,
             ev.avg_veh_kills, ev.avg_med_tanks, ev.avg_fuel, ev.avg_cmd_callins, ev.avg_tech,
             ev.avg_upg_h * 100.0f, ev.avg_moe_bal, ms_m);
      fflush(stdout);

      append_csv(csv_path, "vs_ai", fac_name, model->generation, COH2_AI_DIFFS[diff].name,
                 tr_wr, ev.win_rate, ev.avg_vp_margin, ev.avg_kills, ev.avg_losses,
                 ev.avg_tech, ev.avg_moe_bal, ms_m);

      bool improved = (ev.win_rate > best_stage_wr) ||
                      (fabsf(ev.win_rate - best_stage_wr) < 0.01f && ev.avg_fit > best_stage_fit);
      if (improved && (ev.win_rate > 0.0f || diff == 0)) {
        best_stage_wr = ev.win_rate;
        best_stage_fit = ev.avg_fit;
        if (diff == AI_DIFF_EXPERT && ev.win_rate > model->best_vs_expert_wr) {
          model->best_vs_expert_wr = ev.win_rate;
        }
        model->stage = diff;
        if (best_snap) *best_snap = *model;
        coh2_model_save(ckpt_path, model);
      }

      /* Steady tier graduation: fast graduation past Easy(5)/Std(10) so model preserves plasticity for Hard/Expert! */
      float tier_wr_req = (diff == AI_DIFF_EXPERT) ? target_expert_wr : TIER_TARGET_WR[diff];
      float tier_vp_req = TIER_MIN_VP[diff];
      int eff_min_gens = (diff == 0) ? 5 : ((diff == 1) ? 10 : min_gens_per_tier);
      if (gens_on_tier >= eff_min_gens && ev.win_rate >= tier_wr_req && ev.avg_vp_margin >= tier_vp_req) {
        EvalSummary verify = run_parallel_eval(n_threads, 40, model->faction, CTRL_LNN_MOE, 0, model,
                                               opp_fac, CTRL_BUILTIN_AI, diff, NULL,
                                               0x77770000ULL + (uint64_t)diff * 1009ULL + (uint64_t)model->generation);
        printf(">>> [%s] 40-GAME UNSEEN VERIFY vs %s %s AI: WR=%.1f%% VP=%+.0f K/L=%.1f/%.1f VK=%.1f Cmd=%.1f T=%.1f MoE=%.3f <<<\n",
               fac_name, opp_name, COH2_AI_DIFFS[diff].name, verify.win_rate, verify.avg_vp_margin,
               verify.avg_kills, verify.avg_losses, verify.avg_veh_kills, verify.avg_cmd_callins, verify.avg_tech, verify.avg_moe_bal);
        fflush(stdout);
        if (verify.win_rate >= tier_wr_req && verify.avg_vp_margin >= tier_vp_req * 0.8f) {
          /* Save milestone snapshot for this exact difficulty tier! */
          static const char *tier_slugs[COH2_NUM_AI_DIFFS] = {
            "tier0_easy", "tier1_standard", "tier2_hard", "tier3_expert", "tier4_ultra"
          };
          char mile_path[512];
          snprintf(mile_path, sizeof(mile_path), "%s\\%s_%s.bin", ckpt_dir, fac_slug, tier_slugs[diff]);
          if (diff >= AI_DIFF_EXPERT) model->best_vs_expert_wr = verify.win_rate;
          model->stage = diff + 1;
          if (best_snap) *best_snap = *model;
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

      for (int g = 1; g <= gens_per_phase; ++g) {
        double t0 = wall_sec();
        float tr_wr = 0.0f, tr_fit = 0.0f, tr_bal = 0.0f;
        int m_run = 0;
        uint64_t gseed = 0x55550001ULL * (uint64_t)(me->generation + 1) ^ ((uint64_t)r << 32);

        es_generation_step(me, adam, n_threads, pop_pairs, 4,
                           CTRL_LNN_MOE, 0, opp, opp_hof, opp_hof_n, true, 1.0f, (g % 3),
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

          if (ex.win_rate >= 70.0f) {
            me->best_vs_expert_wr = ex.win_rate;
            coh2_model_save(me_path, me);
          }
          if (sp.win_rate >= target_sp_wr && ex.win_rate >= 70.0f) {
            printf(">>> [SP R%02d] %s reached %.1f%% vs %s (Expert anchor %.1f%%) — switching side! <<<\n",
                   r, me_name, sp.win_rate, opp_name, ex.win_rate);
            fflush(stdout);
            break;
          }
        }
      }
      /* Reload last verified Expert-anchored checkpoint so unsaved overshoot never carries forward */
      coh2_model_load(me_path, me);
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

static void run_match_trace(const Coh2LnnMoeModel *m0, int fac0, int ctrl0, int diff0,
                            const Coh2LnnMoeModel *m1, int fac1, int ctrl1, int diff1,
                            uint64_t trace_seed) {
  SimState st;
  sim_init_match(&st, &g_maps[0], fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, trace_seed, false);
  int mic_p = st.model_micro_period;
  int mac_p = (mic_p > 4) ? mic_p : 4;
  printf("\n=== MATCH TRACE on %s (%s %s vs %s %s | model_dt=%.1fs | cmd=%d) ===\n", g_maps[0].map_id,
         fac0 == 0 ? "SOVIET" : "OSTHEER", ctrl0 == CTRL_LNN_MOE ? "LNN-MoE" : COH2_AI_DIFFS[diff0].name,
         fac1 == 0 ? "SOVIET" : "OSTHEER", ctrl1 == CTRL_LNN_MOE ? "LNN-MoE" : COH2_AI_DIFFS[diff1].name,
         SIM_DT * (float)mic_p, st.p[0].cmd_available ? 1 : 0);
  for (st.tick = 0; st.tick < SIM_MAX_TICKS; ++st.tick) {
    st.sim_sec = (float)st.tick * SIM_DT;
    if ((st.tick & 3) == 0) sim_update_supply(&st);
    sim_refresh_visibility(&st);
    for (int side = 0; side < 2; ++side) {
      if (st.p[side].ctrl_type == CTRL_LNN_MOE) {
        if ((st.tick % mac_p) == 0) sim_model_macro_step(&st, side, SIM_DT * (float)mac_p);
        if ((st.tick % mic_p) == 0) sim_model_micro_step(&st, side, SIM_DT * (float)mic_p);
      } else {
        int period = (st.p[side].ai_diff >= AI_DIFF_ULTRA) ? 2 :
                     ((st.p[side].ai_diff == AI_DIFF_EXPERT) ? 3 :
                     ((st.p[side].ai_diff == AI_DIFF_HARD) ? 4 :
                     ((st.p[side].ai_diff == AI_DIFF_STANDARD) ? 6 : 14)));
        if ((st.tick % period) == (side & 1)) sim_builtin_ai_step(&st, side);
      }
    }
    sim_step_combat_and_world(&st);
    bool annih0 = (st.p[0].bldg_hp[0] <= 0.0f);
    bool annih1 = (st.p[1].bldg_hp[0] <= 0.0f);
    for (int b = 1; b < COH2_NUM_BLDGS; ++b) {
      if (st.p[0].bldg_built[b] && st.p[0].bldg_hp[b] > 0.0f) annih0 = false;
      if (st.p[1].bldg_built[b] && st.p[1].bldg_hp[b] > 0.0f) annih1 = false;
    }
    bool ended = (st.p[0].vp <= 0.0f || st.p[1].vp <= 0.0f || annih0 || annih1);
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

int main(int argc, char **argv) {
  const char *maps_dir = "coh2_sim_lab\\maps";
  const char *ckpt_dir = "coh2_sim_lab\\checkpoints";
  const char *mode = "both"; /* benchmark | soviet | german | both | selfplay | eval | trace */
  const char *max_tier_str = "easy"; /* easy | standard | hard | expert | selfplay — climb step-by-step! */
  const char *ckpt_sov_ovr = NULL;
  const char *ckpt_ger_ovr = NULL;
  int trace_diff = AI_DIFF_EXPERT;
  int start_stage_ovr = -1;
  uint64_t init_seed = 0x2026120901ULL;
  int pop = 48;              /* total candidates (24 antithetic pairs) */
  int max_gens = 120;
  int min_tier_gens = 20;    /* minimum polish generations on each tier before promoting */
  int sp_rounds = 10;
  int sp_gens = 30;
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
    else if (!strcmp(argv[i], "--max-tier") && i + 1 < argc) max_tier_str = argv[++i];
    else if (!strcmp(argv[i], "--min-tier-gens") && i + 1 < argc) min_tier_gens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pop") && i + 1 < argc) pop = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--max-gens") && i + 1 < argc) max_gens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--sp-rounds") && i + 1 < argc) sp_rounds = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--sp-gens") && i + 1 < argc) sp_gens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--target") && i + 1 < argc) target_wr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--sigma") && i + 1 < argc) sigma = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--ckpt-sov") && i + 1 < argc) ckpt_sov_ovr = argv[++i];
    else if (!strcmp(argv[i], "--ckpt-ger") && i + 1 < argc) ckpt_ger_ovr = argv[++i];
    else if (!strcmp(argv[i], "--diff") && i + 1 < argc) trace_diff = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--start-stage") && i + 1 < argc) start_stage_ovr = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--seed") && i + 1 < argc) init_seed = (uint64_t)strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--fresh")) resume = false;
  }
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

  CreateDirectoryA(ckpt_dir, NULL);
  if (load_maps_from_dir(maps_dir) <= 0) {
    fprintf(stderr, "ERROR: No .coh2map files found in %s\n", maps_dir);
    return 1;
  }

  if (!strcmp(mode, "benchmark")) {
    run_benchmark(n_threads);
    return 0;
  }

  char sov_path[512], ger_path[512], csv_path[512];
  snprintf(sov_path, sizeof(sov_path), "%s", ckpt_sov_ovr ? ckpt_sov_ovr : "");
  if (!sov_path[0]) snprintf(sov_path, sizeof(sov_path), "%s\\soviet_lnn_moe.bin", ckpt_dir);
  snprintf(ger_path, sizeof(ger_path), "%s", ckpt_ger_ovr ? ckpt_ger_ovr : "");
  if (!ger_path[0]) snprintf(ger_path, sizeof(ger_path), "%s\\ostheer_lnn_moe.bin", ckpt_dir);
  snprintf(csv_path, sizeof(csv_path), "%s\\train_metrics.csv", ckpt_dir);

  Coh2LnnMoeModel *sov = (Coh2LnnMoeModel *)calloc(1, sizeof(Coh2LnnMoeModel));
  Coh2LnnMoeModel *ger = (Coh2LnnMoeModel *)calloc(1, sizeof(Coh2LnnMoeModel));
  if (resume && coh2_model_load(sov_path, sov)) {
    printf("[resume] Loaded SOVIET  model: gen=%d stage=%d bestExpertWR=%.1f%%\n",
           sov->generation, sov->stage, sov->best_vs_expert_wr);
  } else {
    coh2_model_init(sov, COH2_FAC_SOVIET, init_seed);
  }
  if (resume && coh2_model_load(ger_path, ger)) {
    printf("[resume] Loaded OSTHEER model: gen=%d stage=%d bestExpertWR=%.1f%%\n",
           ger->generation, ger->stage, ger->best_vs_expert_wr);
  } else {
    coh2_model_init(ger, COH2_FAC_GERMAN, init_seed ^ 0x9E3779B97F4A7C15ULL);
  }

  if (start_stage_ovr >= 0 && start_stage_ovr < COH2_NUM_AI_DIFFS) {
    if (!strcmp(mode, "soviet") || !strcmp(mode, "both")) sov->stage = start_stage_ovr;
    if (!strcmp(mode, "german") || !strcmp(mode, "both")) ger->stage = start_stage_ovr;
  }

  if (!strcmp(mode, "trace")) {
    if (trace_diff < 0) trace_diff = 0;
    if (trace_diff >= COH2_NUM_AI_DIFFS) trace_diff = COH2_NUM_AI_DIFFS - 1;
    run_match_trace(sov, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, NULL, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, trace_diff, init_seed);
    run_match_trace(ger, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, NULL, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, trace_diff, init_seed ^ 0x12345678ULL);
    run_match_trace(NULL, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, trace_diff, init_seed ^ 0x99999999ULL);
    free(sov); free(ger);
    return 0;
  }

  if (!strcmp(mode, "eval")) {
    for (int d = 0; d < COH2_NUM_AI_DIFFS; ++d) {
      EvalSummary s = run_parallel_eval(n_threads, 40, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                        COH2_FAC_GERMAN, CTRL_BUILTIN_AI, d, NULL, 9000ULL + d);
      EvalSummary g = run_parallel_eval(n_threads, 40, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger,
                                        COH2_FAC_SOVIET, CTRL_BUILTIN_AI, d, NULL, 9100ULL + d);
      printf("[EVAL40 vs %-8s] SOV WR=%5.1f%% (VP%+4.0f VK=%.1f MT=%.1f T=%.1f F=%3.0f U=%.0f%%) | GER WR=%5.1f%% (VP%+4.0f VK=%.1f MT=%.1f T=%.1f F=%3.0f U=%.0f%%)\n",
             COH2_AI_DIFFS[d].name, s.win_rate, s.avg_vp_margin, s.avg_veh_kills, s.avg_med_tanks, s.avg_tech, s.avg_fuel, s.avg_upg_h * 100.0f,
             g.win_rate, g.avg_vp_margin, g.avg_veh_kills, g.avg_med_tanks, g.avg_tech, g.avg_fuel, g.avg_upg_h * 100.0f);
    }
    /* Explicit Fast-Direct Live-Latency Stress Test: @1.5s (3 ticks) */
    EvalSummary s15h = run_parallel_eval_ex(n_threads, 40, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                            COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_HARD, NULL, 9501ULL, 3);
    EvalSummary s15e = run_parallel_eval_ex(n_threads, 40, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                            COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 9502ULL, 3);
    EvalSummary g15e = run_parallel_eval_ex(n_threads, 40, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger,
                                            COH2_FAC_SOVIET, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 9503ULL, 3);
    printf("[EVAL40 @1.5s-LIVE ] SOV vs HARD=%5.1f%% (VP%+4.0f) | SOV vs EXPERT=%5.1f%% (VP%+4.0f) | GER vs EXPERT=%5.1f%% (VP%+4.0f)\n",
           s15h.win_rate, s15h.avg_vp_margin, s15e.win_rate, s15e.avg_vp_margin, g15e.win_rate, g15e.avg_vp_margin);
    EvalSummary rh = run_parallel_eval_map(n_threads, 20, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                           COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_HARD, NULL, 9601ULL, 3, 0);
    printf("[EVAL20 RHINE-LIVE ] SOV vs HARD=%5.1f%% (VP%+4.0f MT=%.1f T=%.1f F=%3.0f Ret=%.1f VK=%.1f)\n",
           rh.win_rate, rh.avg_vp_margin, rh.avg_med_tanks, rh.avg_tech, rh.avg_fuel, rh.avg_retreats, rh.avg_veh_kills);
    EvalSummary sp = run_parallel_eval(n_threads, 40, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sov,
                                       COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, ger, 9999ULL);
    printf("[EVAL40 SELF-PLAY  ] SOVIET vs OSTHEER: SovWR=%5.1f%% GerWR=%5.1f%% avgSec=%.0fs\n",
           sp.win_rate, 100.0f - sp.win_rate, sp.avg_sec);
    free(sov); free(ger);
    return 0;
  }

  bool sov_ok = (sov->stage > max_tier);
  bool ger_ok = (ger->stage > max_tier);

  if (!strcmp(mode, "soviet") || !strcmp(mode, "both")) {
    if (!sov_ok) {
      sov_ok = train_faction_vs_ai(sov, ckpt_dir, sov_path, csv_path, n_threads, pop_pairs,
                                   max_gens, max_tier, min_tier_gens, target_wr, lr, sigma);
    }
  }
  if (!strcmp(mode, "german") || !strcmp(mode, "both")) {
    if (!ger_ok) {
      ger_ok = train_faction_vs_ai(ger, ckpt_dir, ger_path, csv_path, n_threads, pop_pairs,
                                   max_gens, max_tier, min_tier_gens, target_wr, lr, sigma);
    }
  }

  if (!strcmp(mode, "selfplay") || (!strcmp(mode, "both") && allow_selfplay && sov->stage >= 4 && ger->stage >= 4)) {
    if (sp_rounds > 0) {
      train_selfplay_arms_race(sov, sov_path, ger, ger_path, csv_path, n_threads,
                               pop_pairs, sp_rounds, sp_gens, 70.0f, lr, sigma);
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
