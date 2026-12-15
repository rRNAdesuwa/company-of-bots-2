/*
   CoH2 High-Fidelity Headless 1v1 RTS Simulation Core (Pure C11, Thread-Safe)
   ---------------------------------------------------------------------------
   Grounded 100% in unpacked CoH2 AttribArchive stats (`coh2_unit_table.h`) &
   real extracted MPScenarios.sga maps (`.coh2map` passability, cover, garrisons,
   territory sector supply-cutoff graph, exact VP/Fuel/Munition coordinates).

   Zero heap allocation per match, zero disk I/O, zero rendering — designed to run
   100-300+ full 1v1 500-VP CoH2 RTS matches per second on a multi-core CPU!
*/
#ifndef COH2_SIM_CORE_H
#define COH2_SIM_CORE_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "coh2_unit_table.h"
#include "coh2_lnn_moe.h"

#define SIM_MAX_GRID      128
#define SIM_MAX_PTS       24
#define SIM_MAX_EDGES     96
#define SIM_MAX_GARS      16
#define SIM_MAX_DROPS     12  /* abandoned team weapons on map that infantry can recrew! */
#define SIM_MAX_SQUADS    40  /* up to 40 active squads per side (supports ULTRA 140 popcap waves!) */
#define SIM_MAX_QUEUE     5   /* live adapter global cap */
#define SIM_QUEUE_PER_PRODUCER 2
#define SIM_QUEUE_OBS_SCALE 4.0f
#define SIM_DT            0.5f
#define SIM_MAX_TICKS     4400 /* 2200s training rollout budget: captures ~96% of 2:1 VP wins (fixes 78% 1500s truncation loss!) */
#define SIM_EVAL_MAX_TICKS 4800 /* 2400s diagnostic evaluation window */
#define SIM_START_VP      500.0f
#define SIM_POP_CAP       100.0f
#define SIM_PI            3.14159265358979323846f

enum {
  PT_TERRITORY = 0,
  PT_FUEL      = 1,
  PT_MUNITION  = 2,
  PT_VICTORY   = 3
};

enum {
  CTRL_BUILTIN_AI = 0,
  CTRL_LNN_MOE    = 1
};

enum {
  ORD_CAP_VP        = 0,
  ORD_CAP_FUEL      = 1,
  ORD_CAP_TERRITORY = 2,
  ORD_CAP_CUTOFF    = 3,
  ORD_ATTACK_NEAR   = 4,
  ORD_FLANK_LEFT    = 5,
  ORD_FLANK_RIGHT   = 6,
  ORD_HOLD_COVER    = 7,
  ORD_GARRISON_SET  = 8,
  ORD_KITE_REVERSE  = 9,
  ORD_RETREAT_HQ    = 10,
  ORD_SUPPORT_REP   = 11
};

typedef struct { uint64_t s; } SimRng;
static inline uint64_t srng_mix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
static inline uint64_t srng_next(SimRng *r) {
  uint64_t x = r->s;
  x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
  r->s = x ? x : 0x9e3779b97f4a7c15ULL;
  return r->s * 0x2545F4914F6CDD1DULL;
}
static inline float srng_f01(SimRng *r) {
  return (float)((srng_next(r) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

/* Configurable opening home-fuel tie-breaker bias (default 3.2f; set 0.0f for zero-override ablation / neural training!) */
static float g_sim_home_fuel_bias = 3.2f;

typedef struct {
  int kind;
  float x, z;
  float fuel_rate, muni_rate;
  int raw_sec;
} SimMapPoint;

typedef struct {
  char map_id[48];
  char scenario[48];
  float map_w, map_h, min_x, min_z;
  int gw, gh;
  float cell_x, cell_z;
  float hq_x[2], hq_z[2];
  int hq_node[2];
  int n_pts;
  SimMapPoint pts[SIM_MAX_PTS];
  int n_edges;
  int edge_u[SIM_MAX_EDGES], edge_v[SIM_MAX_EDGES];
  int n_gars;
  float gar_x[SIM_MAX_GARS], gar_z[SIM_MAX_GARS];
  char grid[SIM_MAX_GRID][SIM_MAX_GRID];
  /* Precomputed BFS shortest-path flow fields to every capture point + 2 HQs (node 0..n_pts+1) */
  uint16_t flow_dist[SIM_MAX_PTS + 2][SIM_MAX_GRID][SIM_MAX_GRID];
  /* Cached nearest heavy/light cover direction per cell for O(1) cover snapping */
  int8_t cover_dx[SIM_MAX_GRID][SIM_MAX_GRID];
  int8_t cover_dz[SIM_MAX_GRID][SIM_MAX_GRID];
  /* Precomputed outward cover wall normal (for directional cover flanking checks; 0,0 = omni) */
  float cover_nx[SIM_MAX_GRID][SIM_MAX_GRID];
  float cover_nz[SIM_MAX_GRID][SIM_MAX_GRID];
} Coh2Map;

static inline int map_gx(const Coh2Map *m, float x) {
  int g = (int)floorf((x - m->min_x) / m->cell_x);
  return g < 0 ? 0 : (g >= m->gw ? m->gw - 1 : g);
}
static inline int map_gz(const Coh2Map *m, float z) {
  int g = (int)floorf((z - m->min_z) / m->cell_z);
  return g < 0 ? 0 : (g >= m->gh ? m->gh - 1 : g);
}
static inline float map_cx(const Coh2Map *m, int gx) { return m->min_x + ((float)gx + 0.5f) * m->cell_x; }
static inline float map_cz(const Coh2Map *m, int gz) { return m->min_z + ((float)gz + 0.5f) * m->cell_z; }

static inline float sim_dist(float x1, float z1, float x2, float z2) {
  float dx = x2 - x1, dz = z2 - z1;
  return sqrtf(dx * dx + dz * dz);
}

static inline float sim_wrap_angle(float a) {
  while (a > SIM_PI) a -= 2.0f * SIM_PI;
  while (a < -SIM_PI) a += 2.0f * SIM_PI;
  return a;
}

static void coh2_map_build_flow_fields(Coh2Map *m) {
  int qx[SIM_MAX_GRID * SIM_MAX_GRID], qz[SIM_MAX_GRID * SIM_MAX_GRID];
  static const int d4[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
  int total_nodes = m->n_pts + 2;
  for (int ni = 0; ni < total_nodes; ++ni) {
    float tx = (ni < m->n_pts) ? m->pts[ni].x : m->hq_x[ni - m->n_pts];
    float tz = (ni < m->n_pts) ? m->pts[ni].z : m->hq_z[ni - m->n_pts];
    for (int z = 0; z < m->gh; ++z)
      for (int x = 0; x < m->gw; ++x)
        m->flow_dist[ni][z][x] = 60000u;
    int sgx = map_gx(m, tx), sgz = map_gz(m, tz);
    int head = 0, tail = 0;
    m->flow_dist[ni][sgz][sgx] = 0;
    qx[tail] = sgx; qz[tail] = sgz; tail++;
    while (head < tail) {
      int cx = qx[head], cz = qz[head]; head++;
      uint16_t nd = (uint16_t)(m->flow_dist[ni][cz][cx] + 1u);
      for (int k = 0; k < 4; ++k) {
        int nx = cx + d4[k][0], nz = cz + d4[k][1];
        if (nx < 0 || nx >= m->gw || nz < 0 || nz >= m->gh) continue;
        if (m->grid[nz][nx] == '#') continue;
        if (nd < m->flow_dist[ni][nz][nx]) {
          m->flow_dist[ni][nz][nx] = nd;
          qx[tail] = nx; qz[tail] = nz; tail++;
        }
      }
    }
  }
  /* Precompute nearest heavy/light cover offset within 6 cells (~24m) */
  for (int z = 0; z < m->gh; ++z) {
    for (int x = 0; x < m->gw; ++x) {
      int best_dx = 0, best_dz = 0, best_score = 9999;
      for (int dz = -6; dz <= 6; ++dz) {
        int nz = z + dz;
        if (nz < 0 || nz >= m->gh) continue;
        for (int dx = -6; dx <= 6; ++dx) {
          int nx = x + dx;
          if (nx < 0 || nx >= m->gw) continue;
          char c = m->grid[nz][nx];
          if (c == 'H' || c == 'L' || c == 'G') {
            int d2 = dx * dx + dz * dz;
            int bonus = (c == 'H' || c == 'G') ? 0 : 6;
            if (d2 + bonus < best_score) {
              best_score = d2 + bonus;
              best_dx = dx; best_dz = dz;
            }
          }
        }
      }
      m->cover_dx[z][x] = (int8_t)best_dx;
      m->cover_dz[z][x] = (int8_t)best_dz;

      /* Compute directional cover normal: points away from adjacent solid wall/cover cluster toward open side */
      char cur = m->grid[z][x];
      if (cur == 'H' || cur == 'L') {
        float sx = 0.0f, sz = 0.0f;
        for (int dz = -1; dz <= 1; ++dz) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dz == 0) continue;
            int nx = x + dx, nz = z + dz;
            if (nx < 0 || nx >= m->gw || nz < 0 || nz >= m->gh) continue;
            char nc = m->grid[nz][nx];
            if (nc == '.' || nc == 'R') { sx += (float)dx; sz += (float)dz; }
          }
        }
        float len = sqrtf(sx * sx + sz * sz);
        if (len > 0.5f) { m->cover_nx[z][x] = sx / len; m->cover_nz[z][x] = sz / len; }
        else { m->cover_nx[z][x] = 0.0f; m->cover_nz[z][x] = 0.0f; }
      }
    }
  }
}

static bool coh2_map_load(const char *path, Coh2Map *m) {
  memset(m, 0, sizeof(*m));
  FILE *f = fopen(path, "r");
  if (!f) return false;
  char line[512];
  bool in_terrain = false;
  int tz = 0;
  while (fgets(line, sizeof(line), f)) {
    if (in_terrain) {
      if (tz < m->gh) {
        for (int x = 0; x < m->gw && line[x] && line[x] != '\n' && line[x] != '\r'; ++x)
          m->grid[tz][x] = line[x];
        tz++;
      }
      continue;
    }
    if (!strncmp(line, "COH2MAP ", 8)) {
      char ver[16];
      sscanf(line + 8, "%15s %47s %47s", ver, m->map_id, m->scenario);
    } else if (!strncmp(line, "BOUNDS ", 7)) {
      sscanf(line + 7, "%f %f %f %f", &m->map_w, &m->map_h, &m->min_x, &m->min_z);
    } else if (!strncmp(line, "GRID ", 5)) {
      sscanf(line + 5, "%d %d %f %f", &m->gw, &m->gh, &m->cell_x, &m->cell_z);
      if (m->gw > SIM_MAX_GRID) m->gw = SIM_MAX_GRID;
      if (m->gh > SIM_MAX_GRID) m->gh = SIM_MAX_GRID;
    } else if (!strncmp(line, "HQ ", 3)) {
      int side = 0, node = 0; float hx = 0, hz = 0;
      if (sscanf(line + 3, "%d %f %f %d", &side, &hx, &hz, &node) == 4 && (side == 0 || side == 1)) {
        m->hq_x[side] = hx; m->hq_z[side] = hz; m->hq_node[side] = node;
      }
    } else if (!strncmp(line, "PT ", 3)) {
      int idx = 0, kind = 0, rsec = 0; float px = 0, pz = 0, fr = 0, mr = 0;
      if (sscanf(line + 3, "%d %d %f %f %f %f %d", &idx, &kind, &px, &pz, &fr, &mr, &rsec) == 7 &&
          idx >= 0 && idx < SIM_MAX_PTS) {
        m->pts[idx] = (SimMapPoint){ kind, px, pz, fr, mr, rsec };
        if (idx + 1 > m->n_pts) m->n_pts = idx + 1;
      }
    } else if (!strncmp(line, "EDGE ", 5)) {
      int u = 0, v = 0;
      if (m->n_edges < SIM_MAX_EDGES && sscanf(line + 5, "%d %d", &u, &v) == 2) {
        m->edge_u[m->n_edges] = u; m->edge_v[m->n_edges] = v;
        m->n_edges++;
      }
    } else if (!strncmp(line, "GAR ", 4)) {
      int gi = 0; float gx0 = 0, gz0 = 0;
      if (sscanf(line + 4, "%d %f %f", &gi, &gx0, &gz0) == 3 && gi >= 0 && gi < SIM_MAX_GARS) {
        m->gar_x[gi] = gx0; m->gar_z[gi] = gz0;
        if (gi + 1 > m->n_gars) m->n_gars = gi + 1;
      }
    } else if (!strncmp(line, "TERRAIN", 7)) {
      in_terrain = true;
    }
  }
  fclose(f);
  if (m->gw <= 0 || m->gh <= 0 || m->n_pts <= 0) return false;
  coh2_map_build_flow_fields(m);
  return true;
}

typedef struct {
  bool alive;
  int unit_idx;          /* 0..COH2_NUM_UNITS-1 */
  float x, z, facing;
  int n_models;
  float cur_model_hp;    /* Vehicle HP, or average surviving model HP for infantry (1:1 with live health_fraction / mem_frac!) */
  float model_hp[6];     /* Authentic CoH2 per-model HP (no free full-squad heal on reinforce!) */
  float suppression;     /* 0..1 (>=0.25 suppressed, >=0.70 pinned) */
  bool retreating;
  int garrison_id;       /* -1 if none */
  float setup_prog;      /* 0..setup_sec for team weapons */
  float teardown_rem;    /* >0 while tearing down before moving (RGD teardown/moving_start_time) */
  float supp_t;          /* seconds spent suppressed/pinned (RGD retreat_on_suppression_reaction_time) */
  float weapon_cd;
  float ability_cd;
  float engine_crit_t;   /* >0 if snared by AT grenade / Panzerfaust */
  float stun_t;          /* >0 if rammed */
  float burn_t;          /* >0 if hit by Molotov/flame */
  float marked_t;        /* >0 if hit by Mark Vehicle (+35% damage taken + FOW reveal!) */
  float reveal_t;        /* >0 if recently fired direct-fire weapon (authentic CoH2 reveal_fow_on_fire!) */
  float out_of_combat_t; /* seconds since last damaged (for Guards Motor 6CP vehicle self-repair!) */
  float hurt_delay_t;    /* tracks Relic AI retreat_delay timer */
  float reinf_timer;
  float xp;
  int vet;               /* 0..3 */
  bool has_upgrade;      /* e.g. Flamethrower / MG42 LMG / Panzerschreck */
  /* Current tactical order */
  int order_mode;
  int target_pt;
  int target_enemy;
  float dest_x, dest_z;
  float target_bias;     /* -1 = prioritize infantry/soft, +1 = prioritize armor/HMG */
  bool reverse_move;
  bool is_moving;        /* true when squad moved this tick (critical for mortar scatter & firing accuracy!) */
  int build_task_tier;   /* 1..4 if engineer is building a base building */
  float build_prog;
  /* Per-squad telemetry counters for PPO local micro credit assignment (zero physics impact) */
  float sq_dmg_dealt;
  float sq_dmg_taken;
  float sq_cap_credit;
  /* Per-squad persistent liquid hidden state */
  Coh2MicroState brain;
} SimSquad;

typedef struct {
  int faction;           /* COH2_FAC_SOVIET or COH2_FAC_GERMAN */
  int ctrl_type;         /* CTRL_BUILTIN_AI or CTRL_LNN_MOE */
  int ai_diff;           /* 0..3 */
  int ai_personality;    /* 0=balanced, 1=infantry_flank, 2=armor_push */
  const Coh2LnnMoeModel *model;
  int hq_side;           /* 0 or 1 (which map HQ spawn this player occupies!) */

  float mp, fuel, muni;
  float mp_income, fuel_income, muni_income;
  float vp;
  float pop_used;

  bool bldg_built[COH2_NUM_BLDGS];
  bool bldg_in_progress[COH2_NUM_BLDGS];
  float bldg_hp[COH2_NUM_BLDGS];       /* HQ=3000 HP, Tech buildings=1500/2000 HP (real CoH2!) */
  float bldg_x[COH2_NUM_BLDGS];
  float bldg_z[COH2_NUM_BLDGS];
  /* Authentic Ostheer independent HQ Battle Phase tech state (persistent across building destruction!) */
  bool phase_unlocked[COH2_NUM_BLDGS];
  int phase_researching;               /* 0=none, 2/3/4=Battle Phase researching at HQ */
  float phase_rem;                     /* remaining research time (45s/60s/60s from RGD) */
  bool global_upg_snare;  /* Soviet AT grenade/Molotov */
  bool global_upg_heal;

  /* Commander / Doctrine State (real CoH2 CP + Call-in cooldowns + Off-Map Strike!) */
  bool cmd_available;     /* 50/50 DR for model (matches both full Commander & standard-army private live!) */
  int cmd_id;             /* 0=Guards Motor / Spearhead, 1=Shock-AT / Blitz, 2=Support / Mech */
  float cp;               /* Command Points 0..16 */
  float cmd_abil_cd;      /* Mark Vehicle (Soviet 8CP) / Stuka CAS (Ostheer 8CP) cooldown */
  float callin_cd[3];     /* cooldowns for doctrinal units 12, 13, 14 */

  int prod_q_unit[SIM_MAX_QUEUE];
  float prod_q_rem[SIM_MAX_QUEUE];
  int prod_q_len;

  SimSquad sq[SIM_MAX_SQUADS];
  Coh2MacroState macro;
  float ctx[MAC_CTX_DIM];

  /* FOW memory of recently seen enemy units (decays over time) */
  float seen_enemy_roles[10];
  float enemy_near_hq;
  bool saving_big_mp;
  bool saving_heal_mp;   /* Dedicated Ostheer HQ-Medics reserve flag (NEVER triggers hold_for_armor!) */
  bool reinf_gate_open;  /* tracks last macro out[19] > -0.25f so closed gate never deadlocks HQ hold! */

  /* Match telemetry for shaped fitness & diagnostics */
  float dmg_dealt;
  float dmg_taken;
  int squads_killed;
  int squads_lost;
  int vehicles_killed;
  int vehicles_lost;
  int tanks_built;
  int med_tanks_built;   /* Turreted workhorse/heavy tanks: SOV T-34/76, T-34/85 | GER P4, CmdP4, Panther, Tiger */
  int su76_built;        /* Micro-heavy casemate SU-76 count */
  int at_guns_built;
  int hmg_built;
  int early_hmg_built;   /* HMGs completed with sim_sec <= 300s (detects true double-MG42/Maxim openers!) */
  float phase_done_sec[COH2_NUM_BLDGS];
  float bldg_done_sec[COH2_NUM_BLDGS];
  float first_at_sec;
  float first_med_tank_sec;
  int bldgs_killed;
  int bldgs_lost;
  int pts_captured;
  int abilities_used;
  int cmd_callins_done;
  int recrews_done;
  int reinforces_done;
  int retreats_done;
  float peak_fuel;
  float fuel_earned;
  int ord_cap_vp;
  int ord_cap_fuel;
  int ord_cap_terr;
  int ord_hold_cover;
  float vp_lead_integral;
  float resource_spend_eff;
  float tech_reached;
  Coh2MoeUsage moe_usage;
} SimPlayer;

typedef struct {
  bool active;
  int faction;
  int unit_idx;
  float x, z;
} SimDropWeapon;

typedef struct {
  const Coh2Map *map;
  /* Per-match mutable terrain layer (destructible cover, blast craters 'C', collapsed garrisons) */
  char dyn_grid[SIM_MAX_GRID][SIM_MAX_GRID];
  uint8_t cover_hp[SIM_MAX_GRID][SIM_MAX_GRID];
  SimPlayer p[2];
  int pt_owner[SIM_MAX_PTS];     /* -1=neutral, 0=p0, 1=p1 */
  int pt_cap_owner[SIM_MAX_PTS]; /* -1=none, 0=p0, 1=p1 owner of neutral pt_cap progress */
  float pt_cap[SIM_MAX_PTS];     /* 0..1 progress for pt_owner / pt_cap_owner */
  int pt_capping_side[SIM_MAX_PTS];
  bool pt_in_supply[2][SIM_MAX_PTS];
  bool vis_enemy[2][SIM_MAX_SQUADS];  /* AI strategic visibility (includes Relic AI fow_cheat for planning) */
  bool vis_combat[2][SIM_MAX_SQUADS]; /* Authentic SimEngine TrueSight FOW + reveal_fow_on_fire for weapon firing! */
  int gar_owner[SIM_MAX_GARS];   /* -1=empty, 0/1 */
  int gar_squad[SIM_MAX_GARS];   /* squad index */
  float gar_hp[SIM_MAX_GARS];    /* destructible garrison building HP (480 HP) */
  bool gar_destroyed[SIM_MAX_GARS];
  SimDropWeapon drops[SIM_MAX_DROPS]; /* abandoned team weapons (HMG/Mortar/AT) for recrew! */
  float base_mg_cd[2][3];
  int model_micro_period;        /* ticks between model micro decisions (1..4 ticks = 0.5s..2.0s live DR!) */
  float expert_ramp;             /* 0..1 ADC curriculum ramp for Expert training (1.0f = full 100% Expert AI!) */
  int terrain_changes;           /* telemetry: cover destroyed + craters formed */
  int gars_destroyed;            /* telemetry: collapsed garrison buildings */
  int tick;
  float sim_sec;
  int winner;                    /* -1=no winner, 0=p0, 1=p1 */
  int end_reason;
  SimRng rng;
} SimState;

typedef struct {
  int winner;                    /* -1=draw or truncated; check end_reason */
  int end_reason;
  float sim_sec;
  float vp[2];
  int squads_killed[2];
  int squads_lost[2];
  int vehicles_killed[2];
  int med_tanks_built[2];
  int at_guns_built[2];
  int hmg_built[2];
  int early_hmg_built[2];
  int phase_reached[2];
  int bldg_reached[2];
  float phase_done_sec[2][COH2_NUM_BLDGS];
  float bldg_done_sec[2][COH2_NUM_BLDGS];
  float first_at_sec[2];
  float first_med_tank_sec[2];
  int ai_personality[2];
  int micro_period;
  int pts_captured[2];
  int retreats_done[2];
  int reinforces_done[2];
  int cmd_callins_done[2];
  int recrews_done[2];
  int terrain_changes;
  int gars_destroyed;
  float tech_reached[2];
  float fuel_earned[2];
  float peak_fuel[2];
  int upg_heal[2];
  int upg_snare[2];
  float dmg_dealt[2];
  float moe_balance[2];
  uint32_t mac_hits[2][MAC_EXPERTS];
  uint32_t mic_hits[2][MIC_EXPERTS];
  float fitness[2];              /* rich shaped + terminal fitness for ES/RL */
} SimResult;

/* Fast 4m-grid TrueSight LOS / direct-fire blocker raycast (intact 'G' buildings & '#' cliffs block LOS!) */
static inline bool sim_has_los(const SimState *st, float x1, float z1, float x2, float z2) {
  const Coh2Map *m = st->map;
  int gx0 = map_gx(m, x1), gz0 = map_gz(m, z1);
  int gx1 = map_gx(m, x2), gz1 = map_gz(m, z2);
  int dx = abs(gx1 - gx0), dz = abs(gz1 - gz0);
  int steps = dx > dz ? dx : dz;
  if (steps <= 1) return true;
  float fx = (float)gx0 + 0.5f, fz = (float)gz0 + 0.5f;
  float sx = (float)(gx1 - gx0) / (float)steps;
  float sz = (float)(gz1 - gz0) / (float)steps;
  for (int k = 1; k < steps; ++k) {
    fx += sx; fz += sz;
    int gx = (int)fx, gz = (int)fz;
    if (gx < 0 || gx >= m->gw || gz < 0 || gz >= m->gh) continue;
    char c = st->dyn_grid[gz][gx];
    if (c == '#' || c == 'G') return false;
  }
  return true;
}

/* Dynamic terrain deformation: HE shells destroy sandbags/walls and create omnidirectional crater cover 'C'! */
static inline void sim_deform_terrain(SimState *st, float wx, float wz, float explosive_power) {
  if (explosive_power < 18.0f) return;
  const Coh2Map *m = st->map;
  int gx = map_gx(m, wx), gz = map_gz(m, wz);
  char c = st->dyn_grid[gz][gx];
  if (c == 'H' || c == 'L' || c == 'C') {
    int dmg = (int)(explosive_power * 0.75f);
    if (dmg >= (int)st->cover_hp[gz][gx]) {
      if (c == 'H') {
        st->dyn_grid[gz][gx] = 'L'; /* Heavy wall blows into light rubble cover */
        st->cover_hp[gz][gx] = 60;
      } else {
        st->dyn_grid[gz][gx] = '.'; /* Light cover / crater obliterated */
        st->cover_hp[gz][gx] = 0;
      }
      st->terrain_changes++;
    } else {
      st->cover_hp[gz][gx] = (uint8_t)(st->cover_hp[gz][gx] - dmg);
    }
  } else if ((c == '.' || c == 'R') && explosive_power >= 45.0f) {
    /* High-explosive impact creates shell crater ('C' = omnidirectional light cover!) */
    st->dyn_grid[gz][gx] = 'C';
    st->cover_hp[gz][gx] = 75;
    st->terrain_changes++;
  }
}

/* Step a squad toward target (tx, tz) using precomputed map-node flow fields when heading to a node,
   plus a local perpendicular wall-gap heuristic when direct paths hit '#' cliffs/walls.
   Identical movement kernel for CTRL_LNN_MOE and CTRL_BUILTIN_AI (local heuristic, not full RelicCoH2 A*). */
static inline void sim_move_toward(SimState *st, SimSquad *s, float tx, float tz,
                                   int flow_node, float speed, float dt, bool reverse, bool can_crush) {
  const Coh2Map *m = st->map;
  float vx = tx - s->x, vz = tz - s->z;
  float d = sqrtf(vx * vx + vz * vz);
  if (d < 1.2f) return;

  float step_x = vx / d, step_z = vz / d;
  int gx = map_gx(m, s->x), gz = map_gz(m, s->z);

  /* If no explicit flow_node (e.g. team weapons, combat move, flank), check if '#' blocks straight path within 28m */
  int use_node = flow_node;
  if (use_node < 0 && d > 10.0f) {
    bool line_blocked = false;
    float check_d = fminf(d, 28.0f);
    for (float r = 4.0f; r <= check_d + 0.1f; r += 4.0f) {
      int px = map_gx(m, s->x + step_x * r), pz = map_gz(m, s->z + step_z * r);
      if (st->dyn_grid[pz][px] == '#') { line_blocked = true; break; }
    }
    if (line_blocked) {
      int total_nodes = m->n_pts + 2;
      int best_ni = -1;
      float best_nd = 1e9f;
      for (int ni = 0; ni < total_nodes; ++ni) {
        if (m->flow_dist[ni][gz][gx] >= 60000u) continue;
        float nwx = (ni < m->n_pts) ? m->pts[ni].x : m->hq_x[ni - m->n_pts];
        float nwz = (ni < m->n_pts) ? m->pts[ni].z : m->hq_z[ni - m->n_pts];
        float nd = sim_dist(nwx, nwz, tx, tz);
        if (nd < best_nd) { best_nd = nd; best_ni = ni; }
      }
      if (best_ni >= 0 && best_nd < d * 0.90f) use_node = best_ni;
    }
  }

  if (use_node >= 0 && use_node < m->n_pts + 2 && d > 10.0f) {
    uint16_t cur_d = m->flow_dist[use_node][gz][gx];
    int bx = gx, bz = gz;
    uint16_t best_d = cur_d;
    static const int d8[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
    for (int k = 0; k < 8; ++k) {
      int dx = d8[k][0], dz = d8[k][1];
      int nx = gx + dx, nz = gz + dz;
      if (nx < 0 || nx >= m->gw || nz < 0 || nz >= m->gh) continue;
      if (st->dyn_grid[nz][nx] == '#') continue;
      /* Prevent diagonal corner-clipping into '#' walls */
      if (dx != 0 && dz != 0 && (st->dyn_grid[gz][nx] == '#' || st->dyn_grid[nz][gx] == '#')) continue;
      uint16_t nd = m->flow_dist[use_node][nz][nx];
      if (nd < best_d) { best_d = nd; bx = nx; bz = nz; }
    }
    if (bx != gx || bz != gz) {
      float wx = map_cx(m, bx) - s->x, wz = map_cz(m, bz) - s->z;
      float wd = sqrtf(wx * wx + wz * wz);
      if (wd > 0.1f) { step_x = wx / wd; step_z = wz / wd; }
    }
  }

  /* Road speed bonus (+15%) */
  float spd = speed;
  if (st->dyn_grid[gz][gx] == 'R') spd *= 1.15f;
  if (s->engine_crit_t > 0.0f) spd *= 0.52f;
  if (reverse) spd *= 0.72f;

  float nx = s->x + step_x * spd * dt;
  float nz = s->z + step_z * spd * dt;
  int ngx = map_gx(m, nx), ngz = map_gz(m, nz);
  if (st->dyn_grid[ngz][ngx] != '#') {
    s->x = nx; s->z = nz;
    /* Tanks / armored vehicles crush fences & sandbags ('L')! */
    if (can_crush && st->dyn_grid[ngz][ngx] == 'L') {
      st->dyn_grid[ngz][ngx] = '.';
      st->cover_hp[ngz][ngx] = 0;
      st->terrain_changes++;
    }
  } else {
    /* Local wall-gap escape: scan both perpendicular directions along obstacle to find nearest passable opening! */
    float px = -step_z, pz = step_x;
    int best_dir = 0;
    for (int r = 1; r <= 14 && best_dir == 0; ++r) {
      float off = (float)r * 4.0f;
      int ax1 = map_gx(m, s->x + px * off), az1 = map_gz(m, s->z + pz * off);
      int ax1f = map_gx(m, s->x + px * off + step_x * 4.5f), az1f = map_gz(m, s->z + pz * off + step_z * 4.5f);
      int ax2 = map_gx(m, s->x - px * off), az2 = map_gz(m, s->z - pz * off);
      int ax2f = map_gx(m, s->x - px * off + step_x * 4.5f), az2f = map_gz(m, s->z - pz * off + step_z * 4.5f);
      bool ok1 = (st->dyn_grid[az1][ax1] != '#' && st->dyn_grid[az1f][ax1f] != '#');
      bool ok2 = (st->dyn_grid[az2][ax2] != '#' && st->dyn_grid[az2f][ax2f] != '#');
      if (ok1 && ok2) {
        /* Tie-break toward whichever side is closer to (tx, tz) */
        float d1 = sim_dist(s->x + px * off, s->z + pz * off, tx, tz);
        float d2 = sim_dist(s->x - px * off, s->z - pz * off, tx, tz);
        best_dir = (d1 <= d2) ? 1 : -1;
      } else if (ok1) best_dir = 1;
      else if (ok2) best_dir = -1;
    }
    bool moved = false;
    if (best_dir != 0) {
      int dirs[2] = { best_dir, -best_dir };
      for (int di = 0; di < 2 && !moved; ++di) {
        float sx2 = s->x + (float)dirs[di] * px * spd * dt;
        float sz2 = s->z + (float)dirs[di] * pz * spd * dt;
        int gx2 = map_gx(m, sx2), gz2 = map_gz(m, sz2);
        if (st->dyn_grid[gz2][gx2] != '#') {
          s->x = sx2; s->z = sz2;
          step_x = (float)dirs[di] * px; step_z = (float)dirs[di] * pz;
          moved = true;
        }
      }
    }
    if (!moved) {
      int ngx1 = map_gx(m, nx), ngz0 = map_gz(m, s->z);
      int ngx0 = map_gx(m, s->x), ngz1 = map_gz(m, nz);
      if (st->dyn_grid[ngz0][ngx1] != '#') s->x = nx;
      else if (st->dyn_grid[ngz1][ngx0] != '#') s->z = nz;
    }
  }
  float move_ang = atan2f(step_z, step_x);
  if (!reverse) s->facing = move_ang;
  else s->facing = sim_wrap_angle(move_ang + SIM_PI); /* Keep front armor pointed opposite reverse direction! */
}

/* Recompute territory supply connectivity via BFS from each player's HQ node */
static void sim_update_supply(SimState *st) {
  const Coh2Map *m = st->map;
  int q[SIM_MAX_PTS + 2];
  for (int side = 0; side < 2; ++side) {
    for (int i = 0; i < m->n_pts; ++i) st->pt_in_supply[side][i] = false;
    if (!st->p[side].bldg_built[0] || st->p[side].bldg_hp[0] <= 0.0f) continue; /* Dead HQ provides no supply! */
    bool vis[SIM_MAX_PTS + 2];
    memset(vis, 0, sizeof(vis));
    int hqn = m->hq_node[st->p[side].hq_side];
    int head = 0, tail = 0;
    vis[hqn] = true;
    q[tail++] = hqn;
    while (head < tail) {
      int u = q[head++];
      for (int e = 0; e < m->n_edges; ++e) {
        int v = -1;
        if (m->edge_u[e] == u) v = m->edge_v[e];
        else if (m->edge_v[e] == u) v = m->edge_u[e];
        if (v < 0 || v >= m->n_pts || vis[v]) continue;
        if (m->pts[v].kind != PT_VICTORY && st->pt_owner[v] == side) {
          vis[v] = true;
          st->pt_in_supply[side][v] = true;
          q[tail++] = v;
        }
      }
    }
  }
}

/* Forward declaration for ability damage helper */
static void sim_apply_damage_ex(SimState *st, int atk_side, SimSquad *atk, int def_side, SimSquad *def,
                                float dmg, float aoe_rad, float supp_add, bool credit_stats);
static inline void sim_apply_damage(SimState *st, int atk_side, SimSquad *atk, int def_side, SimSquad *def,
                                    float dmg, float aoe_rad, float supp_add) {
  sim_apply_damage_ex(st, atk_side, atk, def_side, def, dmg, aoe_rad, supp_add, true);
}

static void sim_refresh_visibility(SimState *st) {
  const Coh2Map *m = st->map;
  for (int viewer = 0; viewer < 2; ++viewer) {
    const SimPlayer *vp = &st->p[viewer];
    const SimPlayer *ep = &st->p[1 - viewer];
    bool cheat = (vp->ctrl_type == CTRL_BUILTIN_AI && COH2_AI_DIFFS[vp->ai_diff].fow_cheat);
    float hqx = m->hq_x[vp->hq_side], hqz = m->hq_z[vp->hq_side];
    for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
      const SimSquad *es = &ep->sq[j];
      if (!es->alive) { st->vis_enemy[viewer][j] = false; st->vis_combat[viewer][j] = false; continue; }
      bool seen = (es->marked_t > 0.0f);
      float dx0 = es->x - hqx, dz0 = es->z - hqz;
      if (!seen && vp->bldg_built[0] && vp->bldg_hp[0] > 0.0f && dx0 * dx0 + dz0 * dz0 <= 55.0f * 55.0f) seen = true;
      if (!seen) {
        for (int i = 0; i < m->n_pts; ++i) {
          if (st->pt_owner[i] == viewer) {
            float dx = es->x - m->pts[i].x, dz = es->z - m->pts[i].z;
            if (dx * dx + dz * dz <= 28.0f * 28.0f) { seen = true; break; }
          }
        }
      }
      if (!seen) {
        for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
          const SimSquad *s = &vp->sq[i];
          if (!s->alive) continue;
          float r = COH2_UNITS[vp->faction][s->unit_idx].sight;
          /* Authentic CoH2 reveal_fow_on_fire: firing tanks/HMGs/AT-guns reveal themselves through FOW! */
          if (es->reveal_t > 0.0f && r < 64.0f) r = 64.0f;
          float dx = es->x - s->x, dz = es->z - s->z;
          if (dx * dx + dz * dz <= r * r && sim_has_los(st, s->x, s->z, es->x, es->z)) {
            seen = true; break;
          }
        }
      }
      st->vis_combat[viewer][j] = seen;
      st->vis_enemy[viewer][j] = cheat || seen;
    }
  }
}

static inline bool sim_is_enemy_visible(const SimState *st, int viewer, int enemy_sq_idx) {
  return st->vis_enemy[viewer][enemy_sq_idx] && st->p[1 - viewer].sq[enemy_sq_idx].alive;
}
static inline bool sim_is_enemy_combat_visible(const SimState *st, int viewer, int enemy_sq_idx) {
  return st->vis_combat[viewer][enemy_sq_idx] && st->p[1 - viewer].sq[enemy_sq_idx].alive;
}

static inline void sim_sync_squad_avg_hp(SimSquad *s, int is_vehicle) {
  if (is_vehicle) {
    s->model_hp[0] = s->cur_model_hp;
    return;
  }
  if (s->n_models <= 0) { s->cur_model_hp = 0.0f; return; }
  int cnt = (s->n_models > 6) ? 6 : s->n_models;
  float sum = 0.0f;
  for (int i = 0; i < cnt; ++i) sum += s->model_hp[i];
  s->cur_model_hp = sum / (float)cnt;
}

static int sim_spawn_squad(SimState *st, int side, int unit_idx) {
  SimPlayer *pl = &st->p[side];
  const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][unit_idx];
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (!pl->sq[i].alive) {
      SimSquad *s = &pl->sq[i];
      memset(s, 0, sizeof(*s));
      s->alive = true;
      s->unit_idx = unit_idx;
      float hqx = st->map->hq_x[pl->hq_side], hqz = st->map->hq_z[pl->hq_side];
      float dir = (hqx > 0.0f) ? -1.0f : 1.0f;
      s->x = hqx + dir * (8.0f + srng_f01(&st->rng) * 8.0f);
      s->z = hqz + (srng_f01(&st->rng) - 0.5f) * 14.0f;
      s->facing = (dir > 0.0f) ? 0.0f : SIM_PI;
      s->n_models = u->n_models;
      s->cur_model_hp = u->hp_model;
      for (int m_i = 0; m_i < u->n_models && m_i < 6; ++m_i) s->model_hp[m_i] = u->hp_model;
      s->garrison_id = -1;
      s->target_pt = -1;
      s->target_enemy = -1;
      if (u->role == ROLE_AT_GUN) {
        pl->at_guns_built++;
        if (pl->first_at_sec < 0.0f) pl->first_at_sec = st->sim_sec;
      } else if (u->role == ROLE_HMG) {
        pl->hmg_built++;
        if (st->sim_sec <= 300.0f) pl->early_hmg_built++;
      }
      if (u->is_vehicle) {
        pl->tanks_built++;
        if (pl->faction == COH2_FAC_SOVIET) {
          if (unit_idx == 10 || unit_idx == 14) {
            pl->med_tanks_built++; /* T-34/76 & T-34/85 */
            if (pl->first_med_tank_sec < 0.0f) pl->first_med_tank_sec = st->sim_sec;
          } else if (unit_idx == 9) pl->su76_built++; /* SU-76 */
        } else {
          if (unit_idx == 9 || unit_idx == 11 || unit_idx == 13 || unit_idx == 14) {
            pl->med_tanks_built++;
            if (pl->first_med_tank_sec < 0.0f) pl->first_med_tank_sec = st->sim_sec;
          }
        }
      }
      return i;
    }
  }
  return -1;
}

static float sim_squad_combat_power(int faction, const SimSquad *s) {
  if (!s->alive || s->retreating) return 0.0f;
  const Coh2UnitSpec *u = &COH2_UNITS[faction][s->unit_idx];
  float frac = u->is_vehicle
               ? (s->cur_model_hp / u->hp_model)
               : (((float)s->n_models / (float)u->n_models) * (0.55f + 0.45f * (s->cur_model_hp / u->hp_model)));
  float base = (u->mp * 0.008f + u->fuel * 0.045f) * (1.0f + 0.12f * s->vet);
  if (s->suppression >= 0.70f) base *= 0.25f;
  else if (s->suppression >= 0.25f) base *= 0.60f;
  return base * frac;
}

/* Fast local threat estimator for Relic AI threat-map avoidance (should_update_threat_map) */
static float sim_threat_at(const SimState *st, int side, float wx, float wz) {
  const SimPlayer *en = &st->p[1 - side];
  float thr = 0.0f;
  for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
    if (!sim_is_enemy_combat_visible(st, side, j)) continue;
    const SimSquad *es = &en->sq[j];
    float d = sim_dist(wx, wz, es->x, es->z);
    if (d < 46.0f) {
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      float w = sim_squad_combat_power(en->faction, es);
      if (eu->role == ROLE_HMG || eu->is_vehicle) w *= 1.45f;
      thr += w * (1.0f - d / 55.0f);
    }
  }
  return thr;
}

/* Compute side popcap (authentic 100 popcap for all tiers so ULTRA = pure 2x Expert resource nightmare!) */
static inline float sim_player_pop_cap(const SimPlayer *pl) {
  (void)pl;
  return SIM_POP_CAP;
}

/* Cast Commander Off-Map Ability: Soviet Mark Vehicle (8CP, 60 Muni) / Ostheer Stuka CAS (8CP, 120 Muni) */
static bool sim_try_commander_ability(SimState *st, int side) {
  SimPlayer *pl = &st->p[side];
  SimPlayer *en = &st->p[1 - side];
  if (!pl->cmd_available || pl->cp < 8.0f || pl->cmd_abil_cd > 0.0f) return false;

  if (pl->faction == COH2_FAC_SOVIET) {
    /* Guards Motor Coordination: Mark Vehicle (abilities:272, 60 Muni, 35s +35% dmg + FOW reveal) */
    if (pl->muni < 60.0f) return false;
    int best_v = -1;
    float best_val = -1.0f;
    for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
      if (!sim_is_enemy_visible(st, side, j)) continue;
      const SimSquad *es = &en->sq[j];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      if (!eu->is_vehicle || es->marked_t > 4.0f) continue;
      float val = eu->hp_model + eu->armor_front * 2.0f + es->cur_model_hp;
      if (val > best_val) { best_val = val; best_v = j; }
    }
    if (best_v < 0) return false;
    pl->muni -= 60.0f;
    pl->cmd_abil_cd = 65.0f;
    en->sq[best_v].marked_t = 35.0f;
    pl->abilities_used++;
    pl->cmd_callins_done++;
    return true;
  } else {
    /* Ostheer Spearhead/CAS: Stuka Close Air Support strike (120 Muni, heavy anti-armor + HE strafe!) */
    if (pl->muni < 120.0f) return false;
    int best_t = -1;
    float best_val = -1.0f;
    for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
      if (!sim_is_enemy_visible(st, side, j)) continue;
      const SimSquad *es = &en->sq[j];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      float val = eu->is_vehicle ? (eu->hp_model + eu->armor_front * 2.5f) : (260.0f + (eu->is_team_weapon ? 180.0f : 0.0f));
      /* Bonus if multiple enemy squads are clustered near target */
      for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
        if (k != j && en->sq[k].alive && sim_dist(es->x, es->z, en->sq[k].x, en->sq[k].z) < 16.0f) val += 140.0f;
      }
      if (val > best_val) { best_val = val; best_t = j; }
    }
    if (best_t < 0) return false;
    pl->muni -= 120.0f;
    pl->cmd_abil_cd = 80.0f;
    SimSquad *tgt = &en->sq[best_t];
    float tx = tgt->x, tz = tgt->z;
    const Coh2UnitSpec *tu = &COH2_UNITS[en->faction][tgt->unit_idx];
    float primary_dmg = tu->is_vehicle ? 210.0f : 115.0f;
    sim_apply_damage(st, side, NULL, 1 - side, tgt, primary_dmg, 3.0f, 0.45f);
    sim_deform_terrain(st, tx, tz, 110.0f);
    /* Splash nearby targets in strafe corridor */
    for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
      if (k == best_t || !en->sq[k].alive) continue;
      float sd = sim_dist(tx, tz, en->sq[k].x, en->sq[k].z);
      if (sd <= 14.0f) {
        const Coh2UnitSpec *ku = &COH2_UNITS[en->faction][en->sq[k].unit_idx];
        sim_apply_damage(st, side, NULL, 1 - side, &en->sq[k], ku->is_vehicle ? 110.0f : 75.0f, 2.0f, 0.35f);
      }
    }
    pl->abilities_used++;
    pl->cmd_callins_done++;
    return true;
  }
}

static int sim_find_best_point_ex(const SimState *st, int side, int sq_idx, float sx, float sz,
                                  int mode, bool use_model_scorer) {
  const Coh2Map *m = st->map;
  int enemy = 1 - side;
  /* FOW-clean visible threat avoidance for BOTH Built-in AI (Hard+) and LNN-MoE (1:1 with live_bridge.py!) */
  bool use_threat = (st->p[side].ctrl_type == CTRL_LNN_MOE) ||
                    (st->p[side].ctrl_type == CTRL_BUILTIN_AI && COH2_AI_DIFFS[st->p[side].ai_diff].threat_avoid);
  int best = -1;
  float best_score = -1e9f;
  const SimPlayer *self_pl = &st->p[side];
  const SimPlayer *en_pl = &st->p[enemy];
  /* Precompute safest HQ-side target Fuel point for Supply-Chain ORD_CAP_FUEL! */
  int tgt_fuel = -1;
  float hqx_f = m->hq_x[self_pl->hq_side], hqz_f = m->hq_z[self_pl->hq_side];
  float ehqx_f = m->hq_x[en_pl->hq_side], ehqz_f = m->hq_z[en_pl->hq_side];
  int hqn_f = m->hq_node[self_pl->hq_side];
  int ehqn_f = m->hq_node[en_pl->hq_side];
  if (mode == ORD_CAP_FUEL) {
    float best_fd = 1e9f;
    for (int i = 0; i < m->n_pts; ++i) {
      if (m->pts[i].kind != PT_FUEL) continue;
      if (st->pt_owner[i] == side && st->pt_in_supply[side][i]) continue; /* already owned & supplied */
      float fd = sim_dist(hqx_f, hqz_f, m->pts[i].x, m->pts[i].z)
               - 0.55f * sim_dist(ehqx_f, ehqz_f, m->pts[i].x, m->pts[i].z);
      if (fd < best_fd) { best_fd = fd; tgt_fuel = i; }
    }
  }
  int vp_own_cnt = 0, vp_en_cnt = 0;
  bool scorer_active = use_model_scorer && (self_pl->ctrl_type == CTRL_LNN_MOE) &&
                       (self_pl->model != NULL) && (sq_idx >= 0 && sq_idx < SIM_MAX_SQUADS);
  if (scorer_active) {
    for (int i = 0; i < m->n_pts; ++i) {
      if (m->pts[i].kind == PT_VICTORY) {
        if (st->pt_owner[i] == side) vp_own_cnt++;
        else if (st->pt_owner[i] == enemy) vp_en_cnt++;
      }
    }
  }
  bool is_ai_side = (self_pl->ctrl_type == CTRL_BUILTIN_AI);
  for (int i = 0; i < m->n_pts; ++i) {
    int owner = st->pt_owner[i];
    bool enemy_capping = is_ai_side && (st->pt_capping_side[i] == enemy);
    if (owner == side && !enemy_capping) continue; /* Model side is 100% FOW-clean (no global pt_capping_side leak!) */
    /* v5.1 Strict Point-Type Separation + Supply-Chain Fuel Capping (1:1 with live_bridge.py!):
       ORD_CAP_VP ONLY targets Victory Points.
       ORD_CAP_FUEL chains HQ -> connecting Territory -> Fuel so captured Fuel is ALWAYS in supply!
       ORD_CAP_TERRITORY targets non-VP Territory / Munition / Fuel sectors! */
    if (mode == ORD_CAP_VP && m->pts[i].kind != PT_VICTORY) continue;
    if (mode == ORD_CAP_FUEL && m->pts[i].kind == PT_VICTORY) continue;
    if (mode == ORD_CAP_TERRITORY && m->pts[i].kind == PT_VICTORY) continue;
    if (mode == ORD_CAP_CUTOFF && m->pts[i].kind == PT_VICTORY) continue;

    float d = sim_dist(sx, sz, m->pts[i].x, m->pts[i].z);
    float sc = -d * 0.015f;
    if (owner == enemy) sc += 0.9f; /* denying enemy is huge */
    if (enemy_capping) sc += 1.5f;
    float thr = use_threat ? sim_threat_at(st, side, m->pts[i].x, m->pts[i].z) : 0.0f;
    /* Multi-squad point de-confliction: spread out on uncontested points, but allow 2-3 squads to reinforce contested VPs! */
    int allies_on = 0;
    for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
      if (self_pl->sq[k].alive && !self_pl->sq[k].retreating && self_pl->sq[k].target_pt == i &&
          !COH2_UNITS[self_pl->faction][self_pl->sq[k].unit_idx].is_team_weapon &&
          sim_dist(self_pl->sq[k].x, self_pl->sq[k].z, sx, sz) > 1.0f) {
        allies_on++;
      }
    }
    if ((mode == ORD_CAP_VP || (mode == ORD_CAP_FUEL && i == tgt_fuel)) && thr >= 1.5f) {
      /* Contested VP or own home Fuel: allow 2 squads to concentrate firepower instead of feeding 1v3 or abandoning Fuel! */
      sc -= (allies_on >= 2) ? (2.4f * (float)(allies_on - 1)) : (0.35f * (float)allies_on);
    } else {
      sc -= 2.8f * (float)allies_on;
    }
    if (use_threat) {
      /* Authentic Relic threat-map avoidance: back-cap undefended terr sectors, but don't permanently abandon VPs or home Fuel! */
      float thr_scale = (mode == ORD_CAP_VP || (mode == ORD_CAP_FUEL && i == tgt_fuel)) ? 0.22f : 0.65f;
      sc -= fminf(5.0f, thr * thr_scale);
    }
    bool adj_sup = false, on_corr = false, adj_ehq = false;
    int deg = 0;
    if (mode == ORD_CAP_FUEL || scorer_active) {
      for (int e = 0; e < m->n_edges; ++e) {
        int nb = -1;
        if (m->edge_u[e] == i) nb = m->edge_v[e];
        else if (m->edge_v[e] == i) nb = m->edge_u[e];
        if (nb >= 0) {
          deg++;
          if (nb == hqn_f || (nb < m->n_pts && st->pt_in_supply[side][nb])) adj_sup = true;
          if (nb == ehqn_f) adj_ehq = true;
        }
      }
    } else if (mode == ORD_CAP_CUTOFF) {
      for (int e = 0; e < m->n_edges; ++e) {
        if (m->edge_u[e] == i || m->edge_v[e] == i) {
          deg++;
          int o = (m->edge_u[e] == i) ? m->edge_v[e] : m->edge_u[e];
          if (o == ehqn_f) adj_ehq = true;
        }
      }
    }
    float d_hi = sim_dist(hqx_f, hqz_f, m->pts[i].x, m->pts[i].z);
    float d_to_f = 0.0f;
    if (tgt_fuel >= 0) {
      float d_hf = sim_dist(hqx_f, hqz_f, m->pts[tgt_fuel].x, m->pts[tgt_fuel].z);
      d_to_f = sim_dist(m->pts[i].x, m->pts[i].z, m->pts[tgt_fuel].x, m->pts[tgt_fuel].z);
      on_corr = (d_hi + d_to_f <= d_hf * 1.42f);
    }
    if (mode == ORD_CAP_VP) {
      sc += 6.0f;
    } else if (mode == ORD_CAP_FUEL) {
      /* Supply-Chain Fuel Capping: connect HQ -> corridor Territory -> Fuel so Fuel produces +7/min immediately! */
      if (i == tgt_fuel && adj_sup) sc += 10.5f;
      else if (adj_sup && on_corr) sc += 8.6f - 0.008f * d_to_f;
      else if (adj_sup && m->pts[i].kind == PT_TERRITORY) sc += 5.8f;
      else if (m->pts[i].kind == PT_FUEL) sc += 4.2f;
      else sc += (m->pts[i].kind == PT_TERRITORY) ? 2.2f : 0.4f;
    } else if (mode == ORD_CAP_CUTOFF) {
      /* Points adjacent to enemy HQ sector or connecting enemy fuel are top cutoff targets */
      if (owner == enemy && adj_ehq) sc += 5.5f;
      if (owner == enemy && deg >= 3) sc += 2.5f;
    } else {
      sc += (m->pts[i].kind == PT_MUNITION) ? 2.8f : ((m->pts[i].kind == PT_TERRITORY) ? 2.5f : 1.5f);
    }
    /* Model-Only Learnable Per-Point Residual Scorer (NEVER applied to CTRL_BUILTIN_AI; 1:1 with live_bridge.py!) */
    if (scorer_active) {
      float pf[PT_FEAT];
      pf[0]  = (m->pts[i].kind == PT_VICTORY) ? 1.0f : 0.0f;
      pf[1]  = (m->pts[i].kind == PT_FUEL) ? 1.0f : 0.0f;
      pf[2]  = (m->pts[i].kind == PT_MUNITION) ? 1.0f : 0.0f;
      pf[3]  = (owner == enemy) ? 1.0f : ((owner == side) ? -1.0f : 0.0f);
      pf[4]  = coh2_clampf(d / 250.0f, 0.0f, 2.0f);
      pf[5]  = coh2_clampf(d_hi / 250.0f, 0.0f, 2.0f);
      pf[6]  = coh2_clampf(sim_dist(ehqx_f, ehqz_f, m->pts[i].x, m->pts[i].z) / 250.0f, 0.0f, 2.0f);
      pf[7]  = adj_sup ? 1.0f : 0.0f;
      pf[8]  = ((i == tgt_fuel && adj_sup) || (adj_sup && on_corr)) ? 1.0f : 0.0f;
      pf[9]  = (owner == enemy && adj_ehq) ? 1.0f : ((owner == enemy && deg >= 3) ? 0.5f : 0.0f);
      pf[10] = coh2_clampf(thr / 4.0f, 0.0f, 2.0f);
      pf[11] = coh2_clampf((float)allies_on / 3.0f, 0.0f, 2.0f);
      pf[12] = coh2_clampf((self_pl->vp - en_pl->vp) / SIM_START_VP, -1.0f, 1.0f);
      pf[13] = (float)(vp_own_cnt - vp_en_cnt) / 3.0f;
      pf[14] = (mode == ORD_CAP_VP) ? 1.0f : ((mode == ORD_CAP_FUEL) ? -1.0f : 0.0f);
      pf[15] = (mode == ORD_CAP_CUTOFF) ? 1.0f : ((mode == ORD_CAP_TERRITORY) ? 0.5f : 0.0f);
      sc += coh2_point_score_residual(self_pl->model, self_pl->sq[sq_idx].brain.h, pf);
    }
    if (sc > best_score) { best_score = sc; best = i; }
  }
  /* Fallback: if all points of this kind are already owned, hold/patrol nearest matching point (NEVER steal Fuel from VP!) */
  if (best < 0) {
    for (int i = 0; i < m->n_pts; ++i) {
      bool ok = (mode == ORD_CAP_VP) ? (m->pts[i].kind == PT_VICTORY)
                                     : (m->pts[i].kind != PT_VICTORY);
      if (!ok) continue;
      float d = sim_dist(sx, sz, m->pts[i].x, m->pts[i].z);
      float sc = -d;
      if (sc > best_score) { best_score = sc; best = i; }
    }
  }
  return best;
}

typedef struct {
  int n;
  int pt_idx[SIM_MAX_PTS];
  float base_sc[SIM_MAX_PTS];
  float pf[SIM_MAX_PTS][PT_FEAT];
  float total_sc[SIM_MAX_PTS];
  int fallback_pt;
} SimPointCands;

/* Collect legal point candidates + base rule scores + 16 FOW-clean PT_SCORER features for CTRL_LNN_MOE.
   Shared 1:1 between deterministic evaluation (argmax) and differentiable PPO point policy (softmax)! */
static void sim_collect_point_cands(const SimState *st, int side, int sq_idx, float sx, float sz,
                                    int mode, SimPointCands *out_pc) {
  const Coh2Map *m = st->map;
  int enemy = 1 - side;
  const SimPlayer *self_pl = &st->p[side];
  const SimPlayer *en_pl = &st->p[enemy];
  memset(out_pc, 0, sizeof(*out_pc));
  out_pc->fallback_pt = -1;

  int tgt_fuel = -1;
  float hqx_f = m->hq_x[self_pl->hq_side], hqz_f = m->hq_z[self_pl->hq_side];
  float ehqx_f = m->hq_x[en_pl->hq_side], ehqz_f = m->hq_z[en_pl->hq_side];
  int hqn_f = m->hq_node[self_pl->hq_side];
  int ehqn_f = m->hq_node[en_pl->hq_side];
  if (mode == ORD_CAP_FUEL) {
    float best_fd = 1e9f;
    for (int i = 0; i < m->n_pts; ++i) {
      if (m->pts[i].kind != PT_FUEL) continue;
      if (st->pt_owner[i] == side && st->pt_in_supply[side][i]) continue;
      float fd = sim_dist(hqx_f, hqz_f, m->pts[i].x, m->pts[i].z)
               - 0.55f * sim_dist(ehqx_f, ehqz_f, m->pts[i].x, m->pts[i].z);
      if (fd < best_fd) { best_fd = fd; tgt_fuel = i; }
    }
  }
  int vp_own_cnt = 0, vp_en_cnt = 0;
  for (int i = 0; i < m->n_pts; ++i) {
    if (m->pts[i].kind == PT_VICTORY) {
      if (st->pt_owner[i] == side) vp_own_cnt++;
      else if (st->pt_owner[i] == enemy) vp_en_cnt++;
    }
  }
  bool scorer_active = (self_pl->ctrl_type == CTRL_LNN_MOE) && (self_pl->model != NULL) &&
                       (sq_idx >= 0 && sq_idx < SIM_MAX_SQUADS);

  for (int i = 0; i < m->n_pts; ++i) {
    int owner = st->pt_owner[i];
    if (owner == side) continue; /* Model side is 100% FOW-clean (no global pt_capping_side leak!) */
    if (mode == ORD_CAP_VP && m->pts[i].kind != PT_VICTORY) continue;
    if (mode == ORD_CAP_FUEL && m->pts[i].kind == PT_VICTORY) continue;
    if (mode == ORD_CAP_TERRITORY && m->pts[i].kind == PT_VICTORY) continue;
    if (mode == ORD_CAP_CUTOFF && m->pts[i].kind == PT_VICTORY) continue;

    float d = sim_dist(sx, sz, m->pts[i].x, m->pts[i].z);
    float sc = -d * 0.015f;
    if (owner == enemy) sc += 0.9f;
    float thr = sim_threat_at(st, side, m->pts[i].x, m->pts[i].z);
    int allies_on = 0;
    for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
      if (self_pl->sq[k].alive && !self_pl->sq[k].retreating && self_pl->sq[k].target_pt == i &&
          !COH2_UNITS[self_pl->faction][self_pl->sq[k].unit_idx].is_team_weapon &&
          sim_dist(self_pl->sq[k].x, self_pl->sq[k].z, sx, sz) > 1.0f) {
        allies_on++;
      }
    }
    if ((mode == ORD_CAP_VP || (mode == ORD_CAP_FUEL && i == tgt_fuel)) && thr >= 1.5f) {
      sc -= (allies_on >= 2) ? (2.4f * (float)(allies_on - 1)) : (0.35f * (float)allies_on);
    } else {
      sc -= 2.8f * (float)allies_on;
    }
    float thr_scale = (mode == ORD_CAP_VP || (mode == ORD_CAP_FUEL && i == tgt_fuel)) ? 0.22f : 0.65f;
    sc -= fminf(5.0f, thr * thr_scale);

    bool adj_sup = false, on_corr = false, adj_ehq = false;
    int deg = 0;
    for (int e = 0; e < m->n_edges; ++e) {
      int nb = -1;
      if (m->edge_u[e] == i) nb = m->edge_v[e];
      else if (m->edge_v[e] == i) nb = m->edge_u[e];
      if (nb >= 0) {
        deg++;
        if (nb == hqn_f || (nb < m->n_pts && st->pt_in_supply[side][nb])) adj_sup = true;
        if (nb == ehqn_f) adj_ehq = true;
      }
    }
    float d_hi = sim_dist(hqx_f, hqz_f, m->pts[i].x, m->pts[i].z);
    float d_to_f = 0.0f;
    if (tgt_fuel >= 0) {
      float d_hf = sim_dist(hqx_f, hqz_f, m->pts[tgt_fuel].x, m->pts[tgt_fuel].z);
      d_to_f = sim_dist(m->pts[i].x, m->pts[i].z, m->pts[tgt_fuel].x, m->pts[tgt_fuel].z);
      on_corr = (d_hi + d_to_f <= d_hf * 1.42f);
    }
    if (mode == ORD_CAP_VP) {
      sc += 6.0f;
    } else if (mode == ORD_CAP_FUEL) {
      if (i == tgt_fuel && adj_sup) sc += 10.5f;
      else if (adj_sup && on_corr) sc += 8.6f - 0.008f * d_to_f;
      else if (adj_sup && m->pts[i].kind == PT_TERRITORY) sc += 5.8f;
      else if (m->pts[i].kind == PT_FUEL) sc += 4.2f;
      else sc += (m->pts[i].kind == PT_TERRITORY) ? 2.2f : 0.4f;
    } else if (mode == ORD_CAP_CUTOFF) {
      if (owner == enemy && adj_ehq) sc += 5.5f;
      if (owner == enemy && deg >= 3) sc += 2.5f;
    } else {
      sc += (m->pts[i].kind == PT_MUNITION) ? 2.8f : ((m->pts[i].kind == PT_TERRITORY) ? 2.5f : 1.5f);
    }

    int ci = out_pc->n++;
    out_pc->pt_idx[ci] = i;
    out_pc->base_sc[ci] = sc;
    float *pf = out_pc->pf[ci];
    pf[0]  = (m->pts[i].kind == PT_VICTORY) ? 1.0f : 0.0f;
    pf[1]  = (m->pts[i].kind == PT_FUEL) ? 1.0f : 0.0f;
    pf[2]  = (m->pts[i].kind == PT_MUNITION) ? 1.0f : 0.0f;
    pf[3]  = (owner == enemy) ? 1.0f : ((owner == side) ? -1.0f : 0.0f);
    pf[4]  = coh2_clampf(d / 250.0f, 0.0f, 2.0f);
    pf[5]  = coh2_clampf(d_hi / 250.0f, 0.0f, 2.0f);
    pf[6]  = coh2_clampf(sim_dist(ehqx_f, ehqz_f, m->pts[i].x, m->pts[i].z) / 250.0f, 0.0f, 2.0f);
    pf[7]  = adj_sup ? 1.0f : 0.0f;
    pf[8]  = ((i == tgt_fuel && adj_sup) || (adj_sup && on_corr)) ? 1.0f : 0.0f;
    pf[9]  = (owner == enemy && adj_ehq) ? 1.0f : ((owner == enemy && deg >= 3) ? 0.5f : 0.0f);
    pf[10] = coh2_clampf(thr / 4.0f, 0.0f, 2.0f);
    pf[11] = coh2_clampf((float)allies_on / 3.0f, 0.0f, 2.0f);
    pf[12] = coh2_clampf((self_pl->vp - en_pl->vp) / SIM_START_VP, -1.0f, 1.0f);
    pf[13] = (float)(vp_own_cnt - vp_en_cnt) / 3.0f;
    pf[14] = (mode == ORD_CAP_VP) ? 1.0f : ((mode == ORD_CAP_FUEL) ? -1.0f : 0.0f);
    pf[15] = (mode == ORD_CAP_CUTOFF) ? 1.0f : ((mode == ORD_CAP_TERRITORY) ? 0.5f : 0.0f);
    float res = scorer_active ? coh2_point_score_residual(self_pl->model, self_pl->sq[sq_idx].brain.h, pf) : 0.0f;
    out_pc->total_sc[ci] = sc + res;
  }
  if (out_pc->n == 0) {
    float best_sc = -1e9f;
    for (int i = 0; i < m->n_pts; ++i) {
      bool ok = (mode == ORD_CAP_VP) ? (m->pts[i].kind == PT_VICTORY) : (m->pts[i].kind != PT_VICTORY);
      if (!ok) continue;
      float sc = -sim_dist(sx, sz, m->pts[i].x, m->pts[i].z);
      if (sc > best_sc) { best_sc = sc; out_pc->fallback_pt = i; }
    }
  }
}

static inline int sim_find_best_point(const SimState *st, int side, float sx, float sz, int mode) {
  return sim_find_best_point_ex(st, side, -1, sx, sz, mode, false);
}
static inline int sim_find_best_point_model(const SimState *st, int side, int sq_idx, int mode) {
  const SimSquad *s = &st->p[side].sq[sq_idx];
  SimPointCands pc;
  sim_collect_point_cands(st, side, sq_idx, s->x, s->z, mode, &pc);
  if (pc.n == 0) return pc.fallback_pt;
  int best = pc.pt_idx[0];
  float best_sc = pc.total_sc[0];
  for (int c = 1; c < pc.n; ++c) {
    if (pc.total_sc[c] > best_sc) { best_sc = pc.total_sc[c]; best = pc.pt_idx[c]; }
  }
  return best;
}

static inline bool sim_queue_has_room(const SimPlayer *pl, int producer) {
  if (pl->prod_q_len >= SIM_MAX_QUEUE) return false;
  int n = 0;
  for (int k = 0; k < pl->prod_q_len; ++k)
    if (COH2_UNITS[pl->faction][pl->prod_q_unit[k]].req_bldg == producer) n++;
  return n < SIM_QUEUE_PER_PRODUCER;
}

/* Authentic CoH2 Ostheer 2-step tech helper: Step 1 = HQ Battle Phase research (no Pioneer needed, persistent!),
   Step 2 = Production building construction (only building cost, zero double-charging on rebuild!). */
static inline bool sim_tech_needs_phase(const SimPlayer *pl, int tier) {
  return (pl->faction == COH2_FAC_GERMAN && tier >= 2 && tier < COH2_NUM_BLDGS && !pl->phase_unlocked[tier]);
}
static inline float sim_tech_need_mp(const SimPlayer *pl, int tier) {
  const Coh2BldgSpec *b = &COH2_BLDGS[pl->faction][tier];
  return sim_tech_needs_phase(pl, tier) ? b->phase_mp : b->mp;
}
static inline float sim_tech_need_fuel(const SimPlayer *pl, int tier) {
  const Coh2BldgSpec *b = &COH2_BLDGS[pl->faction][tier];
  return sim_tech_needs_phase(pl, tier) ? b->phase_fuel : b->fuel;
}
static inline bool sim_unit_tier_unlocked(const SimPlayer *pl, const Coh2UnitSpec *u) {
  if (u->req_tier <= 0) return true;
  if (pl->faction == COH2_FAC_GERMAN) return pl->phase_unlocked[u->req_tier];
  return pl->bldg_built[u->req_tier];
}

/* One FIFO per tech producer + independent HQ Battle Phase research timer. */
static void sim_advance_production(SimState *st, int side, float dt) {
  SimPlayer *pl = &st->p[side];
  if (pl->phase_researching >= 2 && pl->phase_researching < COH2_NUM_BLDGS &&
      pl->bldg_built[0] && pl->bldg_hp[0] > 0.0f) {
    pl->phase_rem -= dt;
    if (pl->phase_rem <= 0.0f) {
      int pt = pl->phase_researching;
      pl->phase_unlocked[pt] = true;
      pl->phase_researching = 0;
      pl->phase_rem = 0.0f;
      if (pl->phase_done_sec[pt] < 0.0f) pl->phase_done_sec[pt] = st->sim_sec;
      if ((float)pt - 0.5f > pl->tech_reached) pl->tech_reached = (float)pt - 0.5f;
    }
  }
  unsigned advanced = 0;
  int keep = 0;
  for (int k = 0; k < pl->prod_q_len; ++k) {
    int uid = pl->prod_q_unit[k];
    int producer = COH2_UNITS[pl->faction][uid].req_bldg;
    if (!pl->bldg_built[producer] || pl->bldg_hp[producer] <= 0.0f) continue;
    float remaining = pl->prod_q_rem[k];
    if (!(advanced & (1u << producer))) {
      advanced |= 1u << producer;
      remaining -= dt;
      if (remaining <= 0.0f) { sim_spawn_squad(st, side, uid); continue; }
    }
    pl->prod_q_unit[keep] = uid;
    pl->prod_q_rem[keep++] = remaining;
  }
  pl->prod_q_len = keep;
}

static bool sim_try_queue_unit(SimState *st, int side, int uidx) {
  SimPlayer *pl = &st->p[side];
  if (uidx < 0 || uidx >= COH2_NUM_UNITS) return false;
  const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][uidx];
  if (!u->is_callin && !sim_queue_has_room(pl, u->req_bldg)) return false;
  if (uidx >= 12 && !pl->cmd_available) return false;
  if (!pl->bldg_built[u->req_bldg] || pl->bldg_hp[u->req_bldg] <= 0.0f) return false;
  if (!sim_unit_tier_unlocked(pl, u)) return false;
  if (pl->cp < (float)u->req_cp) return false;
  if (u->is_callin && uidx >= 12 && pl->callin_cd[uidx - 12] > 0.0f) return false;
  if (pl->mp < u->mp || pl->fuel < u->fuel || pl->muni < u->muni) return false;

  /* Authentic CoH2 unique cap: max 1 Command Panzer IV and max 1 Tiger I on field at a time! */
  if (pl->faction == COH2_FAC_GERMAN && (uidx == 13 || uidx == 14)) {
    for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
      if (pl->sq[i].alive && pl->sq[i].unit_idx == uidx) return false;
    }
  }

  /* Compute projected popcap including queued units */
  float max_pop = sim_player_pop_cap(pl);
  float qpop = pl->pop_used;
  for (int i = 0; i < pl->prod_q_len; ++i) qpop += COH2_UNITS[pl->faction][pl->prod_q_unit[i]].pop;
  if (qpop + u->pop > max_pop) return false;
  /* Check free squad slot */
  int alive_cnt = 0;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) if (pl->sq[i].alive) alive_cnt++;
  if (alive_cnt + pl->prod_q_len >= SIM_MAX_SQUADS) return false;

  pl->mp -= u->mp;
  pl->fuel -= u->fuel;
  pl->muni -= u->muni;
  pl->resource_spend_eff += (u->mp + u->fuel * 3.0f);

  if (u->is_callin) {
    /* Off-map Commander Call-in arrives directly from map HQ edge without blocking building queues! */
    sim_spawn_squad(st, side, uidx);
    if (uidx >= 12) {
      float cd = (u->role == ROLE_HEAVY_TANK) ? 95.0f : (u->is_vehicle ? 60.0f : 42.0f);
      if (pl->ctrl_type == CTRL_BUILTIN_AI && pl->ai_diff == AI_DIFF_ULTRA) cd *= 0.65f;
      pl->callin_cd[uidx - 12] = cd;
    }
    pl->cmd_callins_done++;
    return true;
  }

  pl->prod_q_unit[pl->prod_q_len] = uidx;
  pl->prod_q_rem[pl->prod_q_len] = u->build_sec;
  pl->prod_q_len++;
  if (uidx >= 12) pl->cmd_callins_done++; /* e.g. doctrinal T-34/85 built at Tank Depot! */
  return true;
}

static bool sim_try_start_building(SimState *st, int side, int tier) {
  SimPlayer *pl = &st->p[side];
  if (tier < 1 || tier >= COH2_NUM_BLDGS) return false;
  if (pl->bldg_built[tier] || pl->bldg_in_progress[tier]) return false;
  const Coh2BldgSpec *b = &COH2_BLDGS[pl->faction][tier];

  /* Authentic Ostheer Step 1: Independent HQ Battle Phase 2/3/4 research (45s/60s/60s, no Pioneer required, never lost on building death!) */
  if (sim_tech_needs_phase(pl, tier)) {
    if (!pl->bldg_built[0] || pl->bldg_hp[0] <= 0.0f) return false;
    if (pl->phase_researching != 0) return false;
    if (tier > 2 && !pl->phase_unlocked[tier - 1]) return false;
    if (pl->mp < b->phase_mp || pl->fuel < b->phase_fuel) return false;
    pl->mp -= b->phase_mp;
    pl->fuel -= b->phase_fuel;
    pl->phase_researching = tier;
    pl->phase_rem = b->phase_sec;
    pl->resource_spend_eff += (b->phase_mp + b->phase_fuel * 3.0f);
    return true;
  }

  /* Step 2: Production building construction (Ostheer only checks phase_unlocked[tier], allowing skipping prior buildings & cheap rebuilds!) */
  if (pl->faction == COH2_FAC_GERMAN) {
    if (tier >= 2 && !pl->phase_unlocked[tier]) return false;
  } else if (pl->ctrl_type == CTRL_LNN_MOE) {
    if (tier == 1) return false; /* live SCAR proposes T2 -> T3 -> T4 directly */
    if (tier == 3 && !pl->bldg_built[2]) return false;
    if (tier == 4 && !pl->bldg_built[3]) return false;
  } else {
    /* Authentic tank_depot_mp.rgd prerequisite: Soviet T4 ALWAYS requires T3 motorpool_mp for AI too! */
    if (tier == 3 && !(pl->bldg_built[1] || pl->bldg_built[2])) return false;
    if (tier == 4 && !pl->bldg_built[3]) return false;
  }
  if (pl->mp < b->mp || pl->fuel < b->fuel) return false;

  /* Pick alive non-retreating engineer/pioneer CLOSEST to HQ so builders don't walk across enemy fire! */
  float hqx = st->map->hq_x[pl->hq_side], hqz = st->map->hq_z[pl->hq_side];
  int eng = -1;
  float best_d = 1e9f;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (pl->sq[i].alive && !pl->sq[i].retreating &&
        COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role == ROLE_ENG &&
        pl->sq[i].build_task_tier == 0) {
      float d = sim_dist(pl->sq[i].x, pl->sq[i].z, hqx, hqz);
      if (d < best_d) { best_d = d; eng = i; }
    }
  }
  if (eng < 0) return false; /* Must have an engineer/pioneer to construct base tech buildings! */

  pl->mp -= b->mp;
  pl->fuel -= b->fuel;
  pl->bldg_in_progress[tier] = true;
  pl->sq[eng].build_task_tier = tier;
  pl->sq[eng].build_prog = 0.0f;
  pl->sq[eng].garrison_id = -1;
  pl->resource_spend_eff += (b->mp + b->fuel * 3.0f);
  return true;
}

/* ============================================================================
   1. Neural Model Macro + Micro Decision Engine (100% FOW-clean Player View)
      Factored into reusable obs/mask/execute helpers shared 1:1 with C11 PPO!
   ============================================================================ */
typedef struct {
  int role_cnt[10];
  int alive_sq;
  float seen_armor;
} SimMacroCtx;

static void sim_build_macro_obs(SimState *st, int side, float x[MAC_IN], SimMacroCtx *mc) {
  SimPlayer *pl = &st->p[side];
  SimPlayer *en = &st->p[1 - side];
  const Coh2Map *m = st->map;
  memset(x, 0, sizeof(float) * MAC_IN);
  memset(mc, 0, sizeof(*mc));

  x[0] = coh2_clampf(pl->mp / 500.0f, 0.0f, 2.5f);
  x[1] = coh2_clampf(pl->fuel / 150.0f, 0.0f, 2.5f);
  x[2] = coh2_clampf(pl->muni / 150.0f, 0.0f, 2.5f);
  x[3] = coh2_clampf(pl->mp_income / 300.0f, 0.0f, 2.0f);
  x[4] = coh2_clampf(pl->fuel_income / 40.0f, 0.0f, 2.0f);
  x[5] = coh2_clampf(pl->muni_income / 50.0f, 0.0f, 2.0f);
  x[6] = pl->pop_used / SIM_POP_CAP;
  x[7] = pl->vp / SIM_START_VP;
  x[8] = en->vp / SIM_START_VP;
  x[9] = (pl->vp - en->vp) / SIM_START_VP;
  x[10] = coh2_clampf(st->sim_sec / 1200.0f, 0.0f, 2.0f);

  int vp_tot = 0, vp_own = 0, vp_en = 0;
  int f_tot = 0, f_own = 0, mu_tot = 0, mu_own = 0, t_tot = 0, t_own = 0, cutoff_cnt = 0;
  for (int i = 0; i < m->n_pts; ++i) {
    if (m->pts[i].kind == PT_VICTORY) {
      vp_tot++;
      if (st->pt_owner[i] == side) vp_own++;
      else if (st->pt_owner[i] == 1 - side) vp_en++;
    } else {
      t_tot++;
      if (st->pt_owner[i] == side) {
        t_own++;
        if (!st->pt_in_supply[side][i]) cutoff_cnt++;
      }
      if (m->pts[i].kind == PT_FUEL) { f_tot++; if (st->pt_owner[i] == side) f_own++; }
      if (m->pts[i].kind == PT_MUNITION) { mu_tot++; if (st->pt_owner[i] == side) mu_own++; }
    }
  }
  x[11] = (float)vp_own / (float)(vp_tot ? vp_tot : 1);
  x[12] = (float)vp_en / (float)(vp_tot ? vp_tot : 1);
  x[13] = (float)t_own / (float)(t_tot ? t_tot : 1);
  x[14] = (float)f_own / (float)(f_tot ? f_tot : 1);
  x[15] = (float)mu_own / (float)(mu_tot ? mu_tot : 1);
  x[16] = coh2_clampf((float)cutoff_cnt / 3.0f, 0.0f, 1.0f);

  for (int t = 1; t < COH2_NUM_BLDGS; ++t) {
    float tv = pl->bldg_built[t] ? 1.0f : (pl->bldg_in_progress[t] ? 0.5f : 0.0f);
    if (tv == 0.0f && pl->faction == COH2_FAC_GERMAN && t >= 2) {
      tv = pl->phase_unlocked[t] ? 0.35f : (pl->phase_researching == t ? 0.15f : 0.0f);
    }
    x[16 + t] = tv;
  }

  int dmg_sq = 0, missing_models = 0;
  float own_pwr = 0.0f;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    const SimSquad *s = &pl->sq[i];
    if (!s->alive) continue;
    mc->alive_sq++;
    const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];
    mc->role_cnt[u->role]++;
    own_pwr += sim_squad_combat_power(pl->faction, s);
    if (!u->is_vehicle) {
      missing_models += (u->n_models - s->n_models);
      if (s->retreating || s->n_models < u->n_models) dmg_sq++;
    } else if (s->cur_model_hp < u->hp_model * 0.75f) {
      dmg_sq++;
    }
  }
  /* Count currently queued units in role_cnt (matches live_bridge.py pending_prod, prevents ENG:4 over-queueing!) */
  for (int q = 0; q < pl->prod_q_len; ++q) {
    mc->role_cnt[COH2_UNITS[pl->faction][pl->prod_q_unit[q]].role]++;
  }
  for (int r = 0; r < 9; ++r) x[21 + r] = coh2_clampf((float)mc->role_cnt[r] / 4.0f, 0.0f, 2.0f);
  x[30] = (float)dmg_sq / (float)(mc->alive_sq ? mc->alive_sq : 1);
  x[31] = coh2_clampf((float)missing_models / 10.0f, 0.0f, 2.0f);
  x[32] = fminf(1.0f, (float)pl->prod_q_len / SIM_QUEUE_OBS_SCALE);

  /* Update FOW-clean enemy army estimate */
  for (int r = 0; r < 10; ++r) pl->seen_enemy_roles[r] *= 0.96f;
  float en_pwr = 0.0f;
  float hq_threat = 0.0f;
  float hqx = m->hq_x[pl->hq_side], hqz = m->hq_z[pl->hq_side];
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    const SimSquad *es = &en->sq[i];
    if (!sim_is_enemy_visible(st, side, i)) continue;
    const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
    if (pl->seen_enemy_roles[eu->role] < 4.0f) pl->seen_enemy_roles[eu->role] += 0.35f;
    en_pwr += sim_squad_combat_power(en->faction, es);
    if (sim_dist(hqx, hqz, es->x, es->z) < 95.0f) hq_threat += 0.5f;
  }
  pl->enemy_near_hq = coh2_clampf(hq_threat, 0.0f, 2.0f);
  x[33] = (own_pwr - en_pwr) / (own_pwr + en_pwr + 4.0f);
  for (int r = 0; r < 8; ++r) x[34 + r] = coh2_clampf(pl->seen_enemy_roles[r + 1] / 3.0f, 0.0f, 2.0f);
  x[42] = pl->enemy_near_hq;
  x[43] = (float)(vp_own - vp_en) / 3.0f;
  x[44] = pl->mp > 380.0f ? 1.0f : 0.0f;
  x[45] = pl->fuel > 75.0f ? 1.0f : 0.0f;
  x[46] = pl->global_upg_snare ? 1.0f : 0.0f;
  x[47] = pl->global_upg_heal ? 1.0f : 0.0f;
  /* v3 Commander & Enemy Armor Telemetry (MAC_IN = 52) */
  x[48] = coh2_clampf(pl->cp / 12.0f, 0.0f, 1.5f);
  x[49] = (pl->cmd_available && pl->cp >= 2.0f) ? 1.0f : 0.0f;
  x[50] = (pl->cmd_available && pl->cp >= 8.0f && pl->cmd_abil_cd <= 0.0f &&
           pl->muni >= (pl->faction == COH2_FAC_SOVIET ? 60.0f : 120.0f)) ? 1.0f : 0.0f;
  mc->seen_armor = pl->seen_enemy_roles[ROLE_LIGHT_VEH] + pl->seen_enemy_roles[ROLE_MED_TANK] +
                   pl->seen_enemy_roles[ROLE_TD] + pl->seen_enemy_roles[ROLE_HEAVY_TANK];
  x[51] = coh2_clampf(mc->seen_armor / 3.0f, 0.0f, 2.0f);
}

/* Check legality of auxiliary Macro gates (out[19..22]) so PPO only computes gradients on active decisions */
static bool sim_macro_can_cmd_abil(const SimState *st, int side) {
  const SimPlayer *pl = &st->p[side];
  const SimPlayer *en = &st->p[1 - side];
  if (!pl->cmd_available || pl->cp < 8.0f || pl->cmd_abil_cd > 0.0f) return false;
  if (pl->faction == COH2_FAC_SOVIET) {
    if (pl->muni < 60.0f) return false;
    for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
      if (!sim_is_enemy_visible(st, side, j)) continue;
      if (COH2_UNITS[en->faction][en->sq[j].unit_idx].is_vehicle && en->sq[j].marked_t <= 4.0f) return true;
    }
    return false;
  } else {
    if (pl->muni < 120.0f) return false;
    for (int j = 0; j < SIM_MAX_SQUADS; ++j) if (sim_is_enemy_visible(st, side, j)) return true;
    return false;
  }
}

static bool sim_macro_can_upgrade(const SimState *st, int side) {
  const SimPlayer *pl = &st->p[side];
  int alive_sq = 0, inf_cnt = 0;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (pl->sq[i].alive) {
      alive_sq++;
      if (COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role == ROLE_INF) inf_cnt++;
    }
  }
  if (alive_sq < 3) return false;
  float heal_mp = (pl->faction == COH2_FAC_SOVIET) ? 200.0f : 150.0f;
  float heal_mu = (pl->faction == COH2_FAC_SOVIET) ? 0.0f   : 60.0f;
  float snar_mp = (pl->faction == COH2_FAC_SOVIET) ? 150.0f : 100.0f;
  /* Never starve building our 1st-2nd frontline infantry squad on early HQ upgrades! */
  if (!pl->global_upg_heal && pl->mp >= heal_mp && pl->muni >= heal_mu &&
      st->sim_sec > 150.0f && (inf_cnt >= 2 || pl->mp >= 380.0f) && (alive_sq >= 4 || pl->mp >= 320.0f)) return true;
  /* Authentic CoH2: only Soviet has HQ AT-Grenade Package; Ostheer Panzerfaust unlocks automatically with T1! */
  if (pl->faction == COH2_FAC_SOVIET && !pl->global_upg_snare && pl->mp >= snar_mp && pl->fuel >= 15.0f &&
      st->sim_sec > 200.0f && inf_cnt >= 2 && alive_sq >= 4) return true;
  float min_wep_muni = (pl->faction == COH2_FAC_GERMAN && !pl->global_upg_heal && st->sim_sec > 120.0f) ? 120.0f : 60.0f;
  if (pl->muni >= min_wep_muni) {
    int eng_upg = 0;
    for (int i = 0; i < SIM_MAX_SQUADS; ++i)
      if (pl->sq[i].alive && pl->sq[i].has_upgrade && COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role == ROLE_ENG) eng_upg++;
    for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
      const SimSquad *s = &pl->sq[i];
      if (!s->alive || s->has_upgrade) continue;
      int role = COH2_UNITS[pl->faction][s->unit_idx].role;
      if (role == ROLE_ENG && !(eng_upg >= 2 || (eng_upg >= 1 && pl->muni < 85.0f))) return true;
      if (role == ROLE_INF && (pl->faction == COH2_FAC_GERMAN || s->unit_idx == 12 || pl->bldg_built[4])) return true;
    }
  }
  return false;
}

static void sim_macro_do_muni_weapons(SimState *st, int side) {
  SimPlayer *pl = &st->p[side];
  /* Reserve 60 Muni for Ostheer HQ Medics once t>120s so weapon upgrades never starve HQ healing! */
  float min_wep_muni = (pl->faction == COH2_FAC_GERMAN && !pl->global_upg_heal && st->sim_sec > 120.0f) ? 120.0f : 60.0f;
  if (pl->muni < min_wep_muni) return;
  int eng_upg = 0;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (pl->sq[i].alive && pl->sq[i].has_upgrade &&
        COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role == ROLE_ENG) eng_upg++;
  }
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    SimSquad *s = &pl->sq[i];
    if (!s->alive || s->has_upgrade) continue;
    int role = COH2_UNITS[pl->faction][s->unit_idx].role;
    if (role == ROLE_ENG) {
      if (eng_upg >= 2 || (eng_upg >= 1 && pl->muni < 85.0f)) continue;
      pl->muni -= 60.0f;
      s->has_upgrade = true;
      break;
    } else if (role == ROLE_INF && (pl->faction == COH2_FAC_GERMAN || s->unit_idx == 12 || pl->bldg_built[4])) {
      pl->muni -= (pl->faction == COH2_FAC_SOVIET && s->unit_idx != 12) ? 50.0f : 60.0f;
      s->has_upgrade = true;
      break;
    }
  }
}

static void sim_macro_do_upgrade(SimState *st, int side) {
  SimPlayer *pl = &st->p[side];
  int alive_sq = 0, inf_cnt = 0;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (pl->sq[i].alive) {
      alive_sq++;
      if (COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role == ROLE_INF) inf_cnt++;
    }
  }
  if (alive_sq < 3) return;
  float heal_mp = (pl->faction == COH2_FAC_SOVIET) ? 200.0f : 150.0f;
  float heal_mu = (pl->faction == COH2_FAC_SOVIET) ? 0.0f   : 60.0f;
  float snar_mp = (pl->faction == COH2_FAC_SOVIET) ? 150.0f : 100.0f;
  if (!pl->global_upg_heal && pl->mp >= heal_mp && pl->muni >= heal_mu &&
      st->sim_sec > 150.0f && (inf_cnt >= 2 || pl->mp >= 380.0f) && (alive_sq >= 4 || pl->mp >= 320.0f)) {
    pl->mp -= heal_mp; pl->muni -= heal_mu; pl->global_upg_heal = true;
  } else if (pl->faction == COH2_FAC_SOVIET && !pl->global_upg_snare && pl->mp >= snar_mp && pl->fuel >= 15.0f &&
             st->sim_sec > 200.0f && inf_cnt >= 2 && alive_sq >= 4) {
    pl->mp -= snar_mp; pl->fuel -= 15.0f; pl->global_upg_snare = true;
  } else {
    sim_macro_do_muni_weapons(st, side);
  }
}

typedef struct {
  uint32_t legal_mask;      /* bits 0..3 = tech T1..T4, bits 4..18 = unit 0..14 */
  uint32_t afford_mask;
  uint32_t anti_armor_mask;
  float scores[19];
  float biases[19];
  int n_legal;
} SimMacroCands;

static void sim_macro_build_cands(const SimState *st, int side, const float out[MAC_OUT],
                                  const SimMacroCtx *mc, bool save_fuel, SimMacroCands *cd) {
  const SimPlayer *pl = &st->p[side];
  memset(cd, 0, sizeof(*cd));
  /* Non-negative urgency amplifiers [0, +1.5]: individual out[0..18] control timing while preventing
     global negative saturation veto traps on T3/T4 tech buildings and anti-armor/tank production! */
  float tech_shift = 1.5f * coh2_sigmoidf(out[23]);
  float armor_shift = (mc->seen_armor > 0.1f) ? (1.5f * coh2_sigmoidf(out[24])) : 0.0f;
  bool has_idle_eng = false;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (pl->sq[i].alive && !pl->sq[i].retreating && pl->sq[i].build_task_tier == 0 &&
        COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role == ROLE_ENG) {
      has_idle_eng = true; break;
    }
  }

  for (int t = 1; t < COH2_NUM_BLDGS; ++t) {
    if (pl->bldg_built[t] || pl->bldg_in_progress[t]) continue;
    bool needs_phase = sim_tech_needs_phase(pl, t);
    if (needs_phase) {
      if (!pl->bldg_built[0] || pl->bldg_hp[0] <= 0.0f) continue;
      if (pl->phase_researching != 0) continue;
      if (t > 2 && !pl->phase_unlocked[t - 1]) continue;
    } else {
      if (!has_idle_eng) continue;
      if (pl->faction == COH2_FAC_GERMAN && t >= 2 && !pl->phase_unlocked[t]) continue;
      if (pl->faction == COH2_FAC_SOVIET) {
        if (t == 1) continue; /* Exact 1:1 alignment with live tech_construction_v4.scar (T2 -> T3 -> T4)! */
        if (t == 3 && !pl->bldg_built[2]) continue;
        if (t == 4 && !pl->bldg_built[3]) continue;
      }
    }
    float need_mp = sim_tech_need_mp(pl, t);
    float need_fuel = sim_tech_need_fuel(pl, t);
    bool afford = (pl->mp >= need_mp && pl->fuel >= need_fuel);
    /* Freeze MP for tech once Fuel is near-ready (Soviet T4 @72% prevents T-70 fuel leak; Ostheer T3 @75% smooths P4!) */
    float save_frac = (pl->faction == COH2_FAC_SOVIET && t == 4 && mc->alive_sq >= 4) ? 0.72f
                      : ((pl->faction == COH2_FAC_GERMAN && t == 3 && mc->alive_sq >= 4) ? 0.75f : 0.88f);
    bool saveable = (!afford && mc->alive_sq >= 3 && pl->fuel >= need_fuel * save_frac && pl->mp < 560.0f && need_mp <= 520.0f);
    if (afford || saveable) {
      int a = t - 1;
      float f_bonus = 0.0f;
      if (pl->faction == COH2_FAC_GERMAN && t == 1) {
        f_bonus = 2.5f; /* Ostheer MUST build T1 immediately to unlock Grenadiers/Mortar! */
      } else if (pl->faction == COH2_FAC_GERMAN && t == 4 && pl->med_tanks_built == 0 &&
                 mc->role_cnt[ROLE_MED_TANK] == 0 && pl->fuel < 210.0f) {
        f_bonus = -1.6f; /* Never let Phase 4 (35F) / T4 steal MP+Fuel from Ostheer's 1st Panzer IV! */
      } else if (pl->fuel >= need_fuel) {
        if (pl->faction == COH2_FAC_SOVIET && t == 2 && mc->alive_sq < 3) {
          f_bonus = 0.0f; /* Let Soviet open 1-2 Conscripts for early map/Fuel control before T2! */
        } else if (t >= 3 && mc->role_cnt[ROLE_INF] < 2 && pl->fuel < need_fuel + 45.0f) {
          f_bonus = 0.0f; /* Never freeze MP for T3/T4 while starved at 0-1 frontline infantry! */
        } else {
          f_bonus = (mc->alive_sq >= 4) ? fminf(5.5f, 1.4f + (pl->fuel - need_fuel) / 20.0f) : 0.8f;
        }
      } else if (mc->alive_sq >= 5 && mc->role_cnt[ROLE_INF] >= 2) {
        f_bonus = 0.6f; /* Hold MP cleanly once frontline infantry core (>=2) is established */
      }
      float bias = 0.4f + f_bonus;
      cd->legal_mask |= (1u << a);
      if (afford) cd->afford_mask |= (1u << a);
      cd->biases[a] = bias;
      cd->scores[a] = out[a] + bias + tech_shift;
      cd->n_legal++;
    }
  }

  for (int uid = 0; uid < COH2_NUM_UNITS; ++uid) {
    const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][uid];
    if (uid >= 12 && !pl->cmd_available) continue;
    if (!u->is_callin && !sim_queue_has_room(pl, u->req_bldg)) continue;
    if (!pl->bldg_built[u->req_bldg] || pl->bldg_hp[u->req_bldg] <= 0.0f) continue;
    if (!sim_unit_tier_unlocked(pl, u)) continue;
    if (pl->cp < (float)u->req_cp) continue;
    if (u->is_callin && uid >= 12 && pl->callin_cd[uid - 12] > 0.0f) continue;
    if (pl->faction == COH2_FAC_GERMAN && (uid == 13 || uid == 14)) {
      bool dup = false;
      for (int i = 0; i < SIM_MAX_SQUADS; ++i)
        if (pl->sq[i].alive && pl->sq[i].unit_idx == uid) { dup = true; break; }
      if (dup) continue;
    }
    if (save_fuel && u->fuel > 0.0f &&
        (u->req_bldg < 3 || (pl->faction == COH2_FAC_SOVIET && uid == 8 && !pl->bldg_built[4])) &&
        !u->is_callin) continue;
    if (pl->faction == COH2_FAC_SOVIET && uid == 9 && !pl->bldg_built[4]) continue;
    if (pl->faction == COH2_FAC_SOVIET && uid == 8 && pl->bldg_built[4]) continue;
    if (pl->faction == COH2_FAC_GERMAN && uid == 7 && pl->bldg_built[3]) continue;
    if (u->role == ROLE_ENG && mc->role_cnt[ROLE_ENG] >= 2) continue;
    /* Allow Elite Doctrinal Infantry (Guards Rifle / Stormtroopers, uid=12) up to 6 total inf (never locked out by 5 Cons/Grens!) */
    if (u->role == ROLE_INF && mc->role_cnt[ROLE_INF] >= (uid == 12 ? 6 : 5)) continue;
    if (uid == 12) {
      int elite_cnt = 0;
      for (int i = 0; i < SIM_MAX_SQUADS; ++i)
        if (pl->sq[i].alive && pl->sq[i].unit_idx == 12) elite_cnt++;
      if (elite_cnt >= 2) continue;
    }
    if (u->role == ROLE_HMG && mc->role_cnt[ROLE_HMG] >= (mc->role_cnt[ROLE_INF] >= 2 ? 2 : 1)) continue;
    if (u->role == ROLE_MORTAR && mc->role_cnt[ROLE_MORTAR] >= 2) continue;
    if (u->role == ROLE_AT_GUN && mc->role_cnt[ROLE_AT_GUN] >= (mc->seen_armor >= 1.2f ? 3 : 2)) continue;
    if (u->role == ROLE_AT_GUN && mc->role_cnt[ROLE_AT_GUN] >= 1 && mc->seen_armor < 0.1f && st->sim_sec < 360.0f) continue;
    if (u->role == ROLE_LIGHT_VEH && mc->role_cnt[ROLE_LIGHT_VEH] >= (((pl->faction == COH2_FAC_SOVIET && uid == 8) || (pl->faction == COH2_FAC_GERMAN && uid == 7)) ? 1 : 2)) continue;
    if (u->role == ROLE_HEAVY_TANK && mc->role_cnt[ROLE_HEAVY_TANK] >= 2) continue;
    if (pl->pop_used + u->pop > sim_player_pop_cap(pl)) continue;
    bool afford = (pl->mp >= u->mp && pl->fuel >= u->fuel && pl->muni >= u->muni);
    bool saveable = (!afford && (u->fuel < 70.0f || mc->alive_sq >= 3) &&
                     pl->fuel >= u->fuel && pl->muni >= u->muni && pl->mp < 660.0f && u->mp <= 650.0f);
    if (afford || saveable) {
      int a = 4 + uid;
      bool is_aa = (u->role == ROLE_AT_GUN || u->role == ROLE_TD || u->role == ROLE_MED_TANK || u->role == ROLE_HEAVY_TANK) &&
                   !(pl->faction == COH2_FAC_SOVIET && uid == 9);
      float bias = 0.0f;
      /* Zero-Engineer Lockout Fix, Pop=28 Starvation Rescue (NEVER delays 1st Maxim/MG42!), Reactive Zero-AT Defense & Combined Arms (1:1 with live_bridge.py!) */
      if (uid == 0 && mc->role_cnt[ROLE_ENG] == 0) {
        bias = 4.5f;
      } else if (uid == 1 && pl->faction == COH2_FAC_GERMAN && mc->role_cnt[ROLE_INF] == 0) {
        bias = 1.2f; /* Open 1st Grenadier after T1 (+2.5f) so Ostheer never stalls on 0-infantry double-MG42! */
      } else if (uid == 1 && mc->role_cnt[ROLE_INF] < 2 && mc->alive_sq >= 4) {
        bias = 1.4f; /* Rescue 1-infantry bleedout AFTER early HMG is already fielded! */
      } else if (u->role == ROLE_AT_GUN && mc->role_cnt[ROLE_AT_GUN] == 0 && mc->seen_armor >= 0.35f) {
        bias = 1.8f;
      } else if (u->role == ROLE_HMG && mc->role_cnt[ROLE_HMG] == 0 && mc->role_cnt[ROLE_INF] >= 3) {
        bias = 0.9f;
      } else if (!u->is_callin && u->role == ROLE_MORTAR && mc->role_cnt[ROLE_MORTAR] == 0 && mc->role_cnt[ROLE_INF] >= 3) {
        bias = 0.75f;
      } else if (pl->faction == COH2_FAC_SOVIET) {
        if (uid == 8) bias = -1.6f; /* Favor saving 70 Fuel -> T4 Tank Depot -> T-34/76 & T-34/85 over T-70! */
        else if (uid == 9) bias = -2.0f;
        else if (uid == 10) bias = 1.3f;
        else if (uid == 12) bias = 1.1f;
        else if (uid == 13) bias = 0.8f;
        else if (uid == 14) bias = 1.8f;
      } else {
        if (uid == 9) bias = 1.0f;
        else if (uid == 11) bias = 1.3f;
        else if (uid == 12) bias = 1.1f;
        else if (uid == 13) bias = 1.4f;
        else if (uid == 14) bias = 1.7f;
      }
      if ((u->role == ROLE_MED_TANK || u->role == ROLE_HEAVY_TANK) && pl->fuel >= u->fuel && mc->alive_sq >= 3) {
        bias += fminf(3.2f, 0.7f + (pl->fuel - u->fuel) / 35.0f);
      }
      cd->legal_mask |= (1u << a);
      if (afford) cd->afford_mask |= (1u << a);
      if (is_aa) cd->anti_armor_mask |= (1u << a);
      cd->biases[a] = bias;
      cd->scores[a] = out[a] + bias + (is_aa ? armor_shift : 0.0f);
      cd->n_legal++;
    }
  }
}

static bool sim_macro_can_reinforce(const SimState *st, int side, bool saving_big, bool saving_heal) {
  const SimPlayer *pl = &st->p[side];
  if (!pl->bldg_built[0] || pl->bldg_hp[0] <= 0.0f) return false;
  float hqx = st->map->hq_x[pl->hq_side], hqz = st->map->hq_z[pl->hq_side];
  /* Only tech/armor saving triggers hold_for_armor; Ostheer HQ-Medics saving NEVER blocks 2/4 reinforce! */
  bool hold_for_armor = saving_big && (pl->fuel >= 75.0f);
  bool saving_any = saving_big || saving_heal;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    const SimSquad *s = &pl->sq[i];
    if (!s->alive || s->reinf_timer > 0.0f) continue;
    const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];
    if (u->is_vehicle || s->n_models >= u->n_models) continue;
    if (hold_for_armor && s->n_models > 1) continue;
    /* Keep <=2 models reinforceable under saving_any (matches crit_depleted hold -> fixes Ostheer 2/4 HQ deadlock!) */
    if (saving_any && s->n_models > 2 && (float)s->n_models >= (float)u->n_models * 0.50f) continue;
    if (sim_dist(s->x, s->z, hqx, hqz) < 42.0f && pl->mp >= u->reinf_mp) return true;
  }
  return false;
}

static void sim_macro_do_reinforce(SimState *st, int side, bool saving_big, bool saving_heal) {
  SimPlayer *pl = &st->p[side];
  if (!pl->bldg_built[0] || pl->bldg_hp[0] <= 0.0f) return;
  float hqx = st->map->hq_x[pl->hq_side], hqz = st->map->hq_z[pl->hq_side];
  bool hold_for_armor = saving_big && (pl->fuel >= 75.0f);
  bool saving_any = saving_big || saving_heal;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    SimSquad *s = &pl->sq[i];
    if (!s->alive || s->reinf_timer > 0.0f) continue;
    const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];
    if (u->is_vehicle || s->n_models >= u->n_models) continue;
    if (hold_for_armor && s->n_models > 1) continue;
    /* Keep <=2 models reinforceable under saving_any (matches crit_depleted hold -> fixes Ostheer 2/4 HQ deadlock!) */
    if (saving_any && s->n_models > 2 && (float)s->n_models >= (float)u->n_models * 0.50f) continue;
    if (sim_dist(s->x, s->z, hqx, hqz) < 42.0f && pl->mp >= u->reinf_mp) {
      pl->mp -= u->reinf_mp;
      s->reinf_timer = u->reinf_sec;
      pl->reinforces_done++;
      pl->resource_spend_eff += u->reinf_mp;
    }
  }
}

static void sim_model_macro_step(SimState *st, int side, float dt_macro) {
  SimPlayer *pl = &st->p[side];
  float x[MAC_IN];
  SimMacroCtx mc;
  sim_build_macro_obs(st, side, x, &mc);

  float out[MAC_OUT];
  coh2_macro_step(pl->model, &pl->macro, x, dt_macro, out, &pl->moe_usage);
  for (int k = 0; k < MAC_CTX_DIM; ++k) pl->ctx[k] = tanhf(out[25 + k]);

  if (out[22] > -0.25f) sim_try_commander_ability(st, side);
  if (out[21] > -0.25f) sim_macro_do_upgrade(st, side);
  else if (pl->muni >= 95.0f) sim_macro_do_muni_weapons(st, side); /* Never float 500 Muni without MG42 LMG / DP-28 / Flame / Schreck! */

  bool save_fuel = (out[20] > 0.55f) && (pl->fuel < 150.0f) && (pl->mp < 480.0f);
  SimMacroCands cd;
  sim_macro_build_cands(st, side, out, &mc, save_fuel, &cd);

  int best_a = -1;
  float best_sc = -1e9f;
  for (int a = 0; a < 19; ++a) {
    if ((cd.legal_mask & (1u << a)) && cd.scores[a] > best_sc) {
      best_sc = cd.scores[a]; best_a = a;
    }
  }
  bool best_affordable = (best_a >= 0) && ((cd.afford_mask & (1u << best_a)) != 0);
  if (best_affordable) {
    if (best_a < 4) sim_try_start_building(st, side, best_a + 1);
    else sim_try_queue_unit(st, side, best_a - 4);
  }

  bool saving_big = (!best_affordable && best_a >= 0 &&
                     (best_a < 4 || COH2_UNITS[pl->faction][best_a - 4].fuel >= 70.0f ||
                      (best_a == 5 && mc.role_cnt[ROLE_INF] < 2)));
  /* Break Ostheer HQ-Medics reinforce-drain Catch-22 once 60 Muni is ready (kept separate from saving_big -> never triggers hold_for_armor!) */
  bool saving_heal = (pl->faction == COH2_FAC_GERMAN) && !pl->global_upg_heal &&
                     (st->sim_sec > 150.0f) && (mc.alive_sq >= 4) && (mc.role_cnt[ROLE_INF] >= 2) &&
                     (pl->muni >= 60.0f) && (pl->mp < 150.0f);
  pl->saving_big_mp = saving_big;
  pl->saving_heal_mp = saving_heal;
  pl->reinf_gate_open = (out[19] > -0.25f);

  if (pl->reinf_gate_open) sim_macro_do_reinforce(st, side, pl->saving_big_mp, pl->saving_heal_mp);
}

typedef struct {
  int vp_own_m, vp_en_m, vp_unowned_m, non_vp_unowned_m, cutoff_cnt_m;
  float vp_bal_m;
  float hqx, hqz, ehqx, ehqz;
  float ax_ux, ax_uz, axis_len;
  bool has_alive_eng;
  bool has_supplied_fuel;
} SimMicroFrame;

static void sim_micro_begin_frame(const SimState *st, int side, SimMicroFrame *mf) {
  const SimPlayer *pl = &st->p[side];
  const SimPlayer *en = &st->p[1 - side];
  const Coh2Map *m = st->map;
  memset(mf, 0, sizeof(*mf));
  mf->hqx = m->hq_x[pl->hq_side]; mf->hqz = m->hq_z[pl->hq_side];
  mf->ehqx = m->hq_x[en->hq_side]; mf->ehqz = m->hq_z[en->hq_side];
  float axis_dx = mf->ehqx - mf->hqx, axis_dz = mf->ehqz - mf->hqz;
  mf->axis_len = sqrtf(axis_dx * axis_dx + axis_dz * axis_dz) + 1e-4f;
  mf->ax_ux = axis_dx / mf->axis_len; mf->ax_uz = axis_dz / mf->axis_len;
  bool is_ai_side = (pl->ctrl_type == CTRL_BUILTIN_AI);
  for (int p = 0; p < m->n_pts; ++p) {
    bool en_capping = is_ai_side && (st->pt_capping_side[p] == 1 - side);
    if (m->pts[p].kind == PT_VICTORY) {
      if (st->pt_owner[p] == side) mf->vp_own_m++;
      else if (st->pt_owner[p] == 1 - side) mf->vp_en_m++;
      if (st->pt_owner[p] != side || en_capping) mf->vp_unowned_m++;
    } else {
      if (st->pt_owner[p] == side) {
        if (!st->pt_in_supply[side][p]) mf->cutoff_cnt_m++;
        else if (m->pts[p].kind == PT_FUEL) mf->has_supplied_fuel = true;
      }
      if (st->pt_owner[p] != side || en_capping) mf->non_vp_unowned_m++;
    }
  }
  mf->vp_bal_m = (float)(mf->vp_own_m - mf->vp_en_m) / 3.0f;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (pl->sq[i].alive && !pl->sq[i].retreating &&
        COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role == ROLE_ENG) {
      mf->has_alive_eng = true; break;
    }
  }
}

typedef struct {
  bool skip;
  float x[MIC_IN];
  int near_e;
  float near_ed;
  int near_dmg_veh;
  int near_drop;
  int gx, gz;
  uint16_t ord_mask;
  float ord_bias[12];
  bool abil_legal;
} SimMicroPrep;

static void sim_micro_prepare_squad_ex(SimState *st, int side, int sq_idx, const SimMicroFrame *mf, SimMicroPrep *mp, bool allow_skip) {
  SimPlayer *pl = &st->p[side];
  SimPlayer *en = &st->p[1 - side];
  const Coh2Map *m = st->map;
  SimSquad *s = &pl->sq[sq_idx];
  memset(mp, 0, sizeof(*mp));
  mp->near_e = -1; mp->near_ed = 1e9f; mp->near_dmg_veh = -1; mp->near_drop = -1;

  if (!s->alive) { mp->skip = true; return; }
  if (allow_skip && (s->retreating || s->build_task_tier > 0)) { mp->skip = true; return; }
  const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];

  float sq_hp_frac = u->is_vehicle
                     ? (s->cur_model_hp / u->hp_model)
                     : (((float)s->n_models * s->cur_model_hp) / ((float)u->n_models * u->hp_model));

  /* Match live_bridge.py HQ reinforce/heal/repair hold (ZERO deadlock with saving_big_mp / hold_for_armor / HQ Medics!):
     - Only hold for reinforce when sim_macro_do_reinforce will ACTUALLY reinforce this squad!
     - Only hold for HQ Medics when surviving lead model is actually wounded (cur_model_hp < 0.70 * hp_model, matching AI line 2357!) */
  float d_hq = sim_dist(s->x, s->z, mf->hqx, mf->hqz);
  bool hq_alive = (pl->bldg_built[0] && pl->bldg_hp[0] > 0.0f);
  if (allow_skip && !u->is_vehicle && d_hq < 48.0f && hq_alive) {
    bool hold_for_armor = pl->saving_big_mp && (pl->fuel >= 75.0f);
    bool saving_any = pl->saving_big_mp || pl->saving_heal_mp;
    /* 0.80f: Soviet 6-man reinforces to 5/6 (83%) AND Ostheer 4-man reinforces to full 4/4!
       Gate ALL reinforce holds on pl->reinf_gate_open so a closed out[19] gate NEVER deadlocks 2/4 squads at HQ! */
    bool need_reinf_hold = pl->reinf_gate_open && (hold_for_armor
                           ? (s->n_models <= 1 && s->n_models < u->n_models)
                           : ((float)s->n_models < (float)u->n_models * (saving_any ? 0.50f : 0.80f)));
    bool crit_depleted = pl->reinf_gate_open && (!hold_for_armor && s->n_models <= 2 && s->n_models < u->n_models);
    /* Never walk out of HQ while a paid reinforce is actively completing (s->reinf_timer > 0) or open-gate reinforcing! */
    if (s->reinf_timer > 0.0f || (pl->mp >= u->reinf_mp && need_reinf_hold) || crit_depleted ||
        (pl->global_upg_heal && s->cur_model_hp < u->hp_model * 0.70f)) {
      s->dest_x = mf->hqx; s->dest_z = mf->hqz; s->target_pt = -1;
      mp->skip = true; return;
    }
  } else if (allow_skip && u->is_vehicle && d_hq < 46.0f && sq_hp_frac < 0.85f &&
             (mf->has_alive_eng || (pl->cmd_available && pl->faction == COH2_FAC_SOVIET && pl->cp >= 6.0f))) {
    /* Let damaged tank finish Engineer/Crew repair at HQ before re-engaging! */
    s->dest_x = s->x; s->dest_z = s->z; s->target_pt = -1; s->reverse_move = false;
    mp->skip = true; return;
  }

  /* Perceive nearest visible enemy & local force ratio */
  float local_ally = sim_squad_combat_power(pl->faction, s);
  float local_enemy = 0.0f;
  float near_supp_d = 120.0f;
  float near_dmg_veh_d = 150.0f;
  for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
    if (j == sq_idx || !pl->sq[j].alive) continue;
    float d = sim_dist(s->x, s->z, pl->sq[j].x, pl->sq[j].z);
    if (d < 45.0f) local_ally += sim_squad_combat_power(pl->faction, &pl->sq[j]);
    if (d < near_supp_d) near_supp_d = d;
    const Coh2UnitSpec *au = &COH2_UNITS[pl->faction][pl->sq[j].unit_idx];
    if (au->is_vehicle && pl->sq[j].cur_model_hp < au->hp_model * 0.90f && d < near_dmg_veh_d) {
      near_dmg_veh_d = d; mp->near_dmg_veh = j;
    }
  }
  float near_veh_d = 160.0f, near_hmg_d = 120.0f;
  for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
    const SimSquad *es = &en->sq[j];
    if (!sim_is_enemy_visible(st, side, j)) continue;
    float d = sim_dist(s->x, s->z, es->x, es->z);
    if (d < 50.0f) local_enemy += sim_squad_combat_power(en->faction, es);
    if (d < mp->near_ed) { mp->near_ed = d; mp->near_e = j; }
    const Coh2UnitSpec *eu0 = &COH2_UNITS[en->faction][es->unit_idx];
    if (eu0->is_vehicle && d < near_veh_d) near_veh_d = d;
    if (eu0->role == ROLE_HMG && d < near_hmg_d) near_hmg_d = d;
  }

  /* Finish-Capture Discipline (1:1 with live_bridge.py): never walk off a point at 90% progress when uncontested! */
  if (allow_skip && !u->is_vehicle && !u->is_team_weapon && u->cap_rate > 0.01f && s->garrison_id < 0 &&
      s->suppression < 0.25f && (mp->near_e < 0 || mp->near_ed > 34.0f)) {
    for (int p = 0; p < m->n_pts; ++p) {
      if (st->pt_owner[p] != side && sim_dist(s->x, s->z, m->pts[p].x, m->pts[p].z) <= 13.5f) {
        s->dest_x = m->pts[p].x; s->dest_z = m->pts[p].z; s->target_pt = p;
        mp->skip = true; return;
      }
    }
  }

  mp->gx = map_gx(m, s->x); mp->gz = map_gz(m, s->z);
  char cell = st->dyn_grid[mp->gz][mp->gx];
  float cover_val = (s->garrison_id >= 0 || cell == 'H' || cell == 'G') ? 1.0f : ((cell == 'L' || cell == 'C') ? 0.5f : 0.0f);

  /* 1:1 with live_bridge.py nearest_pt_dist: raw nearest unowned VP / Fuel / any point distance! */
  float near_vp_d = 250.0f, near_fu_d = 250.0f, near_any_d = 250.0f;
  bool has_vp_u = false, has_fu_u = false, has_any_u = false;
  for (int p = 0; p < m->n_pts; ++p) {
    if (st->pt_owner[p] == side) continue;
    float dp = sim_dist(s->x, s->z, m->pts[p].x, m->pts[p].z);
    if (!has_any_u || dp < near_any_d) { near_any_d = dp; has_any_u = true; }
    if (m->pts[p].kind == PT_VICTORY && (!has_vp_u || dp < near_vp_d)) { near_vp_d = dp; has_vp_u = true; }
    if (m->pts[p].kind == PT_FUEL && (!has_fu_u || dp < near_fu_d)) { near_fu_d = dp; has_fu_u = true; }
  }

  float *x = mp->x;
  x[0] = (float)u->role / 8.0f;
  x[1] = u->is_vehicle ? (s->cur_model_hp / u->hp_model) : ((float)s->n_models / (float)u->n_models);
  x[2] = sq_hp_frac;
  x[3] = s->suppression;
  x[4] = cover_val;
  x[5] = (float)s->vet / 3.0f;
  x[6] = (u->abil != ABIL_NONE && s->ability_cd <= 0.0f && pl->muni >= 25.0f) ? 1.0f : 0.0f;
  x[7] = u->is_vehicle ? 1.0f : 0.0f;
  x[8] = u->is_team_weapon ? 1.0f : 0.0f;

  float rx = s->x - mf->hqx, rz = s->z - mf->hqz;
  x[9]  = coh2_clampf((rx * mf->ax_ux + rz * mf->ax_uz) / mf->axis_len * 2.0f - 1.0f, -1.0f, 1.0f);
  x[10] = coh2_clampf((-rx * mf->ax_uz + rz * mf->ax_ux) / (mf->axis_len * 0.5f), -1.0f, 1.0f);
  x[11] = coh2_clampf(d_hq / 250.0f, 0.0f, 2.0f);
  x[12] = sim_dist(s->x, s->z, mf->ehqx, mf->ehqz) < 75.0f ? 1.0f : 0.0f;
  x[13] = mf->vp_bal_m;

  if (mp->near_e >= 0) {
    const SimSquad *es = &en->sq[mp->near_e];
    const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
    /* HQ-axis-invariant relative enemy direction (100% spawn-swap & map-rotation symmetric, matches x[9..10] & live_bridge.py!) */
    float inv_ed = 1.0f / (mp->near_ed + 1e-4f);
    float edx = (es->x - s->x) * inv_ed;
    float edz = (es->z - s->z) * inv_ed;
    x[14] = 1.0f;
    x[15] = coh2_clampf(mp->near_ed / 80.0f, 0.0f, 2.0f);
    x[16] = edx * mf->ax_ux + edz * mf->ax_uz;
    x[17] = -edx * mf->ax_uz + edz * mf->ax_ux;
    x[18] = (!eu->is_vehicle && !eu->is_team_weapon) ? 1.0f : 0.0f;
    x[19] = (eu->role == ROLE_HMG) ? 1.0f : 0.0f;
    x[20] = (eu->role == ROLE_AT_GUN) ? 1.0f : 0.0f;
    x[21] = eu->is_vehicle ? 1.0f : 0.0f;
  }
  x[22] = coh2_clampf(local_ally / 10.0f, 0.0f, 2.0f);
  x[23] = coh2_clampf(local_enemy / 10.0f, 0.0f, 2.0f);
  x[24] = (local_ally - local_enemy) / (local_ally + local_enemy + 1.0f);
  x[25] = coh2_clampf(near_supp_d / 80.0f, 0.0f, 2.0f);
  x[26] = has_vp_u ? coh2_clampf(near_vp_d / 250.0f, 0.0f, 2.0f) : 1.0f;
  x[27] = has_fu_u ? coh2_clampf(near_fu_d / 250.0f, 0.0f, 2.0f) : 1.0f;
  x[28] = has_any_u ? coh2_clampf(near_any_d / 250.0f, 0.0f, 2.0f) : 1.0f;
  int allies_vp = 0, allies_fuel = 0, allies_cap_fuel = 0;
  for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
    if (j == sq_idx || !pl->sq[j].alive || pl->sq[j].retreating || pl->sq[j].build_task_tier > 0) continue;
    const Coh2UnitSpec *ju = &COH2_UNITS[pl->faction][pl->sq[j].unit_idx];
    if (ju->cap_rate <= 0.01f || ju->is_team_weapon) continue;
    int om = pl->sq[j].order_mode;
    if (om == ORD_CAP_VP) allies_vp++;
    else if (om == ORD_CAP_FUEL || om == ORD_CAP_TERRITORY || om == ORD_CAP_CUTOFF) {
      allies_fuel++;
      if (om == ORD_CAP_FUEL) allies_cap_fuel++;
    }
  }
  x[29] = coh2_clampf((float)(allies_vp - allies_fuel) / 3.0f, -1.0f, 1.0f);
  x[30] = (mp->near_dmg_veh >= 0) ? coh2_clampf(near_dmg_veh_d / 100.0f, 0.0f, 1.5f) : 1.5f;
  for (int k = 0; k < MAC_CTX_DIM; ++k) x[31 + k] = pl->ctx[k];

  /* Match the deployable bridge's public observations, not simulator-only availability. */
  float cut_d = 500.0f;
  bool has_enemy_point = false;
  for (int p = 0; p < m->n_pts; ++p) {
    if (m->pts[p].kind != PT_VICTORY && st->pt_owner[p] == 1 - side) {
      cut_d = fminf(cut_d, sim_dist(s->x, s->z, m->pts[p].x, m->pts[p].z));
      has_enemy_point = true;
    }
  }
  float en_sq_hp = 1.0f, en_sq_mod = 1.0f;
  if (mp->near_e >= 0) {
    const SimSquad *es = &en->sq[mp->near_e];
    const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
    en_sq_hp = eu->is_vehicle
               ? (es->cur_model_hp / eu->hp_model)
               : (((float)es->n_models * es->cur_model_hp) / ((float)eu->n_models * eu->hp_model));
    en_sq_mod = eu->is_vehicle ? en_sq_hp : ((float)es->n_models / (float)eu->n_models);
  }
  x[36] = coh2_clampf(pl->fuel_income / 30.0f, 0.0f, 2.0f);
  x[37] = coh2_clampf((float)mf->cutoff_cnt_m / 3.0f, 0.0f, 1.0f);
  x[38] = coh2_clampf((float)mf->vp_own_m / 3.0f, 0.0f, 1.0f);
  x[39] = (s->garrison_id >= 0) ? 0.0f : 1.5f;
  x[40] = (s->garrison_id >= 0) ? 1.0f : 0.0f;
  x[41] = coh2_clampf(near_veh_d / 80.0f, 0.0f, 2.0f);
  x[42] = coh2_clampf(near_hmg_d / 60.0f, 0.0f, 2.0f);
  x[43] = coh2_clampf(en_sq_hp, 0.0f, 1.0f);
  x[44] = coh2_clampf(en_sq_mod, 0.0f, 1.0f);
  x[45] = has_enemy_point ? cut_d / 250.0f : 1.0f;
  x[46] = pl->global_upg_heal ? 1.0f : 0.0f;
  x[47] = coh2_clampf(st->sim_sec / 1200.0f, 0.0f, 2.0f);

  if (!u->is_vehicle && !u->is_team_weapon && s->n_models >= 3) {
    float nd = fminf(42.0f, u->sight);
    for (int d = 0; d < SIM_MAX_DROPS; ++d) {
      if (!st->drops[d].active) continue;
      float dd = sim_dist(s->x, s->z, st->drops[d].x, st->drops[d].z);
      if (dd < nd && sim_has_los(st, s->x, s->z, st->drops[d].x, st->drops[d].z)) { nd = dd; mp->near_drop = d; }
    }
  }

  /* Build exact 12-bit legal order mask + soft biases (shared 1:1 between PPO, Eval & live_bridge.py!) */
  mp->ord_mask = 0x0FFFu;
  if (u->cap_rate <= 0.01f) {
    mp->ord_bias[ORD_CAP_VP] -= 1.5f;
    mp->ord_bias[ORD_CAP_FUEL] -= 1.5f;
    mp->ord_bias[ORD_CAP_TERRITORY] -= 2.0f;
    mp->ord_bias[ORD_CAP_CUTOFF] -= 2.0f;
  }
  if (mf->vp_unowned_m == 0) mp->ord_bias[ORD_CAP_VP] -= 3.5f;
  /* Home-Fuel connectivity tie-breaker ONLY when player has 0 supplied Fuel pts & nobody capping Fuel;
     controlled by g_sim_home_fuel_bias (default 3.2f; 0.0f disables override completely for pure neural opening!). */
  if (g_sim_home_fuel_bias > 0.0f && !u->is_team_weapon && u->cap_rate > 0.01f && mf->non_vp_unowned_m > 0 &&
      (mp->near_e < 0 || mp->near_ed > 24.0f)) {
    if (!mf->has_supplied_fuel && allies_cap_fuel == 0) {
      float bf = g_sim_home_fuel_bias;
      mp->ord_bias[ORD_CAP_FUEL] += bf;
      if (allies_vp >= 1) mp->ord_bias[ORD_CAP_VP] -= bf * 0.75f;
      else if (st->sim_sec > 45.0f) mp->ord_bias[ORD_CAP_VP] -= bf * 0.4375f;
    }
  }
  if (mf->non_vp_unowned_m == 0) {
    mp->ord_bias[ORD_CAP_FUEL] -= 2.0f;
    mp->ord_bias[ORD_CAP_TERRITORY] -= 2.0f;
  }
  /* No enter-building command exists in the deployed bridge. */
  mp->ord_mask &= (uint16_t)~(1u << ORD_GARRISON_SET);
  if (mp->near_e < 0) {
    mp->ord_mask &= (uint16_t)~((1u << ORD_ATTACK_NEAR) | (1u << ORD_FLANK_LEFT) |
                                (1u << ORD_FLANK_RIGHT) | (1u << ORD_KITE_REVERSE));
    mp->ord_bias[ORD_HOLD_COVER] -= 3.0f;
    mp->ord_bias[ORD_GARRISON_SET] -= 3.0f;
  }
  bool can_support = (u->role == ROLE_ENG && mp->near_dmg_veh >= 0) || (mp->near_drop >= 0);
  if (!can_support) mp->ord_mask &= (uint16_t)~(1u << ORD_SUPPORT_REP);

  /* NEVER full-HP phantom-retreat healthy squads (>=3 models, >=45% HP, unpinned);
     unlocks cleanly at <=2 models (both 2/6 Soviet & 2/4 Ostheer) OR when pinned (supp >= 0.70) so pinned squads avoid MG42+Mortar wipes! */
  bool healthy_safe_inf = (!u->is_vehicle && s->n_models >= 3 && sq_hp_frac >= 0.45f && s->suppression < 0.70f);
  bool healthy_safe_veh = (u->is_vehicle && sq_hp_frac >= 0.72f);
  if (healthy_safe_inf || healthy_safe_veh) {
    mp->ord_mask &= (uint16_t)~(1u << ORD_RETREAT_HQ);
  } else if (!u->is_vehicle && d_hq > 35.0f && mp->near_e >= 0) {
    /* Fair retreat reflex for BOTH 6-man Soviet AND 4-man Ostheer squads (fixes 4-man Ostheer wipe bug!) */
    bool near_wipe = (s->n_models <= 1) || (s->n_models <= 2 && (u->n_models <= 4 || sq_hp_frac < 0.42f)) ||
                     (s->suppression >= 0.70f && s->n_models <= 2);
    if (near_wipe) mp->ord_bias[ORD_RETREAT_HQ] += 4.5f;
  } else if (u->is_vehicle && d_hq > 40.0f && sq_hp_frac < 0.36f && mp->near_e >= 0) {
    /* Preserve expensive T-34/76, T-34/85, Panzer IV, Panther, Tiger by reversing to HQ for repair! */
    mp->ord_bias[ORD_RETREAT_HQ] += 4.0f;
  }
  if (!u->is_vehicle) mp->ord_bias[ORD_KITE_REVERSE] -= 2.5f;

  /* Check strict squad ability legality for PPO Bernoulli gate (incl. authentic Ostheer Grenadier Kar98k Rifle Grenade!) */
  if (u->abil != ABIL_NONE && s->ability_cd <= 0.0f && mp->near_e >= 0) {
    const SimSquad *es = &en->sq[mp->near_e];
    const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
    if (u->abil == ABIL_AT_SNARE && eu->is_vehicle && mp->near_ed <= 22.0f && pl->muni >= 25.0f &&
        (pl->faction == COH2_FAC_GERMAN || pl->global_upg_snare)) mp->abil_legal = true;
    else if (pl->faction == COH2_FAC_GERMAN && s->unit_idx == 1 && !eu->is_vehicle &&
             mp->near_ed >= 12.0f && mp->near_ed <= 30.0f &&
             pl->muni >= ((!pl->global_upg_heal && st->sim_sec > 110.0f) ? 85.0f : 25.0f)) mp->abil_legal = true;
    else if (u->abil == ABIL_MOLOTOV && !eu->is_vehicle && mp->near_ed <= 24.0f && pl->muni >= 15.0f) mp->abil_legal = true;
    else if (u->abil == ABIL_GRENADE && !eu->is_vehicle && mp->near_ed <= 26.0f && pl->muni >= 30.0f) mp->abil_legal = true;
    else if (u->abil == ABIL_BARRAGE && u->role == ROLE_MORTAR && s->setup_prog >= u->setup_sec &&
             mp->near_ed <= u->range_max && mp->near_ed >= 24.0f) mp->abil_legal = true;
    else if (u->abil == ABIL_RAM && eu->is_vehicle && mp->near_ed <= 22.0f) mp->abil_legal = true;
  }
}

static inline void sim_micro_prepare_squad(SimState *st, int side, int sq_idx, const SimMicroFrame *mf, SimMicroPrep *mp) {
  sim_micro_prepare_squad_ex(st, side, sq_idx, mf, mp, true);
}

/* Focus-fire target picker for ORD_ATTACK_NEAR / ORD_FLANK_LEFT / ORD_FLANK_RIGHT (1:1 with live_bridge.py!) */
static int sim_micro_pick_focus_target(const SimState *st, int side, const SimSquad *s,
                                       const Coh2UnitSpec *u, float target_bias, int fallback_e) {
  const SimPlayer *en = &st->p[1 - side];
  int best_e = fallback_e;
  float best_sc = -1e9f;
  bool is_at = (u->role == ROLE_AT_GUN || u->role == ROLE_TD);
  bool is_tank = (u->role == ROLE_MED_TANK || u->role == ROLE_HEAVY_TANK);
  float max_search = fmaxf(65.0f, u->range_max + 20.0f);

  for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
    if (!sim_is_enemy_combat_visible(st, side, j)) continue;
    const SimSquad *es = &en->sq[j];
    const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
    float d = sim_dist(s->x, s->z, es->x, es->z);
    if (d > max_search) continue;
    float ehp = eu->is_vehicle
                ? (es->cur_model_hp / eu->hp_model)
                : (((float)es->n_models * es->cur_model_hp) / ((float)eu->n_models * eu->hp_model));
    float sc = -d * 0.08f;
    if (is_at) {
      if (eu->is_vehicle) sc += 12.0f + (1.0f - ehp) * 4.5f;
      else sc -= 4.0f;
    } else if (is_tank) {
      if (eu->is_vehicle) sc += 5.5f + 3.0f * target_bias + (1.0f - ehp) * 4.0f;
      else sc += 2.5f - 2.0f * target_bias + (1.0f - ehp) * 3.5f;
    } else {
      if (u->pen_near < 15.0f && eu->is_vehicle && eu->armor_front > 15.0f) sc -= 10.0f;
      else if (!eu->is_vehicle) {
        /* Focus-fire wounded / low-model squads to score real wipes before Expert's 0.0s retreat! */
        sc += 3.0f + (1.0f - ehp) * 5.0f;
        if (es->n_models <= 2) sc += 3.5f;
        if (eu->role == ROLE_HMG || eu->role == ROLE_MORTAR) sc += 2.0f + 1.5f * target_bias;
      } else {
        sc += 2.5f * target_bias + (1.0f - ehp) * 3.0f;
      }
    }
    if (es->marked_t > 0.0f && (is_at || is_tank || u->pen_near >= 35.0f)) sc += 6.0f;
    if (sc > best_sc) { best_sc = sc; best_e = j; }
  }
  return best_e;
}

static void sim_micro_execute_squad_ex(SimState *st, int side, int sq_idx, const SimMicroFrame *mf,
                                       const SimMicroPrep *mp, int best_ord, bool trigger_abil,
                                       float target_bias, float range_sig, int override_pt) {
  SimPlayer *pl = &st->p[side];
  SimPlayer *en = &st->p[1 - side];
  const Coh2Map *m = st->map;
  SimSquad *s = &pl->sq[sq_idx];
  const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];

  s->order_mode = best_ord;
  if (!u->is_team_weapon) {
    if (best_ord == ORD_CAP_VP) pl->ord_cap_vp++;
    else if (best_ord == ORD_CAP_FUEL) pl->ord_cap_fuel++;
    else if (best_ord == ORD_CAP_TERRITORY || best_ord == ORD_CAP_CUTOFF) pl->ord_cap_terr++;
    else if (best_ord == ORD_HOLD_COVER) pl->ord_hold_cover++;
  }
  s->reverse_move = false;
  s->target_enemy = mp->near_e;
  s->target_bias = target_bias;

  if (s->garrison_id >= 0 && best_ord != ORD_GARRISON_SET && best_ord != ORD_HOLD_COVER) {
    st->gar_owner[s->garrison_id] = -1;
    st->gar_squad[s->garrison_id] = -1;
    s->garrison_id = -1;
  }

  if (best_ord == ORD_RETREAT_HQ) {
    /* Authentic CoH2: ZiS-3 & PaK 40 AT guns CANNOT press T-retreat (no sprint/dodge); they manually reverse/pull back like vehicles! */
    if (!u->is_vehicle && u->role != ROLE_AT_GUN) {
      if (sim_dist(s->x, s->z, mf->hqx, mf->hqz) > 30.0f) {
        s->retreating = true;
        s->garrison_id = -1;
        pl->retreats_done++;
      }
    } else {
      s->dest_x = mf->hqx; s->dest_z = mf->hqz;
      s->target_pt = m->hq_node[pl->hq_side];
      s->reverse_move = true;
    }
  } else if (u->is_team_weapon && best_ord != ORD_KITE_REVERSE && best_ord != ORD_GARRISON_SET) {
    /* Authentic CoH2 standoffs: ZiS-3 / PaK 40 hold 52m (outranging 40m P4/T-34 by +12m!), Mortar 55m, HMG 34m! */
    float ideal_r = (u->role == ROLE_MORTAR) ? 55.0f : ((u->role == ROLE_AT_GUN) ? 52.0f : 34.0f);
    int tgt_e = mp->near_e;
    float tgt_d = mp->near_ed;
    if (mp->near_e >= 0) {
      /* All team weapons focus optimal targets: AT guns -> armor, HMGs -> infantry blobs, Mortars -> HMGs/infantry! */
      float tw_bias = (u->role == ROLE_AT_GUN) ? 1.0f : -0.8f;
      tgt_e = sim_micro_pick_focus_target(st, side, s, u, tw_bias, mp->near_e);
      if (tgt_e >= 0) tgt_d = sim_dist(s->x, s->z, en->sq[tgt_e].x, en->sq[tgt_e].z);
    }
    s->target_enemy = tgt_e;
    if (tgt_e >= 0) {
      const SimSquad *es = &en->sq[tgt_e];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      /* Deployed bridge has no enter-building command; disable hidden auto-garrison for CTRL_LNN_MOE (1:1 parity!). */
      bool hmg_gar = false;
      if (pl->ctrl_type != CTRL_LNN_MOE && u->role == ROLE_HMG && s->garrison_id < 0 && !eu->is_vehicle && eu->role != ROLE_MORTAR &&
          !(eu->role == ROLE_ENG && es->has_upgrade)) {
        int bg = -1; float bd = 16.0f;
        for (int g = 0; g < m->n_gars; ++g) {
          if (!st->gar_destroyed[g] && st->gar_owner[g] == -1 &&
              sim_dist(m->gar_x[g], m->gar_z[g], es->x, es->z) <= u->range_max * 0.96f) {
            float gd = sim_dist(s->x, s->z, m->gar_x[g], m->gar_z[g]);
            if (gd < bd) { bd = gd; bg = g; }
          }
        }
        if (bg >= 0) {
          s->dest_x = m->gar_x[bg]; s->dest_z = m->gar_z[bg];
          if (bd < 7.5f) {
            s->garrison_id = bg; st->gar_owner[bg] = side; st->gar_squad[bg] = sq_idx;
            s->setup_prog = u->setup_sec;
          }
          hmg_gar = true;
        }
      }
      if (!hmg_gar && tgt_d <= u->range_max * 0.96f) {
        s->dest_x = s->x; s->dest_z = s->z;
        float want_ang = atan2f(es->z - s->z, es->x - s->x);
        float adiff = fabsf(sim_wrap_angle(want_ang - s->facing)) * (180.0f / SIM_PI);
        if (s->setup_prog < u->setup_sec) {
          /* RGD locked setup facing: only pick facing at start of setup (no free tracking mid-setup!) */
          if (s->setup_prog <= 0.01f) s->facing = want_ang;
        } else if (u->arc_deg < 170.0f && adiff > u->arc_deg * 0.95f) {
          s->facing = want_ang;
          s->setup_prog = 0.0f;
        }
      } else if (!hmg_gar) {
        float dx = s->x - es->x, dz = s->z - es->z;
        float de = sqrtf(dx * dx + dz * dz) + 1e-4f;
        s->dest_x = coh2_clampf(es->x + (dx / de) * ideal_r, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        s->dest_z = coh2_clampf(es->z + (dz / de) * ideal_r, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
      }
      s->target_pt = -1;
    } else if (best_ord == ORD_CAP_VP || best_ord == ORD_CAP_FUEL ||
               best_ord == ORD_CAP_TERRITORY || best_ord == ORD_CAP_CUTOFF ||
               sim_dist(s->x, s->z, mf->hqx, mf->hqz) < 55.0f) {
      /* Position team weapons (ZiS-3 / PaK40 / Maxim / Mortar) behind NEAREST frontline infantry — NEVER average opposite flanks into no-man's-land! */
      float best_ax = 0.0f, best_az = 0.0f, best_ad = 1e9f;
      int n_front = 0;
      for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
        if (k == sq_idx || !pl->sq[k].alive || pl->sq[k].retreating) continue;
        const Coh2UnitSpec *ku = &COH2_UNITS[pl->faction][pl->sq[k].unit_idx];
        if (ku->is_team_weapon || ku->role == ROLE_ENG) continue;
        if (sim_dist(pl->sq[k].x, pl->sq[k].z, mf->hqx, mf->hqz) > 55.0f) {
          float dk = sim_dist(s->x, s->z, pl->sq[k].x, pl->sq[k].z);
          if (dk < best_ad) { best_ad = dk; best_ax = pl->sq[k].x; best_az = pl->sq[k].z; n_front = 1; }
        }
      }
      int pt = (override_pt >= 0) ? override_pt : sim_find_best_point_model(st, side, sq_idx,
                                         (best_ord == ORD_CAP_FUEL || best_ord == ORD_CAP_TERRITORY || best_ord == ORD_CAP_CUTOFF)
                                         ? best_ord : ORD_CAP_VP);
      s->target_pt = pt;
      if (n_front > 0) {
        float fx = best_ax, fz = best_az;
        float bk = (u->role == ROLE_MORTAR) ? 38.0f : ((u->role == ROLE_AT_GUN) ? 28.0f : 14.0f);
        float tx = coh2_clampf(fx - mf->ax_ux * bk, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        float tz = coh2_clampf(fz - mf->ax_uz * bk, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        /* 20m deploy hysteresis (1:1 with live_bridge.py!): stay deployed & ready to fire instead of repacking every 1s! */
        if (sim_dist(s->x, s->z, tx, tz) > 20.0f) { s->dest_x = tx; s->dest_z = tz; }
        else { s->dest_x = s->x; s->dest_z = s->z; }
        s->target_pt = -1;
      } else if (pt >= 0) {
        float tx = coh2_clampf(m->pts[pt].x - mf->ax_ux * (ideal_r * 0.85f), m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        float tz = coh2_clampf(m->pts[pt].z - mf->ax_uz * (ideal_r * 0.85f), m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        if (sim_dist(s->x, s->z, tx, tz) > 20.0f) { s->dest_x = tx; s->dest_z = tz; }
        else { s->dest_x = s->x; s->dest_z = s->z; }
      }
    } else {
      s->dest_x = s->x; s->dest_z = s->z;
      s->target_pt = -1;
    }
  } else if (best_ord == ORD_CAP_VP || best_ord == ORD_CAP_FUEL ||
             best_ord == ORD_CAP_TERRITORY || best_ord == ORD_CAP_CUTOFF) {
    int pt = (override_pt >= 0) ? override_pt : sim_find_best_point_model(st, side, sq_idx, best_ord);
    /* 1:1 with real RelicCoH2 opcode=47 (ATTACK_MOVE): halts in place if enemy is in firing range,
       with NO free cover-snap, NO free garrison, and NO focus-fire (those REQUIRE ORD_ATTACK_NEAR / ORD_HOLD_COVER / ORD_GARRISON_SET!). */
    bool attack_move_halt = false;
    /* 1:1 with live_bridge.py:1855: flank wide around visible enemy HMG within 48m BEFORE entering its 45m suppression cone! */
    if (mp->near_e >= 0 && !u->is_vehicle && !u->is_team_weapon && s->suppression < 0.50f &&
        mp->near_ed > 16.0f && mp->near_ed <= 48.0f) {
      const SimSquad *es = &en->sq[mp->near_e];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      if (eu->role == ROLE_HMG && sim_has_los(st, s->x, s->z, es->x, es->z)) {
        attack_move_halt = true;
        s->target_enemy = mp->near_e;
        s->target_pt = -1;
        float ang = atan2f(s->z - es->z, s->x - es->x) + ((sq_idx & 1) ? 1.13f : -1.13f);
        s->dest_x = coh2_clampf(es->x + cosf(ang) * 18.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        s->dest_z = coh2_clampf(es->z + sinf(ang) * 18.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
      }
    }
    if (!attack_move_halt && mp->near_e >= 0 && mp->near_ed <= u->range_max * 0.94f && mp->near_ed >= u->range_min) {
      const SimSquad *es = &en->sq[mp->near_e];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      bool can_harm = !(u->pen_near < 15.0f && eu->is_vehicle && eu->armor_front > 15.0f);
      bool pt_contested = (pt >= 0 && sim_dist(es->x, es->z, m->pts[pt].x, m->pts[pt].z) < 28.0f);
      if (can_harm && (pt_contested || mp->near_ed <= 28.0f) &&
          sim_has_los(st, s->x, s->z, es->x, es->z)) {
        attack_move_halt = true;
        /* Focus-fire wounded / priority squad in range (1:1 with live_bridge.py opcode=43 when stationary in cover!) */
        s->target_enemy = sim_micro_pick_focus_target(st, side, s, u, target_bias, mp->near_e);
        s->target_pt = -1;
        if (!u->is_vehicle && !u->is_team_weapon && eu->role == ROLE_HMG && s->suppression < 0.50f && mp->near_ed > 16.0f) {
          float ang = atan2f(s->z - es->z, s->x - es->x) + ((sq_idx & 1) ? 1.13f : -1.13f);
          s->dest_x = coh2_clampf(es->x + cosf(ang) * 17.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
          s->dest_z = coh2_clampf(es->z + sinf(ang) * 17.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        } else if (!u->is_vehicle && !u->is_team_weapon && s->garrison_id < 0 && s->suppression < 0.25f) {
          /* 1:1 with live_bridge.py:1414 (_find_static_cover): infantry halting on attack-move snaps to adjacent public H/L/C cover! */
          char cur_c = st->dyn_grid[mp->gz][mp->gx];
          if (cur_c == 'H' || cur_c == 'L' || cur_c == 'C') {
            s->dest_x = s->x; s->dest_z = s->z;
          } else {
            int cx_g = mp->gx + m->cover_dx[mp->gz][mp->gx];
            int cz_g = mp->gz + m->cover_dz[mp->gz][mp->gx];
            float cx = map_cx(m, cx_g), cz = map_cz(m, cz_g);
            char cov_c = st->dyn_grid[cz_g][cx_g];
            if ((cov_c == 'H' || cov_c == 'L' || cov_c == 'C') &&
                sim_dist(s->x, s->z, cx, cz) <= 14.0f &&
                sim_dist(cx, cz, es->x, es->z) <= u->range_max * 0.94f &&
                sim_has_los(st, cx, cz, es->x, es->z)) {
              s->dest_x = cx; s->dest_z = cz;
            } else {
              s->dest_x = s->x; s->dest_z = s->z;
            }
          }
        } else {
          s->dest_x = s->x; s->dest_z = s->z;
          if (u->is_vehicle) s->facing = atan2f(es->z - s->z, es->x - s->x);
        }
      }
    }
    if (!attack_move_halt) {
      s->target_pt = pt;
      if (pt >= 0) { s->dest_x = m->pts[pt].x; s->dest_z = m->pts[pt].z; }
    }
  } else if ((best_ord == ORD_ATTACK_NEAR || best_ord == ORD_FLANK_LEFT || best_ord == ORD_FLANK_RIGHT) && mp->near_e >= 0) {
    int atk_e = sim_micro_pick_focus_target(st, side, s, u, target_bias, mp->near_e);
    s->target_enemy = atk_e;
    const SimSquad *es = &en->sq[atk_e];
    const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
    float cur_d = sim_dist(s->x, s->z, es->x, es->z);
    bool has_los_t = (u->role == ROLE_MORTAR) || sim_has_los(st, s->x, s->z, es->x, es->z);
    float want_rng = u->range_max * (0.45f + 0.40f * range_sig);
    if (u->role == ROLE_MORTAR) want_rng = u->range_max * 0.80f;
    if (u->role == ROLE_AT_GUN || u->role == ROLE_TD) want_rng = u->range_max * 0.85f;

    /* 1:1 with real RelicCoH2 opcode=43 (attack_squad):
       - Infantry with ready AT Snare (AT Grenade / Panzerfaust) close to 17m against armor instead of firing 0-dmg rifles at 32m!
       - Medium/Heavy Tanks keep safe 29m anti-snare standoff vs enemy AT-snare infantry when too close (<23m)!
       - Otherwise halt & fire at 1.00x stationary accuracy in cover/range and point tank front armor toward target! */
    bool close_for_snare = (!u->is_vehicle && !u->is_team_weapon && eu->is_vehicle &&
                            u->abil == ABIL_AT_SNARE && s->ability_cd <= 0.0f && pl->muni >= 25.0f &&
                            (pl->faction == COH2_FAC_GERMAN || pl->global_upg_snare) && cur_d > 19.0f);
    bool tank_avoid_snare = (u->is_vehicle && !eu->is_vehicle && eu->abil == ABIL_AT_SNARE &&
                             cur_d < 23.0f && u->range_max >= 38.0f);
    /* Fix infinite 0.5s open-ground flank orbit (1:1 with live_bridge.py!): once infantry is in cover & range
       against non-HMG/non-Mortar/non-vehicle infantry, stay planted and shoot at 1.00x stationary accuracy! */
    char flank_c = st->dyn_grid[mp->gz][mp->gx];
    bool hold_cover_flank = ((best_ord == ORD_FLANK_LEFT || best_ord == ORD_FLANK_RIGHT) &&
                             !u->is_vehicle && !u->is_team_weapon && !eu->is_vehicle &&
                             eu->role != ROLE_HMG && eu->role != ROLE_MORTAR &&
                             (s->garrison_id >= 0 || flank_c == 'H' || flank_c == 'L' || flank_c == 'C'));
    if ((best_ord == ORD_ATTACK_NEAR || hold_cover_flank) && has_los_t && !close_for_snare && !tank_avoid_snare &&
        cur_d <= u->range_max * 0.95f && cur_d >= u->range_min) {
      if (u->is_vehicle) {
        s->dest_x = s->x; s->dest_z = s->z;
        s->facing = atan2f(es->z - s->z, es->x - s->x); /* Face front armor toward enemy! */
        s->target_pt = -1;
      } else if (!u->is_team_weapon && eu->role != ROLE_HMG && eu->role != ROLE_MORTAR) {
        char cur_c = st->dyn_grid[mp->gz][mp->gx];
        if (s->garrison_id >= 0 || cur_c == 'H' || cur_c == 'L' || cur_c == 'C') {
          /* Already in cover & firing range -> STAY PLANTED AND FIRE AT 1.00x ACCURACY! */
          s->dest_x = s->x; s->dest_z = s->z;
          s->target_pt = -1;
        } else {
          /* Deployed bridge has no enter-building command; disable hidden auto-garrison for CTRL_LNN_MOE (1:1 parity!). */
          int bg = -1; float bd = 12.0f;
          if (pl->ctrl_type != CTRL_LNN_MOE && !eu->is_vehicle && eu->role != ROLE_MORTAR && !(eu->role == ROLE_ENG && es->has_upgrade)) {
            for (int g = 0; g < m->n_gars; ++g) {
              if (!st->gar_destroyed[g] && st->gar_owner[g] == -1 &&
                  sim_dist(m->gar_x[g], m->gar_z[g], es->x, es->z) <= u->range_max * 0.96f) {
                float gd = sim_dist(s->x, s->z, m->gar_x[g], m->gar_z[g]);
                if (gd < bd) { bd = gd; bg = g; }
              }
            }
          }
          if (bg >= 0) {
            s->dest_x = m->gar_x[bg]; s->dest_z = m->gar_z[bg];
            if (bd < 7.0f) { s->garrison_id = bg; st->gar_owner[bg] = side; st->gar_squad[bg] = sq_idx; }
          } else {
            /* Open ground: snap to nearest static H/L/C cover tile within 14m, else halt & fire! */
            int cx_g = mp->gx + m->cover_dx[mp->gz][mp->gx];
            int cz_g = mp->gz + m->cover_dz[mp->gz][mp->gx];
            float cx = map_cx(m, cx_g), cz = map_cz(m, cz_g);
            char cov_c = st->dyn_grid[cz_g][cx_g];
            if ((cov_c == 'H' || cov_c == 'L' || cov_c == 'C') &&
                sim_dist(s->x, s->z, cx, cz) <= 14.0f &&
                sim_dist(cx, cz, es->x, es->z) <= u->range_max * 0.94f &&
                sim_has_los(st, cx, cz, es->x, es->z)) {
              s->dest_x = cx; s->dest_z = cz;
            } else {
              s->dest_x = s->x; s->dest_z = s->z;
            }
          }
          s->target_pt = -1;
        }
      } else {
        /* Infantry vs HMG/Mortar: still flank HMG or rush Mortar! */
        float dx = s->x - es->x, dz = s->z - es->z;
        float ang = atan2f(dz, dx);
        if (!u->is_vehicle && !u->is_team_weapon && eu->role == ROLE_HMG) {
          ang += ((sq_idx & 1) ? 1.13f : -1.13f);
          want_rng = 17.0f;
        } else if (eu->role == ROLE_MORTAR) {
          want_rng = 10.0f;
        }
        s->dest_x = coh2_clampf(es->x + cosf(ang) * want_rng, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        s->dest_z = coh2_clampf(es->z + sinf(ang) * want_rng, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        s->target_pt = -1;
      }
    } else {
      float dx = s->x - es->x, dz = s->z - es->z;
      float ang = atan2f(dz, dx);
      if (best_ord == ORD_FLANK_LEFT) ang += 0.85f;
      else if (best_ord == ORD_FLANK_RIGHT) ang -= 0.85f;
      else if (close_for_snare) want_rng = 17.0f;
      else if (tank_avoid_snare) { want_rng = 30.0f; s->reverse_move = true; }
      else if (!u->is_vehicle && !u->is_team_weapon && eu->role == ROLE_HMG) {
        ang += ((sq_idx & 1) ? 1.13f : -1.13f);
        want_rng = 17.0f;
      }
      float tx = coh2_clampf(es->x + cosf(ang) * want_rng, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
      float tz = coh2_clampf(es->z + sinf(ang) * want_rng, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
      if (best_ord == ORD_ATTACK_NEAR && !u->is_vehicle && !u->is_team_weapon && eu->role != ROLE_HMG && eu->role != ROLE_MORTAR) {
        int tgx = map_gx(m, tx), tgz = map_gz(m, tz);
        float cx = map_cx(m, tgx + m->cover_dx[tgz][tgx]);
        float cz = map_cz(m, tgz + m->cover_dz[tgz][tgx]);
        if (sim_dist(tx, tz, cx, cz) <= 14.0f && sim_dist(cx, cz, es->x, es->z) <= u->range_max * 0.94f) {
          tx = cx; tz = cz;
        }
      }
      s->dest_x = tx; s->dest_z = tz;
      s->target_pt = -1;
    }
  } else if (best_ord == ORD_HOLD_COVER) {
    int cdx = m->cover_dx[mp->gz][mp->gx], cdz = m->cover_dz[mp->gz][mp->gx];
    s->dest_x = map_cx(m, mp->gx + cdx);
    s->dest_z = map_cz(m, mp->gz + cdz);
    s->target_pt = -1;
  } else if (best_ord == ORD_GARRISON_SET) {
    if (!u->is_vehicle && (!u->is_team_weapon || u->role == ROLE_HMG)) {
      int bg = -1; float bd = 32.0f;
      for (int g = 0; g < m->n_gars; ++g) {
        if (!st->gar_destroyed[g] && st->gar_owner[g] == -1) {
          float d = sim_dist(s->x, s->z, m->gar_x[g], m->gar_z[g]);
          if (d < bd) { bd = d; bg = g; }
        }
      }
      if (bg >= 0) {
        s->dest_x = m->gar_x[bg]; s->dest_z = m->gar_z[bg];
        if (bd < 7.5f) {
          s->garrison_id = bg; st->gar_owner[bg] = side; st->gar_squad[bg] = sq_idx;
          if (u->is_team_weapon) s->setup_prog = u->setup_sec; /* Deployed inside building! */
        }
      } else {
        s->dest_x = s->x; s->dest_z = s->z;
      }
    } else {
      s->dest_x = s->x; s->dest_z = s->z;
      float tx = (mp->near_e >= 0) ? en->sq[mp->near_e].x : mf->ehqx;
      float tz = (mp->near_e >= 0) ? en->sq[mp->near_e].z : mf->ehqz;
      s->facing = atan2f(tz - s->z, tx - s->x);
    }
    s->target_pt = -1;
  } else if (best_ord == ORD_KITE_REVERSE) {
    float tx = (mp->near_e >= 0) ? en->sq[mp->near_e].x : mf->ehqx;
    float tz = (mp->near_e >= 0) ? en->sq[mp->near_e].z : mf->ehqz;
    float dx = s->x - tx, dz = s->z - tz;
    float d = sqrtf(dx * dx + dz * dz) + 1e-4f;
    s->dest_x = coh2_clampf(s->x + (dx / d) * 18.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
    s->dest_z = coh2_clampf(s->z + (dz / d) * 18.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
    s->reverse_move = u->is_vehicle ? true : false;
    s->target_pt = -1;
  } else if (best_ord == ORD_SUPPORT_REP) {
    if (u->role == ROLE_ENG && mp->near_dmg_veh >= 0) {
      s->dest_x = pl->sq[mp->near_dmg_veh].x;
      s->dest_z = pl->sq[mp->near_dmg_veh].z;
      s->target_pt = -1;
    } else if (mp->near_drop >= 0) {
      s->dest_x = st->drops[mp->near_drop].x; s->dest_z = st->drops[mp->near_drop].z; s->target_pt = -1;
    }
  }

  /* Ability trigger when legal & target in range (respects Relic AI grenade/barrage dodge_chance!) */
  if (trigger_abil && mp->abil_legal && mp->near_e >= 0) {
    SimSquad *es = &en->sq[mp->near_e];
    const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
    float eff_dodge = COH2_AI_DIFFS[en->ai_diff].dodge_chance;
    if (en->ai_diff == AI_DIFF_EXPERT && st->expert_ramp > 0.0f && st->expert_ramp < 0.999f) {
      float hd = COH2_AI_DIFFS[AI_DIFF_HARD].dodge_chance;
      eff_dodge = hd + st->expert_ramp * (eff_dodge - hd);
    }
    bool ai_dodges = (en->ctrl_type == CTRL_BUILTIN_AI && !eu->is_vehicle && !es->retreating &&
                      es->suppression < 0.70f && srng_f01(&st->rng) < eff_dodge);
    if (u->abil == ABIL_AT_SNARE && eu->is_vehicle) {
      pl->muni -= 25.0f; s->ability_cd = 25.0f;
      es->engine_crit_t = 18.0f;
      sim_apply_damage(st, side, s, 1 - side, es, 100.0f, 0.0f, 0.0f);
      pl->abilities_used++;
    } else if (pl->faction == COH2_FAC_GERMAN && s->unit_idx == 1 && !eu->is_vehicle) {
      /* Authentic Ostheer Grenadier Kar98k Rifle Grenade (matches Built-in AI line 2034 & real CoH2!) */
      pl->muni -= 25.0f; s->ability_cd = 28.0f;
      float rg_dmg = (es->is_moving || ai_dodges) ? 25.0f : 80.0f;
      if (ai_dodges) {
        float ang = atan2f(es->z - s->z, es->x - s->x) + ((mp->near_e & 1) ? 1.57f : -1.57f);
        es->dest_x = coh2_clampf(es->x + cosf(ang) * 12.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        es->dest_z = coh2_clampf(es->z + sinf(ang) * 12.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
      }
      sim_apply_damage(st, side, s, 1 - side, es, rg_dmg, 2.5f, 0.0f);
      sim_deform_terrain(st, es->x, es->z, 60.0f);
      pl->abilities_used++;
    } else if (u->abil == ABIL_MOLOTOV) {
      pl->muni -= 15.0f; s->ability_cd = 25.0f;
      if (es->garrison_id >= 0) {
        st->gar_owner[es->garrison_id] = -1; st->gar_squad[es->garrison_id] = -1; es->garrison_id = -1;
        es->burn_t = 6.0f;
      } else if (ai_dodges) {
        float ang = atan2f(es->z - s->z, es->x - s->x) + 1.57f;
        es->dest_x = coh2_clampf(es->x + cosf(ang) * 12.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        es->dest_z = coh2_clampf(es->z + sinf(ang) * 12.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        es->burn_t = 1.5f;
      } else {
        es->burn_t = 6.0f;
      }
      pl->abilities_used++;
    } else if (u->abil == ABIL_GRENADE) {
      pl->muni -= 30.0f; s->ability_cd = 30.0f;
      if (ai_dodges) {
        float ang = atan2f(es->z - s->z, es->x - s->x) + ((mp->near_e & 1) ? 1.57f : -1.57f);
        es->dest_x = coh2_clampf(es->x + cosf(ang) * 13.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        es->dest_z = coh2_clampf(es->z + sinf(ang) * 13.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        sim_apply_damage(st, side, s, 1 - side, es, 20.0f, 0.0f, 0.0f);
      } else {
        sim_apply_damage(st, side, s, 1 - side, es, 90.0f, 2.5f, 0.0f);
      }
      sim_deform_terrain(st, es->x, es->z, 65.0f);
      pl->abilities_used++;
    } else if (u->abil == ABIL_BARRAGE && u->role == ROLE_MORTAR && s->setup_prog >= u->setup_sec) {
      s->ability_cd = 38.0f;
      float b_dmg = eu->is_vehicle ? (eu->armor_front >= 30.0f ? 15.0f : 35.0f)
                                   : (es->is_moving || ai_dodges ? 16.0f : (s->unit_idx == 13 ? 62.0f : 52.0f));
      if (ai_dodges && !eu->is_team_weapon) {
        float ang = atan2f(es->z - s->z, es->x - s->x) + 1.2f;
        es->dest_x = coh2_clampf(es->x + cosf(ang) * 14.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
        es->dest_z = coh2_clampf(es->z + sinf(ang) * 14.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
      }
      sim_apply_damage(st, side, s, 1 - side, es, b_dmg, (es->is_moving || ai_dodges) ? 0.0f : (u->aoe_rad >= 4.0f ? 2.5f : 1.5f), 0.14f);
      sim_deform_terrain(st, es->x, es->z, u->aoe_rad >= 4.0f ? 95.0f : 75.0f);
      pl->abilities_used++;
    } else if (u->abil == ABIL_RAM) {
      s->ability_cd = 45.0f;
      es->engine_crit_t = 15.0f;
      es->stun_t = 5.0f;
      s->stun_t = 3.0f;
      sim_apply_damage(st, side, s, 1 - side, es, 160.0f, 0.0f, 0.0f);
      pl->abilities_used++;
    }
  }
}

static inline void sim_micro_execute_squad(SimState *st, int side, int sq_idx, const SimMicroFrame *mf,
                                           const SimMicroPrep *mp, int best_ord, bool trigger_abil,
                                           float target_bias, float range_sig) {
  sim_micro_execute_squad_ex(st, side, sq_idx, mf, mp, best_ord, trigger_abil, target_bias, range_sig, -1);
}

static void sim_model_micro_step(SimState *st, int side, float dt_micro) {
  SimPlayer *pl = &st->p[side];
  SimMicroFrame mf;
  sim_micro_begin_frame(st, side, &mf);

  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    SimMicroPrep mp;
    sim_micro_prepare_squad(st, side, i, &mf, &mp);
    if (mp.skip) continue;

    float out[MIC_OUT];
    coh2_micro_step(pl->model, &pl->sq[i].brain, mp.x, dt_micro, out, &pl->moe_usage);

    int best_ord = -1;
    float best_l = -1e9f;
    for (int k = 0; k < 12; ++k) {
      if (!(mp.ord_mask & (1u << k))) continue;
      float l = out[k] + mp.ord_bias[k];
      if (l > best_l) { best_l = l; best_ord = k; }
    }
    if (best_ord < 0) best_ord = ORD_HOLD_COVER;
    sim_micro_execute_squad(st, side, i, &mf, &mp, best_ord, out[12] > 0.35f,
                            coh2_fast_tanhf(out[13]), coh2_sigmoidf(out[14]));
  }
}

/* ============================================================================
   2. Authentic CoH2 Built-in AI Simulator (Easy / Standard / Hard / Expert / ULTRA)
      Calibrated against unpacked default_skirmish_*.rgd + Nightmare ULTRA tier!
   ============================================================================ */
static void sim_builtin_ai_step(SimState *st, int side) {
  SimPlayer *pl = &st->p[side];
  SimPlayer *en = &st->p[1 - side];
  const Coh2Map *m = st->map;
  const Coh2AiDiffSpec *ds = &COH2_AI_DIFFS[pl->ai_diff];
  bool is_ultra = (pl->ai_diff == AI_DIFF_ULTRA);
  float hqx = m->hq_x[pl->hq_side], hqz = m->hq_z[pl->hq_side];
  float ehqx = m->hq_x[en->hq_side], ehqz = m->hq_z[en->hq_side];

  /* Count own (including currently queued!) & visible enemy units */
  int own_role[10] = {0}, en_role[10] = {0}, total_sq = 0;
  float own_pwr = 0.0f, en_pwr = 0.0f;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (pl->sq[i].alive) {
      own_role[COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role]++;
      own_pwr += sim_squad_combat_power(pl->faction, &pl->sq[i]);
      total_sq++;
    }
    if (sim_is_enemy_visible(st, side, i)) {
      en_role[COH2_UNITS[en->faction][en->sq[i].unit_idx].role]++;
      en_pwr += sim_squad_combat_power(en->faction, &en->sq[i]);
    }
  }
  for (int q = 0; q < pl->prod_q_len; ++q) {
    own_role[COH2_UNITS[pl->faction][pl->prod_q_unit[q]].role]++;
    total_sq++;
  }
  int en_armor = en_role[ROLE_LIGHT_VEH] + en_role[ROLE_MED_TANK] + en_role[ROLE_TD] + en_role[ROLE_HEAVY_TANK];

  /* Commander Off-Map Ability (Hard / Expert / ULTRA: Mark Vehicle or Stuka CAS!) */
  if (ds->use_cmd_abils) {
    sim_try_commander_ability(st, side);
  }

  /* Reinforce at HQ if difficulty allows */
  if (ds->should_reinforce) {
    for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
      SimSquad *s = &pl->sq[i];
      if (!s->alive || s->reinf_timer > 0.0f) continue;
      const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];
      if (!u->is_vehicle && s->n_models < u->n_models && sim_dist(s->x, s->z, hqx, hqz) < 42.0f && pl->mp >= u->reinf_mp) {
        pl->mp -= u->reinf_mp;
        s->reinf_timer = u->reinf_sec;
        pl->reinforces_done++;
      }
    }
  }

  /* Easy caps modestly; Standard scales to 16; Hard/Expert use 100 pop; ULTRA unleashes full pop! */
  int own_armor = own_role[ROLE_LIGHT_VEH] + own_role[ROLE_MED_TANK] + own_role[ROLE_TD] + own_role[ROLE_HEAVY_TANK];
  int own_tanks = own_role[ROLE_MED_TANK] + own_role[ROLE_TD] + own_role[ROLE_HEAVY_TANK];
  bool allow_more = (pl->ai_diff >= AI_DIFF_HARD) || (pl->ai_diff == AI_DIFF_STANDARD && total_sq < 16) || (total_sq < 8);
  if (allow_more) {
    /* Authentic Combined-Arms AI Tech Progression: NEVER starve T2/T3 armor by rushing empty T4! */
    float exp_t_mul = (st->expert_ramp > 0.0f && st->expert_ramp < 0.999f)
                      ? (1.0f + st->expert_ramp * (0.78f - 1.0f)) : 0.78f;
    float t_mul = is_ultra ? 0.55f : ((pl->ai_diff == AI_DIFF_EXPERT) ? exp_t_mul : ((pl->ai_personality == 2) ? 0.85f : 1.0f));
    if (!pl->bldg_built[1] && !pl->bldg_in_progress[1]) sim_try_start_building(st, side, 1);
    if (pl->faction == COH2_FAC_GERMAN) {
      if (pl->bldg_built[1] && !pl->bldg_built[2] && !pl->bldg_in_progress[2] &&
          (own_role[ROLE_INF] + own_role[ROLE_HMG] >= 2) && st->sim_sec > 105.0f * t_mul)
        sim_try_start_building(st, side, 2);
      if (pl->phase_unlocked[2] && !pl->bldg_built[3] && !pl->bldg_in_progress[3] &&
          (own_armor >= 1 || pl->fuel >= 115.0f) && st->sim_sec > 240.0f * t_mul)
        sim_try_start_building(st, side, 3);
      /* Ostheer fields at least 1-2 T3 tanks (Ostwind/P4/StuG) before researching/building Heavy Panzer Korps T4! */
      if (pl->bldg_built[3] && !pl->bldg_built[4] && !pl->bldg_in_progress[4] &&
          (own_tanks >= 1 || own_armor >= 2 || pl->fuel >= 230.0f) && st->sim_sec > 420.0f * t_mul)
        sim_try_start_building(st, side, 4);
    } else {
      if (pl->bldg_built[1] && !pl->bldg_built[2] && !pl->bldg_in_progress[2] && st->sim_sec > 75.0f * t_mul)
        sim_try_start_building(st, side, 2);
      if ((pl->bldg_built[1] || pl->bldg_built[2]) && !pl->bldg_built[3] && !pl->bldg_in_progress[3] &&
          (own_role[ROLE_INF] + own_role[ROLE_HMG] >= 3) && st->sim_sec > 210.0f * t_mul)
        sim_try_start_building(st, side, 3);
      if (pl->bldg_built[3] && !pl->bldg_built[4] && !pl->bldg_in_progress[4] &&
          (own_armor >= 1 || pl->fuel >= 150.0f) && st->sim_sec > 360.0f * t_mul)
        sim_try_start_building(st, side, 4);
    }

    /* Upgrades: snare + medics + infantry weapon upgrades (MG42 LMG / Panzerschreck / Flame!) */
    if (pl->ai_diff >= AI_DIFF_STANDARD && !pl->global_upg_snare && pl->mp >= 100.0f && pl->fuel >= 15.0f && st->sim_sec > 95.0f) {
      pl->mp -= 100.0f; pl->fuel -= 15.0f; pl->global_upg_snare = true;
    }
    if (pl->ai_diff >= AI_DIFF_HARD && !pl->global_upg_heal && pl->mp >= 150.0f && pl->muni >= 60.0f && st->sim_sec > 150.0f) {
      pl->mp -= 150.0f; pl->muni -= 60.0f; pl->global_upg_heal = true;
    }
    if (pl->ai_diff >= AI_DIFF_HARD && pl->muni >= (ds->use_cmd_abils && pl->cp >= 7.0f ? 155.0f : 65.0f)) {
      for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
        SimSquad *s = &pl->sq[i];
        if (!s->alive || s->has_upgrade) continue;
        int role = COH2_UNITS[pl->faction][s->unit_idx].role;
        if (role == ROLE_INF || role == ROLE_ENG) { pl->muni -= 60.0f; s->has_upgrade = true; break; }
      }
    }

    /* Check if AI should SAVE MP for imminent eligible T2-T4 tech building OR factory tank/Tiger! */
    bool saving_for_tech = false;
    bool saving_for_tank = false;
    bool tank_fuel_ready = false;
    if (pl->ai_diff >= AI_DIFF_STANDARD && total_sq >= 3) {
      for (int t = 2; t <= 4; ++t) {
        if (!pl->bldg_built[t] && !pl->bldg_in_progress[t]) {
          bool eligible = false;
          if (pl->faction == COH2_FAC_GERMAN) {
            if (t == 2) eligible = pl->bldg_built[1] && (own_role[ROLE_INF] + own_role[ROLE_HMG] >= 2) && st->sim_sec > 105.0f * t_mul;
            else if (t == 3) eligible = pl->phase_unlocked[2] && (own_armor >= 1 || pl->fuel >= 115.0f) && st->sim_sec > 240.0f * t_mul;
            else if (t == 4) eligible = pl->bldg_built[3] && (own_tanks >= 1 || own_armor >= 2 || pl->fuel >= 230.0f) && st->sim_sec > 420.0f * t_mul;
            if (sim_tech_needs_phase(pl, t) && pl->phase_researching != 0) eligible = false;
          } else {
            if (t == 2) eligible = pl->bldg_built[1] && st->sim_sec > 75.0f * t_mul;
            else if (t == 3) eligible = (pl->bldg_built[1] || pl->bldg_built[2]) && (own_role[ROLE_INF] + own_role[ROLE_HMG] >= 3) && st->sim_sec > 210.0f * t_mul;
            else if (t == 4) eligible = pl->bldg_built[3] && (own_armor >= 1 || pl->fuel >= 150.0f) && st->sim_sec > 360.0f * t_mul;
          }
          if (eligible && pl->fuel >= sim_tech_need_fuel(pl, t) * 0.85f) {
            saving_for_tech = true;
            break;
          }
        }
      }
      if (!saving_for_tech) {
        if (pl->faction == COH2_FAC_GERMAN) {
          bool tiger_ok = (ds->use_cmd_abils && pl->cp >= 11.0f && pl->fuel >= 200.0f);
          if (tiger_ok) {
            for (int k = 0; k < SIM_MAX_SQUADS; ++k) if (pl->sq[k].alive && pl->sq[k].unit_idx == 14) tiger_ok = false;
          }
          bool cmdp4_ok = (ds->use_cmd_abils && pl->cp >= 6.0f && pl->fuel >= 120.0f && pl->callin_cd[1] <= 0.0f);
          if (cmdp4_ok) {
            for (int k = 0; k < SIM_MAX_SQUADS; ++k) if (pl->sq[k].alive && pl->sq[k].unit_idx == 13) cmdp4_ok = false;
          }
          tank_fuel_ready = tiger_ok || cmdp4_ok ||
                            (pl->bldg_built[4] && pl->fuel >= 185.0f) ||
                            (pl->bldg_built[3] && pl->fuel >= 90.0f) ||
                            (pl->bldg_built[2] && own_armor == 0 && pl->fuel >= 30.0f);
          if ((tiger_ok && pl->mp < 640.0f) ||
              (cmdp4_ok && pl->mp < 380.0f) ||
              (pl->bldg_built[4] && pl->fuel >= 185.0f && pl->mp < 490.0f) ||
              (pl->bldg_built[3] && pl->fuel >= 90.0f && pl->mp < 350.0f) ||
              (pl->bldg_built[2] && own_armor == 0 && pl->fuel >= 30.0f && pl->mp < 200.0f))
            saving_for_tank = true;
        } else {
          tank_fuel_ready = (pl->bldg_built[4] && pl->fuel >= 90.0f) ||
                            (pl->bldg_built[3] && own_armor == 0 && pl->fuel >= 70.0f);
          if ((pl->bldg_built[4] && pl->fuel >= 90.0f && pl->mp < 380.0f) ||
              (pl->bldg_built[3] && own_armor == 0 && pl->fuel >= 70.0f && pl->mp < 280.0f))
            saving_for_tank = true;
        }
      }
    }

    /* 1. Heavy / Armor Commander Call-ins FIRST (Tiger I & Command Panzer IV never get blocked!) */
    if (ds->use_cmd_abils && !saving_for_tech && pl->faction == COH2_FAC_GERMAN) {
      if (pl->cp >= 11.0f && pl->fuel >= 230.0f && pl->mp >= 640.0f) {
        if (sim_try_queue_unit(st, side, 14)) { own_role[ROLE_HEAVY_TANK]++; own_armor++; own_tanks++; }
      } else if (pl->cp >= 6.0f && pl->fuel >= 120.0f && pl->mp >= 380.0f && pl->callin_cd[1] <= 0.0f) {
        if (sim_try_queue_unit(st, side, 13)) { own_role[ROLE_MED_TANK]++; own_armor++; own_tanks++; }
      }
    }

    /* 2. Faction-authentic reactive factory production (TANKS & AT FIRST — zero call-in MP theft!) */
    int prod_iters = is_ultra ? 2 : 1;
    int q_limit = is_ultra ? SIM_MAX_QUEUE : 2;
    int max_inf = is_ultra ? 6 : (pl->ai_personality == 1 ? 5 : 4);
    int max_at  = is_ultra ? 3 : 2;
    int max_hmg = is_ultra ? 2 : (pl->ai_personality <= 1 ? 2 : 1);

    for (int pit = 0; pit < prod_iters; ++pit) {
      if (pl->prod_q_len >= q_limit || (saving_for_tech && own_role[ROLE_ENG] >= 1)) break;
      int want_eng = is_ultra ? 3 : ((pl->ai_diff >= AI_DIFF_STANDARD && total_sq >= 3) ? 2 : 1);
      int chosen_uid = -1;
      if (own_role[ROLE_ENG] < want_eng) {
        chosen_uid = 0;
      } else if (pl->faction == COH2_FAC_SOVIET) {
        if (en_armor > own_role[ROLE_AT_GUN] + own_role[ROLE_TD] && pl->bldg_built[2] && own_role[ROLE_AT_GUN] < max_at) {
          chosen_uid = 7; /* ZiS-3 */
        } else if (pl->bldg_built[4] && pl->fuel >= 90.0f) {
          if ((en_armor >= 2 || pl->ai_personality == 3) && own_role[ROLE_TD] < (is_ultra ? 3 : 2) && pl->fuel >= 130.0f) {
            chosen_uid = 11; /* SU-85 */
          } else if (ds->use_cmd_abils && pl->fuel >= 130.0f) {
            chosen_uid = 14; /* Guards Motor T-34/85 (800 HP, 160 Pen!) */
          } else {
            chosen_uid = 10; /* T-34/76 */
          }
        } else if (pl->bldg_built[3] && pl->fuel >= 70.0f && own_role[ROLE_LIGHT_VEH] < 2 && !pl->bldg_built[4]) {
          chosen_uid = 8; /* T-70 */
        } else if (!saving_for_tank) {
          /* Authentic real-CoH2 Soviet combined-arms opening: Conscript -> Maxim -> Conscript/Penal -> Mortar/ZiS-3! */
          if (own_role[ROLE_INF] < 2) {
            chosen_uid = (pl->bldg_built[1] && srng_f01(&st->rng) < 0.50f) ? 2 : 1;
          } else if (pl->bldg_built[2] && own_role[ROLE_HMG] < 1) {
            chosen_uid = 5; /* Early Maxim! */
          } else if (own_role[ROLE_INF] < max_inf) {
            if (ds->use_cmd_abils && pl->cp >= 2.0f && pl->callin_cd[0] <= 0.0f && pl->mp < 360.0f) chosen_uid = -1;
            else if (pl->bldg_built[1] && (pl->ai_personality == 1 || srng_f01(&st->rng) < 0.50f)) chosen_uid = 2;
            else chosen_uid = 1;
          } else if (pl->bldg_built[2] && own_role[ROLE_MORTAR] < 1) {
            chosen_uid = 6; /* Mortar */
          } else if (pl->bldg_built[2] && own_role[ROLE_HMG] < max_hmg) {
            chosen_uid = 5; /* 2nd Maxim */
          } else if (pl->bldg_built[2] && own_role[ROLE_AT_GUN] < max_at) {
            chosen_uid = 7; /* ZiS-3 */
          } else if (own_role[ROLE_INF] < max_inf + 1) {
            chosen_uid = pl->bldg_built[1] ? 2 : 1;
          }
        }
      } else {
        /* Authentic real-CoH2 Ostheer terrifying combined-arms build order:
           T1 -> Gren -> MG42 -> Gren -> MG42/Mortar -> T2 222/Pgren/PaK40 -> T3 Ostwind/P4/StuG -> T4 Panther/Tiger! */
        bool want_tiger = (ds->use_cmd_abils && pl->cp >= 11.0f && pl->fuel >= 200.0f);
        if (want_tiger) {
          for (int k = 0; k < SIM_MAX_SQUADS; ++k) if (pl->sq[k].alive && pl->sq[k].unit_idx == 14) want_tiger = false;
        }
        if (en_armor > own_role[ROLE_AT_GUN] + own_role[ROLE_TD] && pl->bldg_built[2] && own_role[ROLE_AT_GUN] < max_at) {
          chosen_uid = 6; /* PaK 40 */
        } else if (want_tiger) {
          chosen_uid = -1; /* Save briefly for Tiger I call-in! */
        } else if (pl->bldg_built[4] && pl->fuel >= 185.0f && (own_role[ROLE_HEAVY_TANK] < (is_ultra ? 3 : 2) || pl->ai_personality >= 2)) {
          chosen_uid = 11; /* Panther! */
        } else if (pl->bldg_built[3] && pl->fuel >= 90.0f) {
          if ((en_armor >= 2 || pl->ai_personality == 3) && own_role[ROLE_TD] < (is_ultra ? 3 : 2)) chosen_uid = 8; /* StuG III */
          else if ((en_role[ROLE_INF] + en_role[ROLE_MORTAR]) >= 3 && own_role[ROLE_LIGHT_VEH] < (is_ultra ? 2 : 1) && pl->fuel >= 100.0f)
            chosen_uid = 10; /* Ostwind Flakpanzer! */
          else if (pl->fuel >= 120.0f) chosen_uid = 9; /* Panzer IV! */
          else chosen_uid = 8; /* StuG III */
        } else if (pl->bldg_built[2] && pl->fuel >= 30.0f && own_armor < 1 && !pl->bldg_built[3]) {
          chosen_uid = 7; /* SdKfz 222 20mm Scout Car — ALWAYS fields early light armor at T2! */
        } else if (!saving_for_tank) {
          if (pl->bldg_built[1] && own_role[ROLE_INF] < 1) {
            chosen_uid = 1; /* 1st Grenadier */
          } else if (pl->bldg_built[0] && own_role[ROLE_HMG] < 1) {
            chosen_uid = 2; /* Early MG42 from HQ (authentic CoH2 german_hq_mp!) */
          } else if (pl->bldg_built[1] && own_role[ROLE_INF] < 2) {
            chosen_uid = (pl->bldg_built[0] && pl->bldg_built[2]) ? 5 : 1; /* 2nd Gren / HQ Pgren */
          } else if (pl->bldg_built[1] && own_role[ROLE_MORTAR] < 1 && (en_role[ROLE_HMG] > 0 || pl->ai_diff >= AI_DIFF_HARD)) {
            chosen_uid = 3; /* GrW 34 Mortar */
          } else if (pl->bldg_built[0] && own_role[ROLE_HMG] < max_hmg) {
            chosen_uid = 2; /* 2nd MG42 from HQ */
          } else if (pl->bldg_built[1] && own_role[ROLE_INF] < max_inf) {
            if (pl->bldg_built[2] && srng_f01(&st->rng) < 0.55f) chosen_uid = 5; /* Panzergrenadier */
            else chosen_uid = 1; /* Grenadier */
          } else if (pl->bldg_built[2] && own_role[ROLE_AT_GUN] < max_at) {
            chosen_uid = 6; /* PaK 40 */
          } else if (pl->bldg_built[1] && own_role[ROLE_INF] < max_inf + 1) {
            chosen_uid = pl->bldg_built[2] ? 5 : 1;
          }
        }
      }
      if (chosen_uid < 0 || !sim_try_queue_unit(st, side, chosen_uid)) break;
      int ur = COH2_UNITS[pl->faction][chosen_uid].role;
      own_role[ur]++;
      if (COH2_UNITS[pl->faction][chosen_uid].is_vehicle) {
        own_armor++;
        if (ur != ROLE_LIGHT_VEH) own_tanks++;
      }
    }

    /* 3. Infantry/Support Commander Call-ins ONLY when NOT starving ready factory tanks! */
    if (ds->use_cmd_abils && !saving_for_tech && !saving_for_tank && !tank_fuel_ready) {
      if (pl->faction == COH2_FAC_GERMAN) {
        if (pl->cp >= 2.0f && pl->mp >= 340.0f &&
            own_role[ROLE_INF] < (is_ultra ? 6 : 5) && pl->callin_cd[0] <= 0.0f) {
          if (sim_try_queue_unit(st, side, 12)) own_role[ROLE_INF]++; /* Stormtroopers! */
        }
      } else {
        if (pl->cp >= 2.0f && pl->mp >= 360.0f &&
            own_role[ROLE_INF] < (is_ultra ? 6 : 5) && pl->callin_cd[0] <= 0.0f) {
          if (sim_try_queue_unit(st, side, 12)) own_role[ROLE_INF]++; /* Guards Rifle (PTRS)! */
        } else if (pl->cp >= 2.0f && pl->mp >= 340.0f &&
                   own_role[ROLE_MORTAR] < (is_ultra ? 2 : 1) && pl->callin_cd[1] <= 0.0f) {
          if (sim_try_queue_unit(st, side, 13)) own_role[ROLE_MORTAR]++; /* HM-120 Heavy Mortar! */
        }
      }
    }
  }

  /* Compute own vs visible enemy armor/army strength for realistic base push (only when truly dominating!) */
  bool push_enemy_base = (pl->ai_diff >= AI_DIFF_HARD && own_tanks >= 3 &&
                          own_pwr > en_pwr * 1.65f && (pl->vp >= en->vp - 40.0f || is_ultra));

  /* Squad tactical control scaled by authentic Relic default_skirmish_*.rgd parameters! */
  int cap_assigned = 0;
  int max_cap = ds->max_cap_tasks;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    SimSquad *s = &pl->sq[i];
    if (!s->alive || s->retreating || s->build_task_tier > 0) continue;
    const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];

    /* AI HQ reinforce/heal hold (only when difficulty allows reinforce, e.g. Standard/Hard/Expert/ULTRA!) */
    if (ds->should_reinforce && !u->is_vehicle && sim_dist(s->x, s->z, hqx, hqz) < 48.0f) {
      if ((pl->mp >= 45.0f && (float)s->n_models < (float)u->n_models * 0.75f) ||
          (pl->global_upg_heal && s->cur_model_hp < u->hp_model * 0.65f)) {
        s->dest_x = hqx; s->dest_z = hqz; s->target_pt = -1;
        continue;
      }
    }

    /* Retreat damaged infantry using authentic Relic retreat_delay_time_max (8s / 5s / 3s / 0s / 0s!) */
    if (!u->is_vehicle) {
      float ret_frac = (pl->ai_diff >= AI_DIFF_EXPERT) ? 0.45f : ((pl->ai_diff == AI_DIFF_HARD) ? 0.40f : ((pl->ai_diff == AI_DIFF_STANDARD) ? 0.32f : 0.18f));
      bool is_hurt = ((float)s->n_models / (float)u->n_models <= ret_frac) || (s->suppression >= 0.72f && s->n_models <= 2);
      float eff_ret_delay = ds->retreat_delay;
      if (pl->ai_diff == AI_DIFF_EXPERT && st->expert_ramp > 0.0f && st->expert_ramp < 0.999f) {
        float hr = COH2_AI_DIFFS[AI_DIFF_HARD].retreat_delay;
        eff_ret_delay = hr + st->expert_ramp * (eff_ret_delay - hr);
      }
      if (is_hurt && s->hurt_delay_t >= eff_ret_delay) {
        if (sim_dist(s->x, s->z, hqx, hqz) > 35.0f) {
          if (u->role == ROLE_AT_GUN) {
            /* Authentic CoH2: ZiS-3 & PaK 40 cannot T-retreat — AI manually pulls them back toward HQ! */
            s->dest_x = hqx; s->dest_z = hqz; s->target_pt = m->hq_node[pl->hq_side]; s->reverse_move = true;
            continue;
          }
          if (s->garrison_id >= 0) {
            st->gar_owner[s->garrison_id] = -1; st->gar_squad[s->garrison_id] = -1; s->garrison_id = -1;
          }
          s->retreating = true; s->hurt_delay_t = 0.0f; pl->retreats_done++;
          continue;
        }
      }
    } else if (s->cur_model_hp < u->hp_model * (pl->ai_diff >= AI_DIFF_EXPERT ? 0.42f : (pl->ai_diff == AI_DIFF_HARD ? 0.36f : 0.22f))) {
      /* Reverse damaged tank back to HQ for engineer repair */
      s->dest_x = hqx; s->dest_z = hqz; s->target_pt = m->hq_node[pl->hq_side]; s->reverse_move = true;
      continue;
    }

    /* Engineers repair damaged nearby vehicle first */
    if (u->role == ROLE_ENG && pl->ai_diff >= AI_DIFF_STANDARD) {
      int dmg_v = -1; float bd = 115.0f;
      for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
        if (!pl->sq[j].alive) continue;
        const Coh2UnitSpec *vu = &COH2_UNITS[pl->faction][pl->sq[j].unit_idx];
        if (vu->is_vehicle && pl->sq[j].cur_model_hp < vu->hp_model * 0.88f) {
          float d = sim_dist(s->x, s->z, pl->sq[j].x, pl->sq[j].z);
          if (d < bd) { bd = d; dmg_v = j; }
        }
      }
      if (dmg_v >= 0) { s->dest_x = pl->sq[dmg_v].x; s->dest_z = pl->sq[dmg_v].z; s->target_pt = -1; s->reverse_move = false; continue; }
    }

    /* Hard/Expert/ULTRA infantry recrew nearby abandoned team weapons (HMG/Mortar/AT)! */
    if (pl->ai_diff >= AI_DIFF_HARD && !u->is_vehicle && !u->is_team_weapon && s->n_models >= 3) {
      int near_drop = -1; float nd = 52.0f;
      for (int d = 0; d < SIM_MAX_DROPS; ++d) {
        if (!st->drops[d].active) continue;
        float dd = sim_dist(s->x, s->z, st->drops[d].x, st->drops[d].z);
        if (dd < nd) { nd = dd; near_drop = d; }
      }
      if (near_drop >= 0) {
        s->dest_x = st->drops[near_drop].x; s->dest_z = st->drops[near_drop].z; s->target_pt = -1; s->reverse_move = false;
        continue;
      }
    }

    /* Find highest-priority visible enemy (AT/Tanks hunt armor first!) */
    int near_e = -1; float near_d = 1e9f; float best_escore = -1e9f;
    for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
      if (!sim_is_enemy_visible(st, side, j)) continue;
      float d = sim_dist(s->x, s->z, en->sq[j].x, en->sq[j].z);
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][en->sq[j].unit_idx];
      float es = -d;
      if ((u->role == ROLE_AT_GUN || u->role == ROLE_TD || u->role == ROLE_HEAVY_TANK) && eu->is_vehicle) es += 45.0f;
      if (en->sq[j].marked_t > 0.0f) es += 35.0f;
      if (es > best_escore) { best_escore = es; near_d = d; near_e = j; }
    }

    /* Standard/Hard/Expert/ULTRA AI uses grenades, Molotovs, barrages & AT snares proactively */
    if (pl->ai_diff >= AI_DIFF_STANDARD && near_e >= 0 && u->abil != ABIL_NONE && s->ability_cd <= 0.0f) {
      SimSquad *es = &en->sq[near_e];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      if (u->abil == ABIL_AT_SNARE && eu->is_vehicle && near_d <= 22.0f && pl->muni >= 25.0f &&
          (pl->faction == COH2_FAC_GERMAN || pl->global_upg_snare)) {
        pl->muni -= 25.0f; s->ability_cd = 25.0f; es->engine_crit_t = 18.0f;
        sim_apply_damage(st, side, s, 1 - side, es, 100.0f, 0.0f, 0.0f);
        pl->abilities_used++;
      } else if (pl->faction == COH2_FAC_GERMAN && s->unit_idx == 1 && pl->ai_diff >= AI_DIFF_HARD &&
                 !eu->is_vehicle && near_d >= 12.0f && near_d <= 30.0f && pl->muni >= 25.0f) {
        /* Authentic Ostheer Grenadier Kar98k Rifle Grenade (proxy damage; never grant simulator-only reflex movement) */
        pl->muni -= 25.0f; s->ability_cd = 28.0f;
        float rg_dmg = (es->is_moving) ? 24.0f : 80.0f;
        sim_apply_damage(st, side, s, 1 - side, es, rg_dmg, (es->is_moving) ? 0.0f : 2.5f, 0.0f);
        sim_deform_terrain(st, es->x, es->z, 60.0f);
        pl->abilities_used++;
      } else if (u->abil == ABIL_GRENADE && pl->ai_diff >= AI_DIFF_HARD && !eu->is_vehicle && near_d <= 25.0f && pl->muni >= 30.0f) {
        pl->muni -= 30.0f; s->ability_cd = 30.0f;
        float gdmg = (es->is_moving) ? 24.0f : 85.0f;
        sim_apply_damage(st, side, s, 1 - side, es, gdmg, (es->is_moving) ? 0.0f : 2.5f, 0.0f);
        sim_deform_terrain(st, es->x, es->z, 65.0f);
        pl->abilities_used++;
      } else if (u->abil == ABIL_MOLOTOV && pl->ai_diff >= AI_DIFF_HARD && !eu->is_vehicle && es->garrison_id >= 0 && near_d <= 24.0f && pl->muni >= 15.0f) {
        pl->muni -= 15.0f; s->ability_cd = 25.0f; es->burn_t = 6.0f;
        st->gar_owner[es->garrison_id] = -1; st->gar_squad[es->garrison_id] = -1; es->garrison_id = -1;
        pl->abilities_used++;
      } else if (u->abil == ABIL_BARRAGE && pl->ai_diff >= AI_DIFF_HARD && !eu->is_vehicle &&
                 near_d <= u->range_max && near_d >= 24.0f &&
                 (!u->is_team_weapon || s->setup_prog >= u->setup_sec) &&
                 (u->role == ROLE_MORTAR || pl->muni >= 35.0f)) {
        /* Authentic installed RGD barrage costs: Mortars=0 Muni (38s), ZiS-3=35 Muni (30s), SU-76=35 Muni (80s)! */
        if (u->role != ROLE_MORTAR) {
          pl->muni -= 35.0f;
          s->ability_cd = (u->role == ROLE_TD) ? 80.0f : 30.0f;
        } else {
          s->ability_cd = 38.0f;
        }
        float bd = (es->is_moving) ? 16.0f : (s->unit_idx == 13 ? 62.0f : 52.0f);
        sim_apply_damage(st, side, s, 1 - side, es, bd, (es->is_moving) ? 0.0f : (u->aoe_rad >= 4.0f ? 2.5f : 1.5f), 0.14f);
        sim_deform_terrain(st, es->x, es->z, 80.0f);
        pl->abilities_used++;
      }
    }

    s->reverse_move = false;
    s->target_enemy = near_e;
    s->target_bias = (u->role == ROLE_AT_GUN || u->role == ROLE_TD || u->role == ROLE_HEAVY_TANK) ? 0.9f : 0.0f;

    /* Heavy/Medium Tank Base Assault when Hard/Expert/ULTRA AI has armor advantage! */
    if (push_enemy_base && u->is_vehicle && u->armor_front >= 90.0f && (near_e < 0 || near_d > 42.0f)) {
      s->dest_x = ehqx; s->dest_z = ehqz; s->target_pt = m->hq_node[en->hq_side];
      continue;
    }

    /* Stay garrisoned if already inside an intact building with enemies in range */
    if (s->garrison_id >= 0) {
      if (near_e >= 0 && near_d <= u->range_max * 1.15f && !st->gar_destroyed[s->garrison_id]) continue;
      st->gar_owner[s->garrison_id] = -1; st->gar_squad[s->garrison_id] = -1; s->garrison_id = -1;
    }

    /* Authentic CoH2 Built-in AI combat stop: engaged infantry (Standard+) STOP to garrison / take cover / fight
       instead of walking into cover fire at 0.175x capture-moving DPS! */
    bool ai_in_fight = (pl->ai_diff >= AI_DIFF_STANDARD && near_e >= 0 && near_d <= 36.0f &&
                        (sim_has_los(st, s->x, s->z, en->sq[near_e].x, en->sq[near_e].z) || s->suppression >= 0.25f));
    if (u->cap_rate > 0.01f && !u->is_team_weapon && !ai_in_fight && (cap_assigned < max_cap || near_d > 55.0f)) {
      int mode = (cap_assigned == 0) ? ORD_CAP_FUEL :
                 ((cap_assigned == 1) ? ORD_CAP_VP :
                 ((cap_assigned == 2 && pl->ai_diff >= AI_DIFF_HARD) ? ORD_CAP_CUTOFF :
                 ((cap_assigned % 2 == 1) ? ORD_CAP_VP : ORD_CAP_TERRITORY)));
      int pt = sim_find_best_point(st, side, s->x, s->z, mode);
      s->target_pt = pt;
      if (pt >= 0) { s->dest_x = m->pts[pt].x; s->dest_z = m->pts[pt].z; }
      cap_assigned++;
    } else if (near_e >= 0) {
      const SimSquad *es = &en->sq[near_e];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];

      /* Authentic CoH2 Built-in AI Team-Weapon discipline: MG42/Maxim garrison buildings vs infantry,
         and MG42/Mortar/PaK40 STAY DEPLOYED AND FIRE whenever target is already within range! */
      if (u->is_team_weapon) {
        if (pl->ai_diff >= AI_DIFF_STANDARD && u->role == ROLE_HMG && s->garrison_id < 0 &&
            !eu->is_vehicle && eu->role != ROLE_MORTAR && !(eu->role == ROLE_ENG && es->has_upgrade) && near_d < 46.0f) {
          int bg = -1; float bd = 18.0f;
          for (int g = 0; g < m->n_gars; ++g) {
            if (!st->gar_destroyed[g] && st->gar_owner[g] == -1 &&
                sim_dist(m->gar_x[g], m->gar_z[g], es->x, es->z) <= u->range_max * 0.96f) {
              float gd = sim_dist(s->x, s->z, m->gar_x[g], m->gar_z[g]);
              if (gd < bd) { bd = gd; bg = g; }
            }
          }
          if (bg >= 0) {
            s->dest_x = m->gar_x[bg]; s->dest_z = m->gar_z[bg]; s->target_pt = -1;
            if (bd < 7.5f) {
              s->garrison_id = bg; st->gar_owner[bg] = side; st->gar_squad[bg] = i;
              s->setup_prog = u->setup_sec;
            }
            continue;
          }
        }
        if (near_d <= u->range_max * 0.96f && near_d >= u->range_min + 2.0f) {
          s->dest_x = s->x; s->dest_z = s->z; s->target_pt = -1;
          float want_ang = atan2f(es->z - s->z, es->x - s->x);
          float adiff = fabsf(sim_wrap_angle(want_ang - s->facing)) * (180.0f / SIM_PI);
          if (s->setup_prog < u->setup_sec) { if (s->setup_prog <= 0.01f) s->facing = want_ang; }
          else if (u->arc_deg < 170.0f && adiff > u->arc_deg * 0.95f) {
            s->facing = want_ang; s->setup_prog = 0.0f;
          }
          continue;
        }
      }

      /* Standard/Hard/Expert/ULTRA infantry garrison intact nearby building or hold existing cover at 1.00x accuracy! */
      if (pl->ai_diff >= AI_DIFF_STANDARD && !u->is_vehicle && !u->is_team_weapon && !eu->is_vehicle && near_d < 40.0f) {
        int bg = -1; float bd = 18.0f;
        for (int g = 0; g < m->n_gars; ++g) {
          if (!st->gar_destroyed[g] && st->gar_owner[g] == -1) {
            float gd = sim_dist(s->x, s->z, m->gar_x[g], m->gar_z[g]);
            if (gd < bd) { bd = gd; bg = g; }
          }
        }
        if (bg >= 0) {
          s->dest_x = m->gar_x[bg]; s->dest_z = m->gar_z[bg]; s->target_pt = -1;
          if (bd < 7.0f) { s->garrison_id = bg; st->gar_owner[bg] = side; st->gar_squad[bg] = i; }
          continue;
        }
        char cur_ai_c = st->dyn_grid[map_gz(m, s->z)][map_gx(m, s->x)];
        if ((cur_ai_c == 'H' || cur_ai_c == 'L' || cur_ai_c == 'C') &&
            eu->role != ROLE_HMG && eu->role != ROLE_MORTAR &&
            near_d <= u->range_max * 0.95f && sim_has_los(st, s->x, s->z, es->x, es->z)) {
          s->dest_x = s->x; s->dest_z = s->z; s->target_pt = -1;
          continue;
        }
      }

      float ideal_r = u->range_max * (u->is_team_weapon || u->role == ROLE_TD ? 0.82f : 0.65f);
      if (eu->role == ROLE_MORTAR && !u->is_team_weapon) ideal_r = 10.0f;
      else if (eu->is_vehicle && u->abil == ABIL_AT_SNARE && s->ability_cd <= 0.0f && pl->muni >= 25.0f) ideal_r = 16.0f;
      float dx = s->x - es->x, dz = s->z - es->z;
      float d = sqrtf(dx * dx + dz * dz) + 1e-4f;
      float ang = atan2f(dz, dx);
      /* Authentic Relic pathing_detects_firing_arcs: swing wide around enemy HMG firing cone! */
      if (ds->threat_avoid && !u->is_vehicle && !u->is_team_weapon && eu->role == ROLE_HMG) {
        float hmg_to_s = atan2f(s->z - es->z, s->x - es->x);
        float cone_diff = fabsf(sim_wrap_angle(hmg_to_s - es->facing)) * (180.0f / SIM_PI);
        if (cone_diff <= eu->arc_deg + 15.0f) {
          ang += ((i & 1) ? 1.15f : -1.15f);
          ideal_r = 15.0f;
        }
      }
      float tx = coh2_clampf(es->x + cosf(ang) * ideal_r, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
      float tz = coh2_clampf(es->z + sinf(ang) * ideal_r, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
      /* Standard/Hard/Expert/ULTRA infantry snap to nearby heavy/light cover when engaging! */
      if (pl->ai_diff >= AI_DIFF_STANDARD && !u->is_vehicle && !u->is_team_weapon && eu->role != ROLE_HMG && eu->role != ROLE_MORTAR) {
        int tgx = map_gx(m, tx), tgz = map_gz(m, tz);
        int cdx = m->cover_dx[tgz][tgx], cdz = m->cover_dz[tgz][tgx];
        if (cdx || cdz) {
          int cx = tgx + cdx, cz = tgz + cdz;
          if (cx >= 0 && cx < m->gw && cz >= 0 && cz < m->gh) {
            char cc = st->dyn_grid[cz][cx];
            if (cc == 'H' || cc == 'L' || cc == 'C') {
              tx = map_cx(m, cx); tz = map_cz(m, cz);
            }
          }
        }
      }
      s->dest_x = tx; s->dest_z = tz;
      s->target_pt = -1;
      if (u->is_vehicle && d < ideal_r * 0.6f && pl->ai_diff >= AI_DIFF_HARD) s->reverse_move = true;
    } else {
      int pt = sim_find_best_point(st, side, s->x, s->z, ORD_CAP_VP);
      s->target_pt = pt;
      if (pt >= 0) { s->dest_x = m->pts[pt].x; s->dest_z = m->pts[pt].z; }
    }
  }
}

/* ============================================================================
   3. Combat Resolution, Cover, Armor Penetration, Suppression, Economy & VP Tick
   ============================================================================ */
static void sim_apply_damage_ex(SimState *st, int atk_side, SimSquad *atk, int def_side, SimSquad *def,
                                float dmg, float aoe_rad, float supp_add, bool credit_stats) {
  SimPlayer *ap = &st->p[atk_side], *dp = &st->p[def_side];
  const Coh2UnitSpec *du = &COH2_UNITS[dp->faction][def->unit_idx];
  if (!def->alive) return;

  if (!du->is_vehicle && supp_add > 0.0f && def->garrison_id < 0 && !def->retreating) {
    def->suppression = coh2_clampf(def->suppression + supp_add, 0.0f, 1.0f);
  }
  if (dmg <= 0.0f) return;

  def->out_of_combat_t = 0.0f;
  float actual_dmg = 0.0f;
  float overkill = 0.0f;

  if (du->is_vehicle) {
    float before_hp = fmaxf(0.0f, def->cur_model_hp);
    def->cur_model_hp -= dmg;
    float after_hp = fmaxf(0.0f, def->cur_model_hp);
    actual_dmg = before_hp - after_hp;
    def->model_hp[0] = def->cur_model_hp;
    if (def->cur_model_hp <= 0.0f) {
      def->alive = false;
      if (credit_stats) { ap->squads_killed++; ap->vehicles_killed++; }
      dp->squads_lost++; dp->vehicles_lost++;
    }
  } else {
    /* Authentic CoH2 per-model HP damage (spread small arms + multi-model HE splash -> wounded survivors need HQ Medics!) */
    if (aoe_rad >= 1.5f) {
      int k_hit = (aoe_rad >= 2.5f) ? 4 : 3;
      if (k_hit > def->n_models) k_hit = def->n_models;
      int start_m = (def->n_models > 1) ? (int)(srng_next(&st->rng) % (uint64_t)def->n_models) : 0;
      float m_mults[4] = {1.0f, 0.65f, 0.45f, 0.35f};
      for (int h = 0; h < k_hit; ++h) {
        int idx = (start_m + h) % def->n_models;
        if (idx < 6 && def->model_hp[idx] > 0.0f) {
          float before_m = def->model_hp[idx];
          def->model_hp[idx] -= dmg * m_mults[h];
          actual_dmg += before_m - fmaxf(0.0f, def->model_hp[idx]);
          if (def->model_hp[idx] < 0.0f) overkill += -def->model_hp[idx];
        }
      }
      int w = 0;
      for (int m_i = 0; m_i < def->n_models && m_i < 6; ++m_i) {
        if (def->model_hp[m_i] > 0.0f) def->model_hp[w++] = def->model_hp[m_i];
      }
      def->n_models = w;
    } else {
      /* Authentic CoH2 RGD burst.focus_fire=0 on HMGs (maxim_m1910_hmg_mp, hmg_team_mg42_mp):
         spread suppression bursts across all surviving models instead of focusing model[0]! */
      bool hmg_spread = (atk != NULL) && (COH2_UNITS[ap->faction][atk->unit_idx].role == ROLE_HMG);
      float rem = dmg;
      float max_chunk = hmg_spread ? 14.0f : (du->hp_model * 0.55f);
      while (rem > 0.0f && def->n_models > 0) {
        int idx = hmg_spread
                  ? ((def->n_models > 1) ? (int)(srng_next(&st->rng) % (uint64_t)def->n_models) : 0)
                  : ((def->n_models > 1 && (srng_next(&st->rng) % 5ULL) >= 3ULL)
                     ? (int)(srng_next(&st->rng) % (uint64_t)def->n_models) : 0);
        float chunk = (rem > max_chunk) ? max_chunk : rem;
        rem -= chunk;
        float before_m = fmaxf(0.0f, def->model_hp[idx]);
        def->model_hp[idx] -= chunk;
        actual_dmg += before_m - fmaxf(0.0f, def->model_hp[idx]);
        if (def->model_hp[idx] <= 0.0f) {
          overkill += -def->model_hp[idx];
          def->n_models--;
          if (idx < def->n_models) def->model_hp[idx] = def->model_hp[def->n_models];
        }
      }
    }
    sim_sync_squad_avg_hp(def, 0);
  }

  /* Credit damage, XP & CP strictly from actual surviving HP removed (no overkill/splash mismatch!) */
  if (actual_dmg > 0.0f) {
    if (credit_stats) ap->dmg_dealt += actual_dmg;
    dp->dmg_taken += actual_dmg;
    if (atk && credit_stats) atk->sq_dmg_dealt += actual_dmg;
    def->sq_dmg_taken += actual_dmg;
    if (credit_stats) ap->cp = fminf(16.0f, ap->cp + actual_dmg / 2600.0f);
    dp->cp = fminf(16.0f, dp->cp + actual_dmg / 3400.0f);
    if (atk) {
      atk->xp += actual_dmg * 0.4f;
      if (atk->vet < 3 && atk->xp >= (float)(atk->vet + 1) * 450.0f) atk->vet++;
    }
  }

  if (!du->is_vehicle) {
    if (def->n_models <= 0) {
      if (def->build_task_tier > 0 && def->build_task_tier < COH2_NUM_BLDGS) {
        dp->bldg_in_progress[def->build_task_tier] = false;
        def->build_task_tier = 0;
      }
      if (def->garrison_id >= 0) {
        st->gar_owner[def->garrison_id] = -1;
        st->gar_squad[def->garrison_id] = -1;
        def->garrison_id = -1;
      }
      /* Authentic CoH2 decrewed team weapons drop on ground for either side to recrew! */
      if (du->is_team_weapon && overkill < 110.0f) {
        for (int d = 0; d < SIM_MAX_DROPS; ++d) {
          if (!st->drops[d].active) {
            st->drops[d].active = true;
            st->drops[d].faction = dp->faction;
            st->drops[d].unit_idx = def->unit_idx;
            st->drops[d].x = def->x;
            st->drops[d].z = def->z;
            break;
          }
        }
      }
      def->alive = false;
      if (credit_stats) ap->squads_killed++;
      dp->squads_lost++;
    }
  }
}

static void sim_step_combat_and_world(SimState *st) {
  const Coh2Map *m = st->map;
  const float dt = SIM_DT;

  /* 1. Economy, Upkeep, Command Points, Production Queues, Construction, Healing & Reinforcing */
  int owned_pts[2] = {0, 0};
  for (int i = 0; i < m->n_pts; ++i) {
    if (st->pt_owner[i] == 0) owned_pts[0]++;
    else if (st->pt_owner[i] == 1) owned_pts[1]++;
  }

  int upd_first = (st->tick & 1);
  for (int si_u = 0; si_u < 2; ++si_u) {
    int side = upd_first ^ si_u;
    SimPlayer *pl = &st->p[side];
    const SimPlayer *en = &st->p[1 - side];
    bool is_ultra = (pl->ctrl_type == CTRL_BUILTIN_AI && pl->ai_diff == AI_DIFF_ULTRA);
    float hqx = m->hq_x[pl->hq_side], hqz = m->hq_z[pl->hq_side];

    /* Command Point passive gain & Commander cooldown timers */
    pl->cp = fminf(16.0f, pl->cp + (is_ultra ? 0.0075f : 0.0055f) * dt);
    if (pl->cmd_abil_cd > 0.0f) pl->cmd_abil_cd = fmaxf(0.0f, pl->cmd_abil_cd - dt);
    for (int c = 0; c < 3; ++c) {
      if (pl->callin_cd[c] > 0.0f) pl->callin_cd[c] = fmaxf(0.0f, pl->callin_cd[c] - dt);
    }

    float pop = 0.0f;
    for (int i = 0; i < SIM_MAX_SQUADS; ++i)
      if (pl->sq[i].alive) pop += COH2_UNITS[pl->faction][pl->sq[i].unit_idx].pop;
    pl->pop_used = pop;

    float fuel_m = 4.0f, muni_m = 6.0f;
    for (int i = 0; i < m->n_pts; ++i) {
      if (st->pt_owner[i] == side && st->pt_in_supply[side][i]) {
        fuel_m += m->pts[i].fuel_rate;
        muni_m += m->pts[i].muni_rate;
      }
    }
    float mp_m = fmaxf(135.0f, 295.0f - 1.35f * pop);
    if (pl->ctrl_type == CTRL_BUILTIN_AI) {
      const Coh2AiDiffSpec *ds = &COH2_AI_DIFFS[pl->ai_diff];
      float m_mp = ds->mp_mult, m_fu = ds->fuel_mult, m_mu = ds->muni_mult, m_cu = ds->catchup_mult;
      if (pl->ai_diff == AI_DIFF_EXPERT && st->expert_ramp > 0.0f && st->expert_ramp < 0.999f) {
        const Coh2AiDiffSpec *dh = &COH2_AI_DIFFS[AI_DIFF_HARD];
        float a = st->expert_ramp;
        m_mp = dh->mp_mult + a * (ds->mp_mult - dh->mp_mult);
        m_fu = dh->fuel_mult + a * (ds->fuel_mult - dh->fuel_mult);
        m_mu = dh->muni_mult + a * (ds->muni_mult - dh->muni_mult);
        m_cu = dh->catchup_mult + a * (ds->catchup_mult - dh->catchup_mult);
      } else if (pl->ai_diff == AI_DIFF_HARD && st->expert_ramp > 0.0f && st->expert_ramp < 0.999f) {
        /* Continuous Hard-AI resource curriculum ramp (training ONLY; all evals run at expert_ramp=1.0f = full 1.25x Hard!) */
        float a = st->expert_ramp;
        m_mp = 1.0f + a * (ds->mp_mult - 1.0f);
        m_fu = 1.0f + a * (ds->fuel_mult - 1.0f);
      }
      mp_m *= m_mp;
      fuel_m *= m_fu;
      muni_m *= m_mu;
      /* Real Relic default_skirmish_hardest.rgd catchup_max_manpower_bonus (Expert 1.20x) */
      if (m_cu > 1.0f && (pl->vp < en->vp - 15.0f || owned_pts[side] < owned_pts[1 - side])) {
        mp_m *= m_cu;
      }
    }
    pl->mp_income = mp_m; pl->fuel_income = fuel_m; pl->muni_income = muni_m;
    pl->mp += mp_m * (dt / 60.0f);
    float dfuel = fuel_m * (dt / 60.0f);
    pl->fuel += dfuel;
    pl->fuel_earned += dfuel;
    if (pl->fuel > pl->peak_fuel) pl->peak_fuel = pl->fuel;
    pl->muni += muni_m * (dt / 60.0f);

    sim_advance_production(st, side, dt);

    /* Update squad timers, movement, construction, retreat, healing, repair */
    for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
      SimSquad *s = &pl->sq[i];
      if (!s->alive) continue;
      const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];

      if (s->weapon_cd > 0.0f) s->weapon_cd -= dt;
      if (s->ability_cd > 0.0f) s->ability_cd -= dt;
      if (s->engine_crit_t > 0.0f) s->engine_crit_t -= dt;
      if (s->stun_t > 0.0f) s->stun_t -= dt;
      if (s->marked_t > 0.0f) s->marked_t = fmaxf(0.0f, s->marked_t - dt);
      if (s->reveal_t > 0.0f) s->reveal_t = fmaxf(0.0f, s->reveal_t - dt);
      s->out_of_combat_t += dt;
      if (s->suppression > 0.0f) s->suppression = fmaxf(0.0f, s->suppression - 0.055f * dt);

      /* Track Relic AI hurt & suppression timers + 0.5s tactical retreat evaluation (default_skirmish_hard.rgd) */
      if (!u->is_vehicle) {
        float h_frac = (float)s->n_models / (float)u->n_models;
        float sq_hp_f = ((float)s->n_models * s->cur_model_hp) / fmaxf(1.0f, (float)u->n_models * u->hp_model);
        if (s->suppression >= 0.25f && !s->retreating && s->garrison_id < 0) s->supp_t += dt;
        else s->supp_t = 0.0f;
        bool cap_hurt = (u->n_models <= 4 && s->n_models <= 2) || (h_frac <= 0.45f) || (sq_hp_f <= 0.35f);
        if (cap_hurt || s->suppression >= 0.70f) s->hurt_delay_t += dt;
        else s->hurt_delay_t = 0.0f;
        /* Separate tactical AI retreat evaluation every tick (0.5s) from 2.0s strategic replan:
           honors RGD fallback_capacity_ratio=0.50 (2/4 Ostheer!), fallback_squad_health_ratio=0.30,
           retreat_on_pinned=1, retreat_on_suppression=1 (4.0s reaction). */
        if (pl->ctrl_type == CTRL_BUILTIN_AI && pl->ai_diff >= AI_DIFF_HARD &&
            !s->retreating && s->build_task_tier == 0 && sim_dist(s->x, s->z, hqx, hqz) > 35.0f) {
          const Coh2AiDiffSpec *ds_r = &COH2_AI_DIFFS[pl->ai_diff];
          float ret_frac_r = (pl->ai_diff >= AI_DIFF_EXPERT) ? 0.45f : 0.40f;
          float eff_rd = ds_r->retreat_delay;
          if (pl->ai_diff == AI_DIFF_EXPERT && st->expert_ramp > 0.0f && st->expert_ramp < 0.999f) {
            float hr = COH2_AI_DIFFS[AI_DIFF_HARD].retreat_delay;
            eff_rd = hr + st->expert_ramp * (eff_rd - hr);
          }
          bool urgent_wipe = (s->n_models <= 1 || sq_hp_f <= 0.30f);
          bool low_mod_ret = (((h_frac <= 0.501f && s->n_models <= 2) || h_frac <= ret_frac_r) &&
                              s->hurt_delay_t >= fminf(eff_rd, 1.5f));
          bool pin_ret = (s->suppression >= 0.70f && s->supp_t >= (pl->ai_diff >= AI_DIFF_EXPERT ? 0.5f : 1.5f));
          bool supp_ret = (s->suppression >= 0.25f && s->supp_t >= 4.0f && s->n_models < u->n_models);
          if (urgent_wipe || low_mod_ret || pin_ret || supp_ret) {
            if (u->role == ROLE_AT_GUN) {
              s->dest_x = hqx; s->dest_z = hqz; s->target_pt = m->hq_node[pl->hq_side]; s->reverse_move = true;
            } else {
              if (s->garrison_id >= 0) {
                st->gar_owner[s->garrison_id] = -1; st->gar_squad[s->garrison_id] = -1; s->garrison_id = -1;
              }
              s->retreating = true; s->hurt_delay_t = 0.0f; s->supp_t = 0.0f; pl->retreats_done++;
            }
          }
        }
      }

      if (s->burn_t > 0.0f) {
        s->burn_t -= dt;
        sim_apply_damage(st, 1 - side, NULL, side, s, 14.0f * dt, 2.0f, 0.0f);
        if (!s->alive) continue;
      }

      /* Reinforce completion (cancels if squad leaves HQ radius) */
      float d_hq = sim_dist(s->x, s->z, hqx, hqz);
      if (s->reinf_timer > 0.0f) {
        if (d_hq > 48.0f) {
          s->reinf_timer = 0.0f;
        } else {
          s->reinf_timer -= dt;
          if (s->reinf_timer <= 0.0f && s->n_models < u->n_models) {
            if (s->n_models < 6) s->model_hp[s->n_models] = u->hp_model;
            s->n_models++;
            sim_sync_squad_avg_hp(s, 0); /* Authentic CoH2: new recruit is 80 HP; wounded survivors stay wounded without HQ Medics! */
          }
        }
      }

      /* Authentic CoH2 HQ healing: ZERO passive healing unless HQ is alive AND HQ Medics upgrade is purchased! */
      if (!u->is_vehicle && pl->bldg_built[0] && pl->bldg_hp[0] > 0.0f &&
          pl->global_upg_heal && d_hq < 36.0f && s->cur_model_hp < u->hp_model) {
        for (int m_i = 0; m_i < s->n_models && m_i < 6; ++m_i) {
          if (s->model_hp[m_i] < u->hp_model) {
            s->model_hp[m_i] = fminf(u->hp_model, s->model_hp[m_i] + 8.5f * dt);
          }
        }
        sim_sync_squad_avg_hp(s, 0);
      }

      /* Soviet Guards Motor 6CP Passive: Vehicle Crew Self-Repair when stationary & out of combat! */
      if (pl->cmd_available && pl->faction == COH2_FAC_SOVIET && pl->cp >= 6.0f && u->is_vehicle &&
          !s->is_moving && s->out_of_combat_t >= 6.0f && s->cur_model_hp < u->hp_model) {
        s->cur_model_hp = fminf(u->hp_model, s->cur_model_hp + 14.0f * dt);
        if (s->cur_model_hp >= u->hp_model * 0.80f) s->engine_crit_t = 0.0f;
      }

      /* Base building construction (authentic CoH2 RGD per-model build speed: 4-man engineer builds T2=20s, T3=42.5s, T4=37.5s!) */
      if (s->build_task_tier > 0) {
        if (d_hq > 28.0f) {
          sim_move_toward(st, s, hqx, hqz, m->hq_node[pl->hq_side], u->speed, dt, false, false);
        } else {
          s->build_prog += dt * (float)(s->n_models > 0 ? s->n_models : 1);
          const Coh2BldgSpec *b = &COH2_BLDGS[pl->faction][s->build_task_tier];
          if (s->build_prog >= b->build_sec) {
            pl->bldg_built[s->build_task_tier] = true;
            pl->bldg_in_progress[s->build_task_tier] = false;
            pl->bldg_hp[s->build_task_tier] = b->hp;
            if (pl->bldg_done_sec[s->build_task_tier] < 0.0f) pl->bldg_done_sec[s->build_task_tier] = st->sim_sec;
            if ((float)s->build_task_tier > pl->tech_reached) pl->tech_reached = (float)s->build_task_tier;
            s->build_task_tier = 0;
            s->build_prog = 0.0f;
          }
        }
        continue;
      }

      /* Retreat movement */
      if (s->retreating) {
        if (d_hq < 20.0f) {
          s->retreating = false;
          s->suppression = 0.0f;
        } else {
          /* Authentic CoH2 RGD posture_speed_modifier = +2.0 m/s on retreat (3.0 -> 5.0 m/s) */
          sim_move_toward(st, s, hqx, hqz, m->hq_node[pl->hq_side], u->speed + 2.0f, dt, false, false);
        }
        continue;
      }

      /* Explicit infantry recrew of visible adjacent abandoned team weapon (strictly conserves models, HP & queued popcap!) */
      if (!u->is_vehicle && !u->is_team_weapon && s->n_models >= 3 && s->garrison_id < 0 &&
          (pl->ctrl_type == CTRL_BUILTIN_AI || s->order_mode == ORD_SUPPORT_REP)) {
        for (int d = 0; d < SIM_MAX_DROPS; ++d) {
          if (!st->drops[d].active) continue;
          float dd = sim_dist(s->x, s->z, st->drops[d].x, st->drops[d].z);
          if (dd <= fminf(10.5f, u->sight) && sim_has_los(st, s->x, s->z, st->drops[d].x, st->drops[d].z)) {
            int drop_role = COH2_UNITS[st->drops[d].faction][st->drops[d].unit_idx].role;
            int own_uid = (pl->faction == COH2_FAC_SOVIET)
                          ? (drop_role == ROLE_HMG ? 5 : (drop_role == ROLE_MORTAR ? 6 : 7))
                          : (drop_role == ROLE_HMG ? 2 : (drop_role == ROLE_MORTAR ? 3 : 6));
            const Coh2UnitSpec *wu = &COH2_UNITS[pl->faction][own_uid];
            int take = (wu->n_models < 3) ? wu->n_models : 3;
            if (take > s->n_models - 1) take = s->n_models - 1;
            float qpop = pl->pop_used;
            for (int q = 0; q < pl->prod_q_len; ++q) qpop += COH2_UNITS[pl->faction][pl->prod_q_unit[q]].pop;
            if (take >= 1 && qpop + wu->pop <= sim_player_pop_cap(pl)) {
              int nsq = sim_spawn_squad(st, side, own_uid);
              if (nsq >= 0) {
                pl->sq[nsq].x = st->drops[d].x;
                pl->sq[nsq].z = st->drops[d].z;
                pl->sq[nsq].n_models = take;
                for (int m_i = 0; m_i < take && m_i < 6; ++m_i) {
                  int src_i = s->n_models - 1 - m_i;
                  float mhp = (src_i >= 0 && src_i < 6) ? fminf(wu->hp_model, s->model_hp[src_i]) : wu->hp_model;
                  pl->sq[nsq].model_hp[m_i] = mhp;
                }
                s->n_models -= take;
                sim_sync_squad_avg_hp(&pl->sq[nsq], 0);
                sim_sync_squad_avg_hp(s, 0);
                pl->pop_used += wu->pop; /* Immediate refresh prevents same-tick over-popcap! */
                st->drops[d].active = false;
                pl->recrews_done++;
              }
            }
            break;
          }
        }
      }

      /* Engineer field repair of adjacent damaged friendly vehicle */
      if (u->role == ROLE_ENG && s->stun_t <= 0.0f) {
        for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
          if (!pl->sq[j].alive) continue;
          const Coh2UnitSpec *vu = &COH2_UNITS[pl->faction][pl->sq[j].unit_idx];
          if (vu->is_vehicle && pl->sq[j].cur_model_hp < vu->hp_model &&
              sim_dist(s->x, s->z, pl->sq[j].x, pl->sq[j].z) < 12.0f) {
            pl->sq[j].cur_model_hp = fminf(vu->hp_model, pl->sq[j].cur_model_hp + 24.0f * dt);
            pl->sq[j].engine_crit_t = 0.0f;
            break;
          }
        }
      }

      /* Regular movement (with authentic RGD team-weapon teardown & locked setup facing!) */
      s->is_moving = false;
      if (s->garrison_id < 0 && s->stun_t <= 0.0f) {
        float dist_dest = sim_dist(s->x, s->z, s->dest_x, s->dest_z);
        float tw_td = (u->role == ROLE_HMG) ? ((pl->faction == COH2_FAC_GERMAN) ? 2.5f : 1.25f)
                                            : ((u->role == ROLE_AT_GUN) ? 1.5f : 1.0f);
        if (u->is_team_weapon && s->teardown_rem > 0.0f) {
          s->teardown_rem = fmaxf(0.0f, s->teardown_rem - dt);
          s->setup_prog = 0.0f;
        } else if (dist_dest > 2.5f) {
          if (u->is_team_weapon && s->setup_prog > 0.01f) {
            s->teardown_rem = fmaxf(0.0f, tw_td - dt);
            s->setup_prog = 0.0f;
          } else {
            float spd = u->is_team_weapon ? (u->speed * 0.85f) : u->speed;
            if (s->suppression >= 0.70f) spd *= 0.12f;
            else if (s->suppression >= 0.25f) spd *= 0.50f;
            bool crush = (u->is_vehicle && u->armor_front >= 30.0f);
            sim_move_toward(st, s, s->dest_x, s->dest_z, s->target_pt, spd, dt, s->reverse_move, crush);
            s->is_moving = true;
            if (u->is_team_weapon) s->setup_prog = 0.0f;
          }
        } else if (u->is_team_weapon) {
          /* Authentic CoH2 team-weapon auto-facing: lock facing once setup begins; re-pack if target leaves arc! */
          float ftx = m->hq_x[en->hq_side], ftz = m->hq_z[en->hq_side];
          if (s->target_enemy >= 0 && s->target_enemy < SIM_MAX_SQUADS && sim_is_enemy_visible(st, side, s->target_enemy)) {
            ftx = en->sq[s->target_enemy].x; ftz = en->sq[s->target_enemy].z;
          }
          float want_ang = atan2f(ftz - s->z, ftx - s->x);
          float ang_diff = fabsf(sim_wrap_angle(want_ang - s->facing)) * (180.0f / SIM_PI);
          if (s->setup_prog <= 0.01f) {
            s->facing = want_ang;
            s->setup_prog += dt;
          } else if (s->setup_prog < u->setup_sec) {
            s->setup_prog += dt;
          } else if (u->arc_deg < 170.0f && ang_diff > u->arc_deg * 0.90f &&
                     s->target_enemy >= 0 && sim_is_enemy_visible(st, side, s->target_enemy)) {
            s->facing = want_ang;
            s->setup_prog = 0.0f;
            s->teardown_rem = tw_td * 0.65f;
          }
        }
      }
    }
  }

  /* 2. Capture Point Progress & Victory Point Drain */
  for (int i = 0; i < m->n_pts; ++i) {
    int cappers[2] = {0, 0};
    float cap_pow[2] = {0.0f, 0.0f};
    for (int side = 0; side < 2; ++side) {
      const SimPlayer *pl = &st->p[side];
      for (int sq = 0; sq < SIM_MAX_SQUADS; ++sq) {
        const SimSquad *s = &pl->sq[sq];
        if (!s->alive || s->retreating || s->garrison_id >= 0 || s->suppression >= 0.70f) continue;
        const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];
        if (u->cap_rate <= 0.01f) continue;
        if (sim_dist(s->x, s->z, m->pts[i].x, m->pts[i].z) <= 13.0f) {
          cappers[side]++;
          cap_pow[side] += u->cap_rate;
        }
      }
    }
    st->pt_capping_side[i] = -1;
    for (int cap_s = 0; cap_s < 2; ++cap_s) {
      if (cappers[cap_s] <= 0 || cappers[1 - cap_s] > 0) continue;
      st->pt_capping_side[i] = cap_s;
      float rate = (0.045f + 0.015f * fminf(2.0f, cap_pow[cap_s])) * dt;
      bool cap_done = false;
      if (st->pt_owner[i] == 1 - cap_s) {
        st->pt_cap[i] -= rate * 1.4f; /* decapping is faster than capping */
        if (st->pt_cap[i] <= 0.0f) {
          st->pt_owner[i] = -1; st->pt_cap_owner[i] = -1; st->pt_cap[i] = 0.0f; cap_done = true;
        }
      } else if (st->pt_owner[i] == -1) {
        /* Authentic CoH2 neutral capture ownership: enemy partial progress MUST be reverted to 0 before capping! */
        if (st->pt_cap_owner[i] == 1 - cap_s && st->pt_cap[i] > 0.0f) {
          st->pt_cap[i] -= rate * 1.4f;
          if (st->pt_cap[i] <= 0.0f) { st->pt_cap[i] = 0.0f; st->pt_cap_owner[i] = -1; }
        } else {
          st->pt_cap_owner[i] = cap_s;
          st->pt_cap[i] += rate;
          if (st->pt_cap[i] >= 1.0f) {
            st->pt_owner[i] = cap_s; st->pt_cap_owner[i] = cap_s; st->pt_cap[i] = 1.0f;
            st->p[cap_s].pts_captured++; cap_done = true;
          }
        }
      } else if (st->pt_owner[i] == cap_s && st->pt_cap[i] < 1.0f) {
        /* Authentic CoH2: recover own partially-decapped point back to 1.0 when enemy leaves! */
        st->pt_cap[i] = fminf(1.0f, st->pt_cap[i] + rate);
      }
      if (cap_done || st->pt_owner[i] != cap_s) {
        float val = (m->pts[i].kind == PT_VICTORY) ? 2.6f : ((m->pts[i].kind == PT_FUEL) ? 2.4f : 0.95f);
        /* Split capture credit fairly across cappers[cap_s] so stacking squads never multiplies PPO cap reward! */
        float c_inc = ((cap_done ? 0.65f : rate * 1.2f) * val) / (float)cappers[cap_s];
        for (int sq = 0; sq < SIM_MAX_SQUADS; ++sq) {
          SimSquad *s = &st->p[cap_s].sq[sq];
          if (s->alive && !s->retreating && s->garrison_id < 0 && s->suppression < 0.70f &&
              COH2_UNITS[st->p[cap_s].faction][s->unit_idx].cap_rate > 0.01f &&
              sim_dist(s->x, s->z, m->pts[i].x, m->pts[i].z) <= 13.0f) s->sq_cap_credit += c_inc;
        }
      }
      break;
    }
  }

  /* VP drain (exact CoH2 rate: 1 VP/3s for 2-1, 1 VP/1.5s for 3-0) */
  int vp_held[2] = {0, 0};
  for (int i = 0; i < m->n_pts; ++i)
    if (m->pts[i].kind == PT_VICTORY && st->pt_owner[i] >= 0) vp_held[st->pt_owner[i]]++;
  if (vp_held[0] > vp_held[1]) {
    float drain = (vp_held[0] - vp_held[1] >= 2) ? (dt / 1.5f) : (dt / 3.0f);
    st->p[1].vp = fmaxf(0.0f, st->p[1].vp - drain);
  } else if (vp_held[1] > vp_held[0]) {
    float drain = (vp_held[1] - vp_held[0] >= 2) ? (dt / 1.5f) : (dt / 3.0f);
    st->p[0].vp = fmaxf(0.0f, st->p[0].vp - drain);
  }
  st->p[0].vp_lead_integral += (st->p[0].vp - st->p[1].vp) * (dt / 500.0f);
  st->p[1].vp_lead_integral += (st->p[1].vp - st->p[0].vp) * (dt / 500.0f);

  /* 3. Squad-vs-Squad Direct & Indirect Combat (alternating first-strike side each tick -> zero Side-0 bias!) */
  int first_side = (st->tick & 1);
  for (int si = 0; si < 2; ++si) {
    int side = first_side ^ si;
    SimPlayer *ap = &st->p[side], *dp = &st->p[1 - side];
    for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
      SimSquad *a = &ap->sq[i];
      if (!a->alive || a->retreating || a->stun_t > 0.0f || a->build_task_tier > 0) continue;
      const Coh2UnitSpec *au = &COH2_UNITS[ap->faction][a->unit_idx];
      if (au->is_team_weapon && (a->setup_prog < au->setup_sec || a->teardown_rem > 0.0f)) continue;
      if (a->weapon_cd > 0.0f) continue;

      /* Pick best valid visible target within weapon range & arc */
      int best_t = -1;
      float best_score = -1e9f;
      for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
        const SimSquad *e = &dp->sq[j];
        if (!e->alive) continue;
        float d = sim_dist(a->x, a->z, e->x, e->z);
        if (d > au->range_max || d < au->range_min) continue;
        if (!sim_is_enemy_combat_visible(st, side, j)) continue;
        /* Direct-fire weapons require unobstructed TrueSight LOS (indirect mortar shoots over buildings!) */
        if (au->role != ROLE_MORTAR && !sim_has_los(st, a->x, a->z, e->x, e->z)) continue;
        /* Team weapons garrisoned inside intact buildings fire 360 deg out of windows (authentic CoH2!) */
        if (au->is_team_weapon && au->arc_deg < 170.0f && a->garrison_id < 0) {
          float ang = atan2f(e->z - a->z, e->x - a->x);
          float diff = fabsf(sim_wrap_angle(ang - a->facing)) * (180.0f / SIM_PI);
          if (diff > au->arc_deg) continue;
        } else if (au->is_vehicle && au->arc_deg < 90.0f) {
          /* Authentic CoH2 fixed-casemate TD firing arc (SU-76 5 deg / SU-85 15 deg / StuG 15 deg):
             unlike 360-turret T-34/76 & T-34/85, casemate TDs cannot shoot broadside while driving! */
          float ang = atan2f(e->z - a->z, e->x - a->x);
          float diff = fabsf(sim_wrap_angle(ang - a->facing)) * (180.0f / SIM_PI);
          if (diff > au->arc_deg + (a->is_moving ? 10.0f : 22.0f)) {
            if (!a->is_moving) {
              float turn = sim_wrap_angle(ang - a->facing);
              float max_turn = 0.85f * dt; /* realistic hull traverse ~48 deg/s */
              a->facing = sim_wrap_angle(a->facing + coh2_clampf(turn, -max_turn, max_turn));
            }
            continue;
          }
        }
        const Coh2UnitSpec *eu = &COH2_UNITS[dp->faction][e->unit_idx];
        /* AT guns/TDs prioritize armor; infantry/HMGs prioritize non-vehicles + model focus-fire target_enemy & target_bias */
        float sc = -d * 0.05f;
        bool has_schreck = (ap->faction == COH2_FAC_GERMAN && a->unit_idx == 5 && a->has_upgrade);
        bool can_harm = has_schreck || !(au->pen_near < 15.0f && eu->is_vehicle && eu->armor_front > 15.0f);
        if ((au->role == ROLE_AT_GUN || au->role == ROLE_TD || has_schreck) && eu->is_vehicle) sc += 8.0f;
        else if (!can_harm) sc -= 8.0f;
        else if (!eu->is_vehicle) sc += 2.0f;
        if (eu->is_vehicle || eu->role == ROLE_HMG) sc += 2.5f * a->target_bias;
        else sc -= 1.5f * a->target_bias;
        /* Honor explicit focus-fire attack order (1:1 with live RelicCoH2 opcode=43 attack_squad!) */
        if (j == a->target_enemy && can_harm) sc += 3.5f;
        if (sc > best_score) { best_score = sc; best_t = j; }
      }
      if (best_t < 0) {
        /* If no enemy squad in range, attack enemy base tech buildings / HQ if pushing enemy base! */
        int target_b = -1;
        float best_bd = au->range_max;
        for (int b = COH2_NUM_BLDGS - 1; b >= 0; --b) {
          if (!dp->bldg_built[b] || dp->bldg_hp[b] <= 0.0f) continue;
          float bd = sim_dist(a->x, a->z, dp->bldg_x[b], dp->bldg_z[b]);
          if (bd <= best_bd && (au->role == ROLE_MORTAR || sim_has_los(st, a->x, a->z, dp->bldg_x[b], dp->bldg_z[b]))) {
            best_bd = bd; target_b = b;
            if (b > 0) break; /* Focus tech buildings first before HQ */
          }
        }
        if (target_b >= 0) {
          float cyc = au->cycle_near;
          float bdmg = (au->is_vehicle || au->aoe_rad >= 1.2f || au->role == ROLE_AT_GUN)
                       ? (au->dmg * au->shots_cycle * 0.85f)
                       : ((float)a->n_models * au->dmg * au->shots_cycle * 0.12f);
          if (a->has_upgrade && au->role == ROLE_ENG) bdmg *= 2.5f;
          float b_before = dp->bldg_hp[target_b];
          dp->bldg_hp[target_b] = fmaxf(0.0f, b_before - bdmg);
          float actual_bdmg = b_before - dp->bldg_hp[target_b];
          ap->dmg_dealt += actual_bdmg;
          dp->dmg_taken += actual_bdmg;
          if (dp->bldg_hp[target_b] <= 0.0f) {
            dp->bldg_hp[target_b] = 0.0f;
            if (target_b > 0) {
              dp->bldg_built[target_b] = false;
              ap->bldgs_killed++; dp->bldgs_lost++;
            }
          }
          a->weapon_cd = fmaxf(dt, cyc);
        }
        continue;
      }

      SimSquad *t = &dp->sq[best_t];
      const Coh2UnitSpec *tu = &COH2_UNITS[dp->faction][t->unit_idx];
      float d = sim_dist(a->x, a->z, t->x, t->z);
      float rfrac = coh2_clampf(d / au->range_max, 0.0f, 1.0f);

      /* Interpolate CoH2 near/far accuracy, penetration, cycle time */
      float acc = au->acc_near + (au->acc_far - au->acc_near) * rfrac;
      float pen = au->pen_near + (au->pen_far - au->pen_near) * rfrac;
      float cyc = au->cycle_near + (au->cycle_far - au->cycle_near) * rfrac;
      bool mortar_shell_hit = true;
      if (au->role == ROLE_MORTAR) {
        /* Authentic CoH2 indirect mortar scatter: range-dependent miss probability (~70-85% miss in open!)
           plus real Hard/Expert AI repositioning out of mortar shells (kills double-mortar cheese 1:1 with live!). */
        cyc = fmaxf(cyc, 8.5f);
        if (d < 22.0f) continue; /* inside minimum firing range — helpless when rushed! */
        float rng_sc = coh2_clampf(1.15f - 0.50f * rfrac, 0.55f, 1.05f);
        float hit_p = 0.16f * rng_sc;
        if (t->is_moving || t->retreating) hit_p = 0.05f;
        else if (tu->is_vehicle) hit_p = 0.05f;
        else if (t->garrison_id >= 0 || tu->is_team_weapon) hit_p = 0.28f * rng_sc;
        if (srng_f01(&st->rng) > hit_p) {
          mortar_shell_hit = false;
          sim_deform_terrain(st, t->x, t->z, au->dmg * 0.45f);
          a->weapon_cd = fmaxf(dt, cyc);
        } else {
          acc = 0.48f + 0.35f * srng_f01(&st->rng); /* single-shell hit deals realistic 38-66 base splash! */
        }
        /* Real CoH2 Built-in AI (Standard+) repositions infantry/team-weapons when shelled by mortars! */
        if (dp->ctrl_type == CTRL_BUILTIN_AI && !tu->is_vehicle && !t->retreating && t->suppression < 0.70f &&
            t->garrison_id < 0 && srng_f01(&st->rng) < COH2_AI_DIFFS[dp->ai_diff].dodge_chance * 0.65f) {
          float ang_m = atan2f(t->z - a->z, t->x - a->x) + ((best_t & 1) ? 1.45f : -1.45f);
          t->dest_x = coh2_clampf(t->x + cosf(ang_m) * 14.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
          t->dest_z = coh2_clampf(t->z + sinf(ang_m) * 14.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
          t->target_pt = -1;
        }
        if (!mortar_shell_hit) continue;
      } else if (au->is_vehicle && !tu->is_vehicle && au->aoe_rad >= 0.70f) {
        /* Authentic CoH2 Tank & Autocannon HE Ground-Scatter Splash vs Infantry (verified from t34_76mm_mp.rgd!):
           In real CoH2, acc=0.05 is direct-hit on 1 model, while 90%+ of anti-infantry kills come from
           HE area_effect splash (0.75m 222 / 1.75m T-70 / 1.88m T-34 & P4 / 2.0m Ostwind / 3.0m Tiger)! */
        float splash_p = coh2_clampf(0.14f + 0.11f * au->aoe_rad, 0.18f, 0.48f);
        splash_p *= (1.12f - 0.30f * rfrac);
        if (t->is_moving || t->retreating) splash_p *= 0.68f;
        acc = fmaxf(acc * tu->target_size, splash_p);
      } else {
        acc = fminf(0.95f, acc * tu->target_size);
      }
      /* Exact RGD moving.accuracy_multiplier = 0.50 on both rifles and tank guns! */
      if (a->is_moving) acc *= 0.50f;
      /* Squads actively capturing an unowned point in real CoH2 FULL_CAPTURE suffer severe fire penalty */
      if (!au->is_vehicle && a->target_pt >= 0 && a->target_pt < m->n_pts &&
          st->pt_owner[a->target_pt] != side &&
          sim_dist(a->x, a->z, m->pts[a->target_pt].x, m->pts[a->target_pt].z) <= 13.0f) {
        acc *= 0.35f;
      }

      /* Veterancy + upgrade + Commander aura/debuff modifiers */
      acc *= (1.0f + 0.12f * a->vet) * (1.0f - 0.10f * t->vet);
      float dmg_mult = 1.0f;
      bool is_pgren_schreck = false;
      if (a->has_upgrade) {
        if (au->role == ROLE_ENG) { dmg_mult = 1.9f; } /* Flamethrower! */
        else if (ap->faction == COH2_FAC_GERMAN && a->unit_idx == 5) {
          /* Authentic Ostheer Panzergrenadier 2x Panzerschreck upgrade (ONLY uid=5, NOT rifle Grenadiers!) */
          if (tu->is_vehicle) { pen = 150.0f; cyc = 5.4f; is_pgren_schreck = true; }
          else { dmg_mult = 0.65f; } /* 2 of 4 men carry AT tubes instead of StG-44s */
        } else {
          dmg_mult = 1.38f; /* MG42 LMG / PPSh / DP-28 / STG-44 anti-infantry upgrade */
        }
      }
      /* Authentic installed-RGD target_type_table['infantry'].damage_multiplier = 0.25 on 75mm_pak_40_mp.rgd & zis3_76mm_m1942__at_gun_mp.rgd */
      if (au->role == ROLE_AT_GUN && !tu->is_vehicle) {
        dmg_mult *= 0.25f;
      }
      /* Soviet Guards Rifle carry 2x PTRS-41 AT rifles (real CoH2 anti-light/med armor chip!) */
      if (ap->faction == COH2_FAC_SOVIET && a->unit_idx == 12 && tu->is_vehicle) {
        dmg_mult *= 1.85f;
      }
      /* Mark Vehicle debuff (+35% incoming damage!) */
      if (t->marked_t > 0.0f) {
        dmg_mult *= 1.35f;
      }
      /* Ostheer Command Panzer IV Aura (+10% acc for friendlies, -15% incoming dmg within 45m!) */
      if (ap->faction == COH2_FAC_GERMAN) {
        for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
          if (ap->sq[k].alive && ap->sq[k].unit_idx == 13 &&
              sim_dist(a->x, a->z, ap->sq[k].x, ap->sq[k].z) <= 45.0f) { acc *= 1.10f; break; }
        }
      }
      if (dp->faction == COH2_FAC_GERMAN) {
        for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
          if (dp->sq[k].alive && dp->sq[k].unit_idx == 13 &&
              sim_dist(t->x, t->z, dp->sq[k].x, dp->sq[k].z) <= 45.0f) { dmg_mult *= 0.85f; break; }
        }
      }
      if (a->suppression >= 0.70f) acc *= 0.25f;
      else if (a->suppression >= 0.25f) acc *= 0.55f;
      if (t->retreating) acc *= (tu->role == ROLE_AT_GUN ? 0.50f : 0.40f);

      /* Dynamic Terrain Cover, Directional Flanking Negation, Craters & Destructible Garrisons! */
      int tgx = map_gx(m, t->x), tgz = map_gz(m, t->z);
      char tcell = st->dyn_grid[tgz][tgx];
      float supp_mult = 1.0f;
      if (!tu->is_vehicle) {
        bool cover_applied = false;
        if (t->garrison_id >= 0) {
          if (au->role == ROLE_MORTAR || (a->has_upgrade && au->role == ROLE_ENG)) dmg_mult *= 1.85f;
          else { acc *= 0.48f; dmg_mult *= 0.55f; supp_mult = 0.0f; }
          cover_applied = true;
        } else if (d >= 10.0f && (tcell == 'H' || tcell == 'L' || tcell == 'C')) {
          /* Authentic CoH2 directional cover: flanking behind wall normal OR <10m point-blank negates cover! */
          bool cover_active = true;
          if (tcell != 'C') {
            float cnx = m->cover_nx[tgz][tgx], cnz = m->cover_nz[tgz][tgx];
            if (cnx != 0.0f || cnz != 0.0f) {
              float to_ax = (a->x - t->x) / (d + 1e-4f);
              float to_az = (a->z - t->z) / (d + 1e-4f);
              if (to_ax * cnx + to_az * cnz < -0.25f) cover_active = false; /* Flanked! */
            }
          }
          if (cover_active) {
            if (tcell == 'H') {
              if (au->role != ROLE_MORTAR && au->aoe_rad < 1.5f) { acc *= 0.50f; dmg_mult *= 0.70f; supp_mult = 0.25f; }
              else if (au->aoe_rad >= 1.5f) { dmg_mult *= 0.78f; }
            } else { /* 'L' light cover or 'C' blast crater */
              acc *= 0.78f; supp_mult = 0.65f;
            }
            cover_applied = true;
          }
        }
        if (!cover_applied && tu->role == ROLE_AT_GUN && t->setup_prog >= tu->setup_sec && !t->is_moving &&
            au->role != ROLE_MORTAR && au->aoe_rad < 1.5f) {
          /* Authentic CoH2 AT-gun steel gun shield: directional frontal cover (+/-65 deg), applies even if wall cover was flanked! */
          float inc_a = atan2f(a->z - t->z, a->x - t->x);
          float rel_a = fabsf(sim_wrap_angle(inc_a - t->facing)) * (180.0f / SIM_PI);
          if (rel_a < 65.0f) { acc *= 0.60f; dmg_mult *= 0.78f; supp_mult = 0.45f; cover_applied = true; }
        }
        if (!cover_applied && t->is_moving && (tcell == '.' || tcell == 'R')) {
          /* Moving across open ground / roads without cover exposes squads to incoming fire! */
          acc = fminf(0.95f, acc * 1.15f);
        }
        /* Authentic CoH2 RGD target_suppressed_multipliers (acc=0.50, sup=0.50/0.65) & target_pinned_multipliers (acc=0.25, sup=0.10) */
        if (t->garrison_id < 0 && !t->retreating && au->role != ROLE_MORTAR && au->aoe_rad < 1.5f) {
          if (t->suppression >= 0.70f) {
            acc *= 0.25f;
            supp_mult *= 0.10f;
          } else if (t->suppression >= 0.25f) {
            acc *= 0.50f;
            supp_mult *= (ap->faction == COH2_FAC_SOVIET && au->role == ROLE_HMG) ? 0.65f : 0.50f;
          }
        }
      }

      /* Directional Armor & Penetration check for vehicles */
      float pen_prob = 1.0f;
      if (tu->is_vehicle) {
        float incoming_ang = atan2f(a->z - t->z, a->x - t->x);
        float rel_ang = fabsf(sim_wrap_angle(incoming_ang - t->facing)) * (180.0f / SIM_PI);
        float armor = (rel_ang < 65.0f) ? tu->armor_front : ((rel_ang > 115.0f) ? tu->armor_rear : (0.75f * tu->armor_front));
        pen_prob = coh2_clampf(pen / fmaxf(1.0f, armor), 0.0f, 1.0f);
        if (armor < 6.0f && pen_prob < 0.45f) pen_prob = 0.45f; /* open-topped M3A1 vulnerable to rifles/MG42! */
        else if (pen < 5.0f && armor >= 15.0f) pen_prob = 0.0f; /* small arms bounce off tanks! */
      }

      /* Fire volley (authentic CoH2 range-interpolated burst shot count!) */
      float total_dmg = 0.0f;
      if (is_pgren_schreck) {
        /* Authentic 2x Panzerschreck volley: up to 2 rockets (120 dmg each) on 5.4s reload cycle! */
        int n_tubes = (a->n_models >= 2) ? 2 : a->n_models;
        total_dmg = (float)n_tubes * 120.0f * coh2_clampf(acc * 0.72f, 0.08f, 0.85f) * pen_prob * dmg_mult;
      } else {
        int n_fire = (au->is_vehicle || au->is_team_weapon) ? 1 : a->n_models;
        float eff_shots = au->shots_cycle + (au->shots_cycle_far - au->shots_cycle) * rfrac;
        float expected_hits = (float)n_fire * eff_shots * coh2_clampf(acc, 0.02f, 0.95f) * pen_prob;
        total_dmg = expected_hits * au->dmg * dmg_mult;
      }
      /* Add realistic coaxial MG damage vs infantry for tanks (with CoH2 range, move, cover & retreat falloff!) */
      if (au->is_vehicle && !tu->is_vehicle && au->coax_dps > 0.0f) {
        float coax_hit = (0.55f - 0.30f * rfrac) * (a->is_moving ? 0.50f : 1.0f);
        if (t->garrison_id >= 0) coax_hit *= 0.45f;
        else if (tcell == 'H') coax_hit *= 0.50f;
        else if (tcell == 'L' || tcell == 'C') coax_hit *= 0.78f;
        if (t->retreating) coax_hit *= 0.45f;
        total_dmg += au->coax_dps * cyc * coax_hit;
      }
      /* Add stochastic variance (~±20%) so outcomes aren't brittle step functions */
      total_dmg *= (0.85f + 0.30f * srng_f01(&st->rng));
      float supp_add = au->supp_dps * cyc * supp_mult;

      /* Explosive rounds deform terrain: destroy walls/sandbags & form blast craters 'C'! */
      if (au->aoe_rad >= 1.2f || au->role == ROLE_MORTAR) {
        sim_deform_terrain(st, t->x, t->z, au->dmg * 0.65f);
      }

      /* Destructible Garrison Building HP & Collapse */
      if (au->role != ROLE_MORTAR) a->reveal_t = 3.5f; /* Authentic CoH2 direct-fire muzzle reveal in FOW! */
      int gid = t->garrison_id;
      sim_apply_damage(st, side, a, 1 - side, t, total_dmg, au->aoe_rad, supp_add);

      /* Authentic CoH2 AoE Suppression (HMG suppresses entire stacked infantry blob within 13m!)
         and Anti-Blob HE Splash (Mortars/Tank HE shells splash stacked squads within 7m!) */
      if (supp_add > 0.0f || au->aoe_rad >= 1.5f) {
        for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
          if (k == best_t) continue;
          SimSquad *other = &dp->sq[k];
          if (!other->alive || other->retreating) continue;
          const Coh2UnitSpec *ou = &COH2_UNITS[dp->faction][other->unit_idx];
          if (ou->is_vehicle) continue;
          float sd = sim_dist(t->x, t->z, other->x, other->z);
          if (supp_add > 0.0f && sd <= 13.0f && other->garrison_id < 0) {
            other->suppression = coh2_clampf(other->suppression + supp_add * 0.70f, 0.0f, 1.0f);
          }
          if (au->aoe_rad >= 1.5f && sd <= 7.5f) {
            sim_apply_damage(st, side, a, 1 - side, other, total_dmg * 0.45f, 0.0f, 0.0f);
          }
        }
      }
      if (gid >= 0 && !st->gar_destroyed[gid]) {
        float g_mult = (au->role == ROLE_MORTAR || au->aoe_rad >= 1.5f || (a->has_upgrade && au->role == ROLE_ENG)) ? 2.2f : 0.45f;
        st->gar_hp[gid] -= fmaxf(total_dmg, au->aoe_rad >= 1.2f ? au->dmg * 0.5f : 0.0f) * g_mult;
        if (st->gar_hp[gid] <= 0.0f) {
          st->gar_hp[gid] = 0.0f;
          st->gar_destroyed[gid] = true;
          st->gars_destroyed++;
          /* Building collapses to rubble 'L' — dynamically opens TrueSight LOS! */
          int ggx = map_gx(m, m->gar_x[gid]), ggz = map_gz(m, m->gar_z[gid]);
          st->dyn_grid[ggz][ggx] = 'L';
          st->cover_hp[ggz][ggx] = 65;
          st->terrain_changes++;
          int occ = st->gar_squad[gid];
          int own = st->gar_owner[gid];
          st->gar_owner[gid] = -1; st->gar_squad[gid] = -1;
          if (own >= 0 && occ >= 0 && st->p[own].sq[occ].alive) {
            SimSquad *os = &st->p[own].sq[occ];
            os->garrison_id = -1;
            os->stun_t = 2.5f;
            sim_apply_damage(st, side, a, own, os, 95.0f, 2.0f, 0.35f);
          }
        }
      }
      a->weapon_cd = fmaxf(dt, cyc);
    }

    /* Authentic CoH2 Base Sector Defensive AT/MG Emplacements (only while HQ is still standing!) */
    float hqx = m->hq_x[ap->hq_side], hqz = m->hq_z[ap->hq_side];
    if (st->base_mg_cd[side][0] > 0.0f) st->base_mg_cd[side][0] -= dt;
    if (ap->bldg_hp[0] > 0.0f && st->base_mg_cd[side][0] <= 0.0f) {
      int hits = 0;
      for (int j = 0; j < SIM_MAX_SQUADS && hits < 2; ++j) {
        SimSquad *e = &dp->sq[j];
        if (!e->alive) continue;
        if (sim_dist(hqx, hqz, e->x, e->z) <= 44.0f) {
          const Coh2UnitSpec *eu = &COH2_UNITS[dp->faction][e->unit_idx];
          float dmg = eu->is_vehicle ? 72.0f : 44.0f;
          /* HQ defensive emplacements protect base without inflating player vehicles_killed/squads_killed fitness! */
          sim_apply_damage_ex(st, side, NULL, 1 - side, e, dmg, 0.0f, 0.45f, false);
          hits++;
        }
      }
      if (hits > 0) st->base_mg_cd[side][0] = 1.2f;
    }
  }
}

/* ============================================================================
   4. Complete 1v1 Match Runner (Returns Winner + Rich Shaped Fitness!)
   ============================================================================ */
static void sim_init_match_ex(SimState *st, const Coh2Map *map,
                              int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                              int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                              uint64_t seed, bool swap_spawns, int override_ai_pers) {
  memset(st, 0, sizeof(*st));
  st->map = map;
  /* SplitMix64 mixing eliminates XOR bit correlation across nearby seeds (fixes S1^S2==2 personality lockstep!) */
  uint64_t ms = srng_mix64(seed);
  st->rng.s = ms ? ms : 0x9e3779b97f4a7c15ULL;
  st->winner = -1;

  /* Copy per-match mutable terrain grid & cover durability (supports cover destruction & shell craters!) */
  memcpy(st->dyn_grid, map->grid, sizeof(st->dyn_grid));
  for (int z = 0; z < map->gh; ++z) {
    for (int x = 0; x < map->gw; ++x) {
      char c = st->dyn_grid[z][x];
      st->cover_hp[z][x] = (c == 'H') ? 160 : ((c == 'L') ? 80 : ((c == 'G') ? 255 : 0));
    }
  }

  for (int i = 0; i < map->n_pts; ++i) { st->pt_owner[i] = -1; st->pt_cap_owner[i] = -1; st->pt_capping_side[i] = -1; }
  for (int i = 0; i < map->n_gars; ++i) {
    st->gar_owner[i] = -1; st->gar_squad[i] = -1;
    st->gar_hp[i] = 480.0f; st->gar_destroyed[i] = false;
  }

  int facs[2] = { fac0, fac1 };
  int ctrls[2] = { ctrl0, ctrl1 };
  int diffs[2] = { diff0, diff1 };
  const Coh2LnnMoeModel *mods[2] = { m0, m1 };

  for (int s = 0; s < 2; ++s) {
    SimPlayer *pl = &st->p[s];
    pl->faction = facs[s];
    pl->ctrl_type = ctrls[s];
    pl->ai_diff = diffs[s];
    int rand_pers = (int)((srng_next(&st->rng) >> 32) % 4ULL);
    pl->ai_personality = (override_ai_pers >= 0 && override_ai_pers < 4 && ctrls[s] == CTRL_BUILTIN_AI) ? override_ai_pers : rand_pers;
    if (ctrls[s] != CTRL_BUILTIN_AI) (void)srng_next(&st->rng);
    pl->cmd_available = ctrls[s] == CTRL_BUILTIN_AI;
    pl->model = mods[s];
    pl->hq_side = swap_spawns ? (1 - s) : s;
    pl->mp = 440.0f;
    pl->fuel = 15.0f;
    pl->muni = 0.0f;
    pl->vp = SIM_START_VP;
    pl->bldg_built[0] = true; /* HQ starts built (3000 HP, matching real CoH2 hq_mp!) */
    pl->bldg_hp[0] = 3000.0f;
    pl->phase_unlocked[0] = true;
    pl->phase_unlocked[1] = true;
    for (int t = 0; t < COH2_NUM_BLDGS; ++t) {
      pl->phase_done_sec[t] = (t <= 1) ? 0.0f : -1.0f;
      pl->bldg_done_sec[t] = (t == 0) ? 0.0f : -1.0f;
    }
    pl->first_at_sec = -1.0f;
    pl->first_med_tank_sec = -1.0f;
    for (int t = 2; t < COH2_NUM_BLDGS; ++t) {
      pl->phase_unlocked[t] = (pl->faction != COH2_FAC_GERMAN);
      if (pl->phase_unlocked[t]) pl->phase_done_sec[t] = 0.0f;
    }
    pl->phase_researching = 0;
    pl->phase_rem = 0.0f;
    pl->reinf_gate_open = true;
    float hqx = map->hq_x[pl->hq_side], hqz = map->hq_z[pl->hq_side];
    float dir_x = (hqx > 0.0f) ? -1.0f : 1.0f;
    pl->bldg_x[0] = hqx; pl->bldg_z[0] = hqz;
    for (int t = 1; t < COH2_NUM_BLDGS; ++t) {
      pl->bldg_x[t] = hqx + dir_x * (14.0f + 3.0f * (float)t);
      pl->bldg_z[t] = hqz + ((float)t - 2.5f) * 9.0f;
    }
    /* Starting squad: 1 Combat Engineer (Soviet) or 1 Pioneer (Ostheer) */
    sim_spawn_squad(st, s, 0);
    pl->pop_used = COH2_UNITS[pl->faction][0].pop;
  }
  sim_update_supply(st);
  /* Low-latency direct-bridge DR: 0.5s..2.0s (1, 2, 3, 4 ticks) matching optimized 5ms-poll / 2ms-SCAR live bridge! */
  static const int dr_periods[4] = { 1, 2, 3, 4 };
  st->model_micro_period = dr_periods[(srng_next(&st->rng) >> 32) % 4ULL];
  st->expert_ramp = 1.0f;
}

static inline void sim_init_match(SimState *st, const Coh2Map *map,
                                  int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                  int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                  uint64_t seed, bool swap_spawns) {
  sim_init_match_ex(st, map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, seed, swap_spawns, -1);
}

enum { SIM_END_ONGOING, SIM_END_VP, SIM_END_ANNIHILATION, SIM_END_TRUNCATED };

static inline bool sim_check_terminal(SimState *st) {
  bool eliminated[2] = {true, true};
  for (int s = 0; s < 2; ++s)
    for (int b = 0; b < COH2_NUM_BLDGS; ++b)
      if (st->p[s].bldg_built[b] && st->p[s].bldg_hp[b] > 0.0f) eliminated[s] = false;
  if (eliminated[0] || eliminated[1]) {
    st->end_reason = SIM_END_ANNIHILATION;
    st->winner = eliminated[0] == eliminated[1] ? -1 : (eliminated[0] ? 1 : 0);
  } else if (st->p[0].vp <= 0.0f || st->p[1].vp <= 0.0f) {
    st->end_reason = SIM_END_VP;
    st->winner = st->p[0].vp == st->p[1].vp ? -1 : (st->p[0].vp > st->p[1].vp ? 0 : 1);
  } else {
    return false;
  }
  return true;
}

static SimResult sim_run_match_stratified(const Coh2Map *map,
                                          int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                          int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                          uint64_t seed, bool swap_spawns, int override_ai_pers,
                                          int fixed_micro_period, float expert_ramp, int tick_budget) {
  SimState st;
  sim_init_match_ex(&st, map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, seed, swap_spawns, override_ai_pers);
  if (fixed_micro_period > 0) st.model_micro_period = fixed_micro_period;
  st.expert_ramp = (expert_ramp > 0.0f && expert_ramp <= 1.0f) ? expert_ramp : 1.0f;
  int mic_p = st.model_micro_period;
  int mac_p = (mic_p > 4) ? mic_p : 4;

  for (st.tick = 0; st.tick < tick_budget; ++st.tick) {
    st.sim_sec = (float)st.tick * SIM_DT;

    if ((st.tick & 3) == 0) sim_update_supply(&st); /* every 2.0s */
    sim_refresh_visibility(&st);

    int dec_first = (st.tick & 1);
    for (int si_d = 0; si_d < 2; ++si_d) {
      int side = dec_first ^ si_d;
      if (st.p[side].ctrl_type == CTRL_LNN_MOE) {
        if ((st.tick % mac_p) == 0) sim_model_macro_step(&st, side, SIM_DT * (float)mac_p);
        if ((st.tick % mic_p) == 0) sim_model_micro_step(&st, side, SIM_DT * (float)mic_p);
      } else {
        /* Authentic AI replan interval scaling: Easy=7s, Std=3s, Hard=2s, Expert=1.5s, ULTRA=1.0s! Zero phase offset! */
        int exp_period = (st.expert_ramp > 0.0f && st.expert_ramp < 0.50f) ? 4 : 3;
        int period = (st.p[side].ai_diff >= AI_DIFF_ULTRA) ? 2 :
                     ((st.p[side].ai_diff == AI_DIFF_EXPERT) ? exp_period :
                     ((st.p[side].ai_diff == AI_DIFF_HARD) ? 4 :
                     ((st.p[side].ai_diff == AI_DIFF_STANDARD) ? 6 : 14)));
        if ((st.tick % period) == 0) sim_builtin_ai_step(&st, side);
      }
    }

    sim_step_combat_and_world(&st);

    if (sim_check_terminal(&st)) break;
  }

  if (st.end_reason == SIM_END_ONGOING) {
    st.end_reason = SIM_END_TRUNCATED;
    st.sim_sec = tick_budget * SIM_DT;
  }

  SimResult res;
  memset(&res, 0, sizeof(res));
  res.winner = st.winner;
  res.end_reason = st.end_reason;
  res.sim_sec = st.sim_sec;
  res.terrain_changes = st.terrain_changes;
  res.gars_destroyed = st.gars_destroyed;
  res.micro_period = st.model_micro_period;
  for (int s = 0; s < 2; ++s) {
    const SimPlayer *pl = &st.p[s], *en = &st.p[1 - s];
    res.vp[s] = pl->vp;
    res.squads_killed[s] = pl->squads_killed;
    res.squads_lost[s] = pl->squads_lost;
    res.vehicles_killed[s] = pl->vehicles_killed;
    res.med_tanks_built[s] = pl->med_tanks_built;
    res.at_guns_built[s] = pl->at_guns_built;
    res.hmg_built[s] = pl->hmg_built;
    res.early_hmg_built[s] = pl->early_hmg_built;
    res.ai_personality[s] = pl->ai_personality;
    res.first_at_sec[s] = pl->first_at_sec;
    res.first_med_tank_sec[s] = pl->first_med_tank_sec;
    int pr = 1, br = 0;
    for (int t = 0; t < COH2_NUM_BLDGS; ++t) {
      res.phase_done_sec[s][t] = pl->phase_done_sec[t];
      res.bldg_done_sec[s][t] = pl->bldg_done_sec[t];
      if (pl->phase_unlocked[t] && t > pr) pr = t;
      if (pl->bldg_done_sec[t] >= 0.0f && t > br) br = t;
    }
    res.phase_reached[s] = pr;
    res.bldg_reached[s] = br;
    res.pts_captured[s] = pl->pts_captured;
    res.retreats_done[s] = pl->retreats_done;
    res.reinforces_done[s] = pl->reinforces_done;
    res.cmd_callins_done[s] = pl->cmd_callins_done;
    res.recrews_done[s] = pl->recrews_done;
    res.tech_reached[s] = pl->tech_reached;
    res.fuel_earned[s] = pl->fuel_earned;
    res.peak_fuel[s] = pl->peak_fuel;
    res.upg_heal[s] = pl->global_upg_heal ? 1 : 0;
    res.upg_snare[s] = pl->global_upg_snare ? 1 : 0;
    res.dmg_dealt[s] = pl->dmg_dealt;
    res.moe_balance[s] = coh2_moe_balance_score(&pl->moe_usage);
    memcpy(res.mac_hits[s], pl->moe_usage.mac_hits, sizeof(res.mac_hits[s]));
    memcpy(res.mic_hits[s], pl->moe_usage.mic_hits, sizeof(res.mic_hits[s]));

    /* v6.3 Win-Dominant Combined-Arms Fitness:
         1. Massive terminal victory (+60 vs -20 = 80pt cliff!) so WINNING always dominates every shaping term
         2. Strong VP margin (±16.7pt) & VP-lead integral (±6pt) -> smooth dense gradient from ULTRA -435 VP -> WINS!
         3. Combat K/L & anti-armor destruction + T-34/76, T-34/85, P4, Panther, Tiger bonus (anti-SU76) as tie-breakers! */
    float win_term = res.winner < 0 ? 0.0f
      : (res.winner == s ? 60.0f + 8.0f * fmaxf(0.0f, 1.0f - st.sim_sec / (tick_budget * SIM_DT)) : -20.0f);
    float vp_margin = (pl->vp - en->vp) / 30.0f;
    if (pl->bldg_hp[0] <= 0.0f) vp_margin = fminf(vp_margin, -12.0f); /* HQ annihilation negates any VP lead mirage! */
    float vp_time = coh2_clampf(pl->vp_lead_integral / 100.0f, -6.0f, 6.0f);
    float combat = coh2_clampf((pl->dmg_dealt - pl->dmg_taken) / 2200.0f
                 + 0.45f * (float)pl->squads_killed - 0.65f * (float)pl->squads_lost
                 + 1.95f * (float)pl->vehicles_killed - 0.55f * (float)pl->vehicles_lost, -7.0f, 9.0f);
    float pres_bonus = 0.02f * fminf(12.0f, (float)pl->retreats_done)
                     - ((pl->retreats_done > 25) ? (0.08f * fminf(60.0f, (float)(pl->retreats_done - 25))) : 0.0f)
                     + 0.02f * fminf(20.0f, (float)pl->reinforces_done)
                     + 0.50f * fminf(5.0f, (float)pl->cmd_callins_done)
                     + 0.25f * fminf(3.0f, (float)pl->recrews_done);
    float base_term = 0.60f * (float)pl->bldgs_killed - 0.90f * (float)pl->bldgs_lost
                    - 2.0f * (1.0f - pl->bldg_hp[0] / 3000.0f);
    float fuel_adv = coh2_clampf((pl->fuel_earned - en->fuel_earned * 0.55f) / 350.0f, -1.0f, 1.5f);
    int sq_upgs = 0;
    for (int q = 0; q < SIM_MAX_SQUADS; ++q) if (pl->sq[q].alive && pl->sq[q].has_upgrade) sq_upgs++;
    float map_ctrl = 0.08f * fminf(30.0f, (float)pl->pts_captured)
                   + 0.90f * pl->tech_reached
                   + ((pl->bldg_built[4] && (pl->faction == COH2_FAC_SOVIET || pl->med_tanks_built >= 1)) ? 1.50f : 0.0f)
                   + 3.50f * fminf(1.5f, pl->fuel_earned / 380.0f)
                   - ((pl->fuel_earned < 220.0f) ? (2.00f * (1.0f - pl->fuel_earned / 220.0f)) : 0.0f)
                   + 1.50f * fuel_adv
                   + 0.30f * fminf(4.0f, (float)pl->tanks_built)
                   + 2.40f * fminf(3.0f, (float)pl->med_tanks_built)
                   - 1.00f * fminf(3.0f, (float)pl->su76_built)
                   + (pl->global_upg_heal ? 0.40f : 0.0f)
                   + (pl->global_upg_snare ? 0.30f : 0.0f)
                   + 0.25f * fminf(4.0f, (float)sq_upgs);
    float spend_pen = (pl->mp > 700.0f) ? -fminf(2.0f, (pl->mp - 700.0f) / 400.0f) : 0.0f;
    if (pl->fuel > 130.0f) {
      float f_div = pl->bldg_built[4] ? 80.0f : 55.0f;
      spend_pen -= fminf(3.0f, (pl->fuel - 130.0f) / f_div); /* convert surplus fuel into T3/T4 + T-34/76, T-34/85, P4, Panther! */
    }
    float moe_bonus = (pl->ctrl_type == CTRL_LNN_MOE) ? (1.2f * res.moe_balance[s]) : 0.0f;
    res.fitness[s] = win_term + vp_margin + vp_time + combat + pres_bonus + base_term + map_ctrl + spend_pen + moe_bonus;
  }
  return res;
}

static inline SimResult sim_run_match_ramp(const Coh2Map *map,
                                           int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                           int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                           uint64_t seed, bool swap_spawns, int fixed_micro_period,
                                           float expert_ramp, int tick_budget) {
  return sim_run_match_stratified(map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1,
                                  seed, swap_spawns, -1, fixed_micro_period, expert_ramp, tick_budget);
}

static SimResult sim_run_match_ex(const Coh2Map *map,
                                  int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                  int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                  uint64_t seed, bool swap_spawns, int fixed_micro_period) {
  return sim_run_match_ramp(map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, seed, swap_spawns, fixed_micro_period, 1.0f, SIM_EVAL_MAX_TICKS);
}

static SimResult sim_run_match(const Coh2Map *map,
                               int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                               int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                               uint64_t seed, bool swap_spawns) {
  return sim_run_match_ramp(map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, seed, swap_spawns, 0, 1.0f, SIM_MAX_TICKS);
}

#endif /* COH2_SIM_CORE_H */
