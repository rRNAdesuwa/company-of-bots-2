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
#define SIM_MAX_QUEUE     4
#define SIM_DT            0.5f
#define SIM_MAX_TICKS     3000 /* 1500s = 25 min intense 1v1 skirmish */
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
static inline uint64_t srng_next(SimRng *r) {
  uint64_t x = r->s;
  x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
  r->s = x ? x : 0x9e3779b97f4a7c15ULL;
  return r->s * 0x2545F4914F6CDD1DULL;
}
static inline float srng_f01(SimRng *r) {
  return (float)((srng_next(r) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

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
  float cur_model_hp;    /* HP of lead damaged model (or vehicle HP) */
  float suppression;     /* 0..1 (>=0.25 suppressed, >=0.70 pinned) */
  bool retreating;
  int garrison_id;       /* -1 if none */
  float setup_prog;      /* 0..setup_sec for team weapons */
  float weapon_cd;
  float ability_cd;
  float engine_crit_t;   /* >0 if snared by AT grenade / Panzerfaust */
  float stun_t;          /* >0 if rammed */
  float burn_t;          /* >0 if hit by Molotov/flame */
  float marked_t;        /* >0 if hit by Mark Vehicle (+35% damage taken + FOW reveal!) */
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
  float bldg_hp[COH2_NUM_BLDGS];       /* HQ=3000 HP, Tech buildings=1000 HP (real CoH2!) */
  float bldg_x[COH2_NUM_BLDGS];
  float bldg_z[COH2_NUM_BLDGS];
  bool global_upg_snare;  /* Soviet AT grenade/Molotov or Ostheer medics/upgrades */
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
  float pt_cap[SIM_MAX_PTS];     /* 0..1 progress for pt_owner */
  int pt_capping_side[SIM_MAX_PTS];
  bool pt_in_supply[2][SIM_MAX_PTS];
  bool vis_enemy[2][SIM_MAX_SQUADS]; /* cached TrueSight FOW visibility per tick */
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
  int winner;                    /* -1=draw, 0=p0, 1=p1 */
  SimRng rng;
} SimState;

typedef struct {
  int winner;                    /* 0 or 1 (-1 draw) */
  float sim_sec;
  float vp[2];
  int squads_killed[2];
  int squads_lost[2];
  int vehicles_killed[2];
  int med_tanks_built[2];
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

/* Step a squad toward target (tx, tz) using precomputed flow field when heading to a map node,
   or direct local collision-avoiding step for combat maneuvering. Heavy vehicles crush light cover! */
static inline void sim_move_toward(SimState *st, SimSquad *s, float tx, float tz,
                                   int flow_node, float speed, float dt, bool reverse, bool can_crush) {
  const Coh2Map *m = st->map;
  float vx = tx - s->x, vz = tz - s->z;
  float d = sqrtf(vx * vx + vz * vz);
  if (d < 1.2f) return;

  float step_x = vx / d, step_z = vz / d;
  if (flow_node >= 0 && flow_node < m->n_pts + 2 && d > 12.0f) {
    int gx = map_gx(m, s->x), gz = map_gz(m, s->z);
    uint16_t cur_d = m->flow_dist[flow_node][gz][gx];
    int bx = gx, bz = gz;
    uint16_t best_d = cur_d;
    static const int d8[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
    for (int k = 0; k < 8; ++k) {
      int nx = gx + d8[k][0], nz = gz + d8[k][1];
      if (nx < 0 || nx >= m->gw || nz < 0 || nz >= m->gh) continue;
      if (st->dyn_grid[nz][nx] == '#') continue;
      uint16_t nd = m->flow_dist[flow_node][nz][nx];
      if (nd < best_d) { best_d = nd; bx = nx; bz = nz; }
    }
    if (bx != gx || bz != gz) {
      float wx = map_cx(m, bx) - s->x, wz = map_cz(m, bz) - s->z;
      float wd = sqrtf(wx * wx + wz * wz);
      if (wd > 0.1f) { step_x = wx / wd; step_z = wz / wd; }
    }
  }

  /* Road speed bonus (+15%) */
  int cgx = map_gx(m, s->x), cgz = map_gz(m, s->z);
  float spd = speed;
  if (st->dyn_grid[cgz][cgx] == 'R') spd *= 1.15f;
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
    /* Slide along axis if blocked */
    int ngx1 = map_gx(m, nx), ngz0 = map_gz(m, s->z);
    int ngx0 = map_gx(m, s->x), ngz1 = map_gz(m, nz);
    if (st->dyn_grid[ngz0][ngx1] != '#') s->x = nx;
    else if (st->dyn_grid[ngz1][ngx0] != '#') s->z = nz;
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
      if (!es->alive) { st->vis_enemy[viewer][j] = false; continue; }
      if (cheat || es->marked_t > 0.0f) { st->vis_enemy[viewer][j] = true; continue; }
      bool seen = false;
      float dx0 = es->x - hqx, dz0 = es->z - hqz;
      if (dx0 * dx0 + dz0 * dz0 <= 55.0f * 55.0f) seen = true;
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
          float dx = es->x - s->x, dz = es->z - s->z;
          if (dx * dx + dz * dz <= r * r && sim_has_los(st, s->x, s->z, es->x, es->z)) {
            seen = true; break;
          }
        }
      }
      st->vis_enemy[viewer][j] = seen;
    }
  }
}

static inline bool sim_is_enemy_visible(const SimState *st, int viewer, int enemy_sq_idx) {
  return st->vis_enemy[viewer][enemy_sq_idx] && st->p[1 - viewer].sq[enemy_sq_idx].alive;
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
      s->garrison_id = -1;
      s->target_pt = -1;
      s->target_enemy = -1;
      if (u->is_vehicle) {
        pl->tanks_built++;
        if (pl->faction == COH2_FAC_SOVIET) {
          if (unit_idx == 10 || unit_idx == 14) pl->med_tanks_built++; /* T-34/76 & T-34/85 */
          else if (unit_idx == 9) pl->su76_built++;                    /* SU-76 */
        } else {
          if (unit_idx == 9 || unit_idx == 11 || unit_idx == 13 || unit_idx == 14) pl->med_tanks_built++;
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
  float frac = u->is_vehicle ? (s->cur_model_hp / u->hp_model) : ((float)s->n_models / (float)u->n_models);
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
    if (!sim_is_enemy_visible(st, side, j)) continue;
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

static int sim_find_best_point(const SimState *st, int side, float sx, float sz, int mode) {
  const Coh2Map *m = st->map;
  int enemy = 1 - side;
  bool use_threat = (st->p[side].ctrl_type == CTRL_BUILTIN_AI && COH2_AI_DIFFS[st->p[side].ai_diff].threat_avoid);
  int best = -1;
  float best_score = -1e9f;
  const SimPlayer *self_pl = &st->p[side];
  /* Precompute safest HQ-side target Fuel point for Supply-Chain ORD_CAP_FUEL! */
  int tgt_fuel = -1;
  float hqx_f = m->hq_x[self_pl->hq_side], hqz_f = m->hq_z[self_pl->hq_side];
  float ehqx_f = m->hq_x[st->p[enemy].hq_side], ehqz_f = m->hq_z[st->p[enemy].hq_side];
  int hqn_f = m->hq_node[self_pl->hq_side];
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
  for (int i = 0; i < m->n_pts; ++i) {
    int owner = st->pt_owner[i];
    if (owner == side && st->pt_capping_side[i] != enemy) continue; /* already securely ours */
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
    if (st->pt_capping_side[i] == enemy) sc += 1.5f;
    /* Multi-squad point de-confliction: only count real capping infantry (NEVER let standoff team weapons block caps!) */
    int allies_on = 0;
    for (int k = 0; k < SIM_MAX_SQUADS; ++k) {
      if (self_pl->sq[k].alive && !self_pl->sq[k].retreating && self_pl->sq[k].target_pt == i &&
          !COH2_UNITS[self_pl->faction][self_pl->sq[k].unit_idx].is_team_weapon &&
          sim_dist(self_pl->sq[k].x, self_pl->sq[k].z, sx, sz) > 1.0f) {
        allies_on++;
      }
    }
    sc -= 2.8f * (float)allies_on;
    if (use_threat) {
      /* Authentic Relic threat-map avoidance: back-cap undefended fuel/VP sectors instead of feeding into HMGs! */
      float thr = sim_threat_at(st, side, m->pts[i].x, m->pts[i].z);
      sc -= fminf(5.0f, thr * 0.65f);
    }
    if (mode == ORD_CAP_VP) {
      sc += 6.0f;
    } else if (mode == ORD_CAP_FUEL) {
      /* Supply-Chain Fuel Capping: connect HQ -> corridor Territory -> Fuel so Fuel produces +7/min immediately! */
      bool adj_sup = false;
      for (int e = 0; e < m->n_edges; ++e) {
        int nb = -1;
        if (m->edge_u[e] == i) nb = m->edge_v[e];
        else if (m->edge_v[e] == i) nb = m->edge_u[e];
        if (nb == hqn_f || (nb >= 0 && nb < m->n_pts && st->pt_in_supply[side][nb])) { adj_sup = true; break; }
      }
      bool on_corr = false;
      float d_to_f = 0.0f;
      if (tgt_fuel >= 0) {
        float d_hf = sim_dist(hqx_f, hqz_f, m->pts[tgt_fuel].x, m->pts[tgt_fuel].z);
        float d_hi = sim_dist(hqx_f, hqz_f, m->pts[i].x, m->pts[i].z);
        d_to_f = sim_dist(m->pts[i].x, m->pts[i].z, m->pts[tgt_fuel].x, m->pts[tgt_fuel].z);
        on_corr = (d_hi + d_to_f <= d_hf * 1.42f);
      }
      if (i == tgt_fuel && adj_sup) sc += 10.0f;
      else if (adj_sup && on_corr) sc += 8.4f - 0.008f * d_to_f;
      else if (adj_sup && m->pts[i].kind == PT_TERRITORY) sc += 5.5f;
      else if (m->pts[i].kind == PT_FUEL) sc += 4.2f;
      else sc += (m->pts[i].kind == PT_TERRITORY) ? 2.2f : 0.4f;
    } else if (mode == ORD_CAP_CUTOFF) {
      /* Points adjacent to enemy HQ sector or connecting enemy fuel are top cutoff targets */
      int ehq = m->hq_node[st->p[enemy].hq_side];
      bool adj_ehq = false;
      int deg = 0;
      for (int e = 0; e < m->n_edges; ++e) {
        if (m->edge_u[e] == i || m->edge_v[e] == i) {
          deg++;
          int o = (m->edge_u[e] == i) ? m->edge_v[e] : m->edge_u[e];
          if (o == ehq) adj_ehq = true;
        }
      }
      if (owner == enemy && adj_ehq) sc += 5.5f;
      if (owner == enemy && deg >= 3) sc += 2.5f;
    } else {
      sc += (m->pts[i].kind == PT_MUNITION) ? 2.8f : ((m->pts[i].kind == PT_TERRITORY) ? 2.5f : 1.5f);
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

static bool sim_try_queue_unit(SimState *st, int side, int uidx) {
  SimPlayer *pl = &st->p[side];
  if (uidx < 0 || uidx >= COH2_NUM_UNITS) return false;
  const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][uidx];
  if (!u->is_callin && pl->prod_q_len >= SIM_MAX_QUEUE) return false;
  if (uidx >= 12 && !pl->cmd_available) return false;
  if (!pl->bldg_built[u->req_bldg]) return false;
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
  /* Ostheer requires previous tier; Soviet model follows exact live tech_construction_v4.scar T2->T3->T4 path! */
  if (pl->faction == COH2_FAC_GERMAN) {
    if (tier > 1 && !pl->bldg_built[tier - 1]) return false;
  } else if (pl->ctrl_type == CTRL_LNN_MOE) {
    if (tier == 1) return false; /* live SCAR proposes T2 -> T3 -> T4 directly */
    if (tier == 3 && !pl->bldg_built[2]) return false;
    if (tier == 4 && !pl->bldg_built[3]) return false;
  } else {
    if (tier >= 3 && !(pl->bldg_built[1] || pl->bldg_built[2])) return false;
  }
  const Coh2BldgSpec *b = &COH2_BLDGS[pl->faction][tier];
  float total_mp = b->mp + b->phase_mp;
  float total_fuel = b->fuel + b->phase_fuel;
  if (pl->mp < total_mp || pl->fuel < total_fuel) return false;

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

  pl->mp -= total_mp;
  pl->fuel -= total_fuel;
  pl->bldg_in_progress[tier] = true;
  pl->sq[eng].build_task_tier = tier;
  pl->sq[eng].build_prog = 0.0f;
  pl->sq[eng].garrison_id = -1;
  pl->resource_spend_eff += (total_mp + total_fuel * 3.0f);
  return true;
}

/* ============================================================================
   1. Neural Model Macro + Micro Decision Engine (100% FOW-clean Player View)
   ============================================================================ */
static void sim_model_macro_step(SimState *st, int side, float dt_macro) {
  SimPlayer *pl = &st->p[side];
  SimPlayer *en = &st->p[1 - side];
  const Coh2Map *m = st->map;
  float x[MAC_IN];
  memset(x, 0, sizeof(x));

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

  for (int t = 1; t < COH2_NUM_BLDGS; ++t) x[16 + t] = pl->bldg_built[t] ? 1.0f : (pl->bldg_in_progress[t] ? 0.5f : 0.0f);

  int role_cnt[10] = {0};
  int dmg_sq = 0, missing_models = 0, alive_sq = 0;
  float own_pwr = 0.0f;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    const SimSquad *s = &pl->sq[i];
    if (!s->alive) continue;
    alive_sq++;
    const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];
    role_cnt[u->role]++;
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
    role_cnt[COH2_UNITS[pl->faction][pl->prod_q_unit[q]].role]++;
  }
  for (int r = 0; r < 9; ++r) x[21 + r] = coh2_clampf((float)role_cnt[r] / 4.0f, 0.0f, 2.0f);
  x[30] = (float)dmg_sq / (float)(alive_sq ? alive_sq : 1);
  x[31] = coh2_clampf((float)missing_models / 10.0f, 0.0f, 2.0f);
  x[32] = (float)pl->prod_q_len / (float)SIM_MAX_QUEUE;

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
  float seen_armor = pl->seen_enemy_roles[ROLE_LIGHT_VEH] + pl->seen_enemy_roles[ROLE_MED_TANK] +
                     pl->seen_enemy_roles[ROLE_TD] + pl->seen_enemy_roles[ROLE_HEAVY_TANK];
  x[51] = coh2_clampf(seen_armor / 3.0f, 0.0f, 2.0f);

  float out[MAC_OUT];
  coh2_macro_step(pl->model, &pl->macro, x, dt_macro, out, &pl->moe_usage);
  for (int k = 0; k < MAC_CTX_DIM; ++k) pl->ctx[k] = coh2_fast_tanhf(out[25 + k]);

  /* Execute Macro Decisions (100% real CoH2 legality!) */
  /* 0. Commander Off-Map Ability (Mark Vehicle / Stuka CAS) */
  if (out[22] > 0.20f) {
    sim_try_commander_ability(st, side);
  }

  /* 1. Upgrades (exact real CoH2 RGD costs & order matching live_bridge.py!) */
  if (out[21] > 0.20f) {
    float heal_mp = (pl->faction == COH2_FAC_SOVIET) ? 200.0f : 150.0f;
    float heal_mu = (pl->faction == COH2_FAC_SOVIET) ? 0.0f   : 60.0f;
    float snar_mp = (pl->faction == COH2_FAC_SOVIET) ? 150.0f : 100.0f;
    if (!pl->global_upg_heal && pl->mp >= heal_mp && pl->muni >= heal_mu && st->sim_sec > 90.0f) {
      pl->mp -= heal_mp; pl->muni -= heal_mu; pl->global_upg_heal = true;
    } else if (!pl->global_upg_snare && pl->mp >= snar_mp && pl->fuel >= 15.0f && st->sim_sec > 150.0f) {
      pl->mp -= snar_mp; pl->fuel -= 15.0f; pl->global_upg_snare = true;
    } else if (pl->muni >= 60.0f) {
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
        } else if (role == ROLE_INF && (pl->faction == COH2_FAC_GERMAN || pl->bldg_built[4])) {
          pl->muni -= (pl->faction == COH2_FAC_SOVIET) ? 50.0f : 60.0f;
          s->has_upgrade = true;
          break;
        }
      }
    }
  }

  /* 2. Choose highest-scoring legal tech building OR unit production/Commander call-in FIRST
        so HQ Reinforce cannot starve fuel-ready T4 / T-34/76 / T-34/85 / Panzer IV production!
        out[23] is the learned neural Tech-Up Gate (>0 prioritizes next fuel-ready tech building over T0 spam);
        out[24] is the learned neural Anti-Armor/Tank Shift when enemy armor is detected! */
  float best_sc = -1e9f;
  int best_action = -1; /* 0..3 = build tier 1..4, 10..24 = produce/call-in unit 0..14 */
  bool best_affordable = false;
  bool save_fuel = (out[20] > 0.55f) && (pl->fuel < 150.0f) && (pl->mp < 480.0f);
  float tech_shift = 3.0f * coh2_fast_tanhf(out[23]); /* smooth ES-friendly neural Tech-Up Gate (1:1 with live_bridge.py!) */
  float armor_shift = (seen_armor > 0.1f) ? (2.5f * coh2_fast_tanhf(out[24])) : 0.0f;
  bool has_idle_eng = false;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (pl->sq[i].alive && !pl->sq[i].retreating && pl->sq[i].build_task_tier == 0 &&
        COH2_UNITS[pl->faction][pl->sq[i].unit_idx].role == ROLE_ENG) {
      has_idle_eng = true; break;
    }
  }

  for (int t = 1; t < COH2_NUM_BLDGS; ++t) {
    if (!has_idle_eng) break; /* 1:1 with live_bridge.py `if not engs: continue` — prevents Pop=0 MP=713 deadlock! */
    if (pl->bldg_built[t] || pl->bldg_in_progress[t]) continue;
    if (pl->faction == COH2_FAC_GERMAN && t > 1 && !pl->bldg_built[t - 1]) continue;
    if (pl->faction == COH2_FAC_SOVIET) {
      if (t == 1) continue; /* Exact 1:1 alignment with live tech_construction_v4.scar (T2 -> T3 -> T4)! */
      if (t == 3 && !pl->bldg_built[2]) continue;
      if (t == 4 && !pl->bldg_built[3]) continue;
    }
    const Coh2BldgSpec *b = &COH2_BLDGS[pl->faction][t];
    float need_mp = b->mp + b->phase_mp;
    float need_fuel = b->fuel + b->phase_fuel;
    bool afford = (pl->mp >= need_mp && pl->fuel >= need_fuel);
    bool saveable = (!afford && pl->fuel >= need_fuel * 0.65f && pl->mp < 560.0f && need_mp <= 520.0f);
    if (afford || saveable) {
      float sc = out[t - 1] + 0.4f + tech_shift + ((pl->fuel >= need_fuel * 1.15f) ? 0.8f : 0.0f);
      if (sc > best_sc) { best_sc = sc; best_action = t - 1; best_affordable = afford; }
    }
  }

  for (int uid = 0; uid < COH2_NUM_UNITS; ++uid) {
    const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][uid];
    if (uid >= 12 && !pl->cmd_available) continue;
    if (!u->is_callin && pl->prod_q_len >= SIM_MAX_QUEUE) continue;
    if (!pl->bldg_built[u->req_bldg]) continue;
    if (pl->cp < (float)u->req_cp) continue;
    if (u->is_callin && uid >= 12 && pl->callin_cd[uid - 12] > 0.0f) continue;
    if (pl->faction == COH2_FAC_GERMAN && (uid == 13 || uid == 14)) {
      bool dup = false;
      for (int i = 0; i < SIM_MAX_SQUADS; ++i)
        if (pl->sq[i].alive && pl->sq[i].unit_idx == uid) { dup = true; break; }
      if (dup) continue;
    }
    if (save_fuel && u->fuel > 0.0f && u->req_bldg < 3 && !u->is_callin) continue;
    /* NEVER burn 75 T3 fuel on micro-heavy casemate SU-76 before T4 Tank Depot -> T-34/76 & T-34/85! */
    if (pl->faction == COH2_FAC_SOVIET && uid == 9 && !pl->bldg_built[4]) continue;
    /* Once medium-tank factory is built, build real medium tanks (T-34 / Panzer IV) instead of outdated light vehicles! */
    if (pl->faction == COH2_FAC_SOVIET && uid == 8 && pl->bldg_built[4]) continue;
    if (pl->faction == COH2_FAC_GERMAN && uid == 7 && pl->bldg_built[3]) continue;
    if (u->role == ROLE_ENG && role_cnt[ROLE_ENG] >= 2) continue;
    if (u->role == ROLE_INF && role_cnt[ROLE_INF] >= 5) continue;
    if (u->role == ROLE_HMG && role_cnt[ROLE_HMG] >= 2) continue;
    if (u->role == ROLE_MORTAR && role_cnt[ROLE_MORTAR] >= 2) continue;
    if (u->role == ROLE_AT_GUN && role_cnt[ROLE_AT_GUN] >= 2) continue;
    if (u->role == ROLE_LIGHT_VEH && role_cnt[ROLE_LIGHT_VEH] >= 2) continue;
    if (u->role == ROLE_HEAVY_TANK && role_cnt[ROLE_HEAVY_TANK] >= 2) continue;
    if (pl->pop_used + u->pop > sim_player_pop_cap(pl)) continue;
    bool afford = (pl->mp >= u->mp && pl->fuel >= u->fuel && pl->muni >= u->muni);
    bool saveable = (!afford && pl->fuel >= u->fuel && pl->muni >= u->muni && pl->mp < 660.0f && u->mp <= 650.0f);
    if (afford || saveable) {
      float sc = out[4 + uid];
      if (u->role == ROLE_AT_GUN || u->role == ROLE_TD || u->role == ROLE_MED_TANK || u->role == ROLE_HEAVY_TANK) {
        if (!(pl->faction == COH2_FAC_SOVIET && uid == 9)) sc += armor_shift;
      }
      /* 1:1 with live_bridge.py: favor versatile turreted medium/heavy tanks over micro-heavy casemate SU-76! */
      if (pl->faction == COH2_FAC_SOVIET) {
        if (uid == 9) sc -= 2.0f;       /* SU-76: fragile 5-deg fixed casemate */
        else if (uid == 10) sc += 1.2f; /* T-34/76: versatile T4 medium tank */
        else if (uid == 14) sc += 1.5f; /* T-34/85: elite Guards Motor medium tank */
      } else {
        if (uid == 9) sc += 0.9f;       /* Panzer IV: versatile T3 medium tank */
        else if (uid == 11) sc += 1.1f; /* Panther: T4 heavy-medium tank */
        else if (uid == 13) sc += 1.0f; /* Command Panzer IV */
        else if (uid == 14) sc += 1.2f; /* Tiger I */
      }
      if (sc > best_sc) { best_sc = sc; best_action = 10 + uid; best_affordable = afford; }
    }
  }

  if (best_affordable) {
    if (best_action >= 0 && best_action < 4) {
      sim_try_start_building(st, side, best_action + 1);
    } else if (best_action >= 10) {
      sim_try_queue_unit(st, side, best_action - 10);
    }
  }

  /* Smart MP reservation for fuel-ready Tech T2-T4 or Tanks (fuel >= 70):
     still reinforce critically depleted squads (<50% models) so ZERO deadlock,
     while skipping top-off reinforces so MP hits 280/380 for T4 & T-34/Panzer IV! */
  bool saving_big = (!best_affordable && best_action >= 0 &&
                     (best_action < 4 || COH2_UNITS[pl->faction][best_action - 10].fuel >= 70.0f));
  pl->saving_big_mp = saving_big;

  /* 3. Reinforce squads near HQ AFTER affordable primary build/produce (1:1 with live_bridge.py!) */
  float reinf_pref = out[19];
  if (reinf_pref > -0.25f) {
    for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
      SimSquad *s = &pl->sq[i];
      if (!s->alive || s->reinf_timer > 0.0f) continue;
      const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];
      if (u->is_vehicle || s->n_models >= u->n_models) continue;
      if (saving_big && (float)s->n_models >= (float)u->n_models * 0.50f) continue;
      if (sim_dist(s->x, s->z, hqx, hqz) < 42.0f && pl->mp >= u->reinf_mp) {
        pl->mp -= u->reinf_mp;
        s->reinf_timer = u->reinf_sec;
        pl->reinforces_done++;
        pl->resource_spend_eff += u->reinf_mp;
      }
    }
  }
}

static void sim_model_micro_step(SimState *st, int side, float dt_micro) {
  SimPlayer *pl = &st->p[side];
  SimPlayer *en = &st->p[1 - side];
  const Coh2Map *m = st->map;
  float hqx = m->hq_x[pl->hq_side], hqz = m->hq_z[pl->hq_side];
  float ehqx = m->hq_x[en->hq_side], ehqz = m->hq_z[en->hq_side];
  float axis_dx = ehqx - hqx, axis_dz = ehqz - hqz;
  float axis_len = sqrtf(axis_dx * axis_dx + axis_dz * axis_dz) + 1e-4f;
  float ax_ux = axis_dx / axis_len, ax_uz = axis_dz / axis_len;
  int vp_own_m = 0, vp_en_m = 0, vp_unowned_m = 0, non_vp_unowned_m = 0;
  for (int p = 0; p < m->n_pts; ++p) {
    if (m->pts[p].kind == PT_VICTORY) {
      if (st->pt_owner[p] == side) vp_own_m++;
      else if (st->pt_owner[p] == 1 - side) vp_en_m++;
      if (st->pt_owner[p] != side || st->pt_capping_side[p] == 1 - side) vp_unowned_m++;
    } else {
      if (st->pt_owner[p] != side || st->pt_capping_side[p] == 1 - side) non_vp_unowned_m++;
    }
  }
  float vp_bal_m = (float)(vp_own_m - vp_en_m) / 3.0f;

  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    SimSquad *s = &pl->sq[i];
    if (!s->alive || s->retreating || s->build_task_tier > 0) continue;
    const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];

    float sq_hp_frac = u->is_vehicle
                       ? (s->cur_model_hp / u->hp_model)
                       : (((float)(s->n_models - 1) * u->hp_model + s->cur_model_hp) / ((float)u->n_models * u->hp_model));

    /* Match live_bridge.py HQ reinforce/heal hold: let depleted/healing infantry finish recovering at HQ!
       When saving_big_mp is active for fuel-ready T2-T4/Tanks, only hold critically depleted squads (<50%)! */
    if (!u->is_vehicle && sim_dist(s->x, s->z, hqx, hqz) < 48.0f) {
      float hold_frac = pl->saving_big_mp ? 0.50f : 0.75f;
      if ((pl->mp >= 45.0f && (float)s->n_models < (float)u->n_models * hold_frac) ||
          (pl->global_upg_heal && sq_hp_frac < 0.65f)) {
        s->dest_x = hqx; s->dest_z = hqz; s->target_pt = -1;
        continue;
      }
    }

    /* Perceive nearest visible enemy & local force ratio */
    int near_e = -1;
    float near_ed = 1e9f;
    float local_ally = sim_squad_combat_power(pl->faction, s);
    float local_enemy = 0.0f;
    float near_supp_d = 120.0f;
    float near_dmg_veh_d = 150.0f;
    int near_dmg_veh = -1;

    for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
      if (j == i || !pl->sq[j].alive) continue;
      float d = sim_dist(s->x, s->z, pl->sq[j].x, pl->sq[j].z);
      if (d < 45.0f) local_ally += sim_squad_combat_power(pl->faction, &pl->sq[j]);
      if (d < near_supp_d) near_supp_d = d;
      const Coh2UnitSpec *au = &COH2_UNITS[pl->faction][pl->sq[j].unit_idx];
      if (au->is_vehicle && pl->sq[j].cur_model_hp < au->hp_model * 0.90f && d < near_dmg_veh_d) {
        near_dmg_veh_d = d; near_dmg_veh = j;
      }
    }
    for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
      const SimSquad *es = &en->sq[j];
      if (!sim_is_enemy_visible(st, side, j)) continue;
      float d = sim_dist(s->x, s->z, es->x, es->z);
      if (d < 50.0f) local_enemy += sim_squad_combat_power(en->faction, es);
      if (d < near_ed) { near_ed = d; near_e = j; }
    }

    int gx = map_gx(m, s->x), gz = map_gz(m, s->z);
    char cell = st->dyn_grid[gz][gx];
    float cover_val = (s->garrison_id >= 0 || cell == 'H' || cell == 'G') ? 1.0f : ((cell == 'L' || cell == 'C') ? 0.5f : 0.0f);

    int vp_pt = sim_find_best_point(st, side, s->x, s->z, ORD_CAP_VP);
    int fuel_pt = sim_find_best_point(st, side, s->x, s->z, ORD_CAP_FUEL);
    int ter_pt = sim_find_best_point(st, side, s->x, s->z, ORD_CAP_TERRITORY);

    float x[MIC_IN];
    memset(x, 0, sizeof(x));
    x[0] = (float)u->role / 8.0f;
    x[1] = u->is_vehicle ? (s->cur_model_hp / u->hp_model) : ((float)s->n_models / (float)u->n_models);
    x[2] = sq_hp_frac; /* 1:1 with live RelicCoH2 ui_health_fraction (total squad HP fraction!) */
    x[3] = s->suppression;
    x[4] = cover_val;
    x[5] = (float)s->vet / 3.0f;
    x[6] = (u->abil != ABIL_NONE && s->ability_cd <= 0.0f && pl->muni >= 25.0f) ? 1.0f : 0.0f;
    x[7] = u->is_vehicle ? 1.0f : 0.0f;
    x[8] = u->is_team_weapon ? 1.0f : 0.0f;

    float rx = s->x - hqx, rz = s->z - hqz;
    x[9]  = coh2_clampf((rx * ax_ux + rz * ax_uz) / axis_len * 2.0f - 1.0f, -1.0f, 1.0f);
    x[10] = coh2_clampf((-rx * ax_uz + rz * ax_ux) / (axis_len * 0.5f), -1.0f, 1.0f);
    x[11] = coh2_clampf(sim_dist(s->x, s->z, hqx, hqz) / 250.0f, 0.0f, 2.0f);
    x[12] = sim_dist(s->x, s->z, ehqx, ehqz) < 75.0f ? 1.0f : 0.0f;
    x[13] = vp_bal_m; /* direct VP-balance sensor (-1..+1): <0 losing VPs -> cap VP, >0 holding VPs -> cap Fuel! */

    if (near_e >= 0) {
      const SimSquad *es = &en->sq[near_e];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      float ang = atan2f(es->z - s->z, es->x - s->x);
      x[14] = 1.0f;
      x[15] = coh2_clampf(near_ed / 80.0f, 0.0f, 2.0f);
      x[16] = cosf(ang);
      x[17] = sinf(ang);
      x[18] = (!eu->is_vehicle && !eu->is_team_weapon) ? 1.0f : 0.0f;
      x[19] = (eu->role == ROLE_HMG) ? 1.0f : 0.0f;
      x[20] = (eu->role == ROLE_AT_GUN) ? 1.0f : 0.0f;
      x[21] = eu->is_vehicle ? 1.0f : 0.0f;
    }
    x[22] = coh2_clampf(local_ally / 10.0f, 0.0f, 2.0f);
    x[23] = coh2_clampf(local_enemy / 10.0f, 0.0f, 2.0f);
    x[24] = (local_ally - local_enemy) / (local_ally + local_enemy + 1.0f);
    x[25] = coh2_clampf(near_supp_d / 80.0f, 0.0f, 2.0f);
    x[26] = (vp_pt >= 0) ? coh2_clampf(sim_dist(s->x, s->z, m->pts[vp_pt].x, m->pts[vp_pt].z) / 250.0f, 0.0f, 2.0f) : 1.0f;
    x[27] = (fuel_pt >= 0) ? coh2_clampf(sim_dist(s->x, s->z, m->pts[fuel_pt].x, m->pts[fuel_pt].z) / 250.0f, 0.0f, 2.0f) : 1.0f;
    x[28] = (ter_pt >= 0) ? coh2_clampf(sim_dist(s->x, s->z, m->pts[ter_pt].x, m->pts[ter_pt].z) / 250.0f, 0.0f, 2.0f) : 1.0f;
    /* v5.2 Multi-Agent Coordination Sensor: live VP-vs-Fuel squad split (real capping infantry only — 1:1 with live_bridge.py!) */
    int allies_vp = 0, allies_fuel = 0;
    for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
      if (j == i || !pl->sq[j].alive || pl->sq[j].retreating || pl->sq[j].build_task_tier > 0) continue;
      const Coh2UnitSpec *ju = &COH2_UNITS[pl->faction][pl->sq[j].unit_idx];
      if (ju->cap_rate <= 0.01f || ju->is_team_weapon) continue;
      int om = pl->sq[j].order_mode;
      if (om == ORD_CAP_VP) allies_vp++;
      else if (om == ORD_CAP_FUEL || om == ORD_CAP_TERRITORY || om == ORD_CAP_CUTOFF) allies_fuel++;
    }
    x[29] = coh2_clampf((float)(allies_vp - allies_fuel) / 3.0f, -1.0f, 1.0f);
    x[30] = (near_dmg_veh >= 0) ? coh2_clampf(near_dmg_veh_d / 100.0f, 0.0f, 1.5f) : 1.5f;
    for (int k = 0; k < MAC_CTX_DIM; ++k) x[31 + k] = pl->ctx[k];

    float out[MIC_OUT];
    coh2_micro_step(pl->model, &s->brain, x, dt_micro, out, &pl->moe_usage);

    /* Check nearby dropped team weapon BEFORE action masking so ORD_SUPPORT_REP is strictly legal (1:1 live parity!) */
    int near_drop = -1;
    if (!u->is_vehicle && !u->is_team_weapon) {
      float nd = 42.0f;
      for (int d = 0; d < SIM_MAX_DROPS; ++d) {
        if (!st->drops[d].active) continue;
        float dd = sim_dist(s->x, s->z, st->drops[d].x, st->drops[d].z);
        if (dd < nd) { nd = dd; near_drop = d; }
      }
    }

    /* Mask illegal/saturated order modes (100% 1:1 parity with live_bridge.py — zero phantom fallbacks!) */
    float logits[12];
    for (int k = 0; k < 12; ++k) logits[k] = out[k];
    if (u->cap_rate <= 0.01f) {
      logits[ORD_CAP_VP] -= 1.5f; /* vehicles can escort/contest VPs, not solo-cap */
      logits[ORD_CAP_FUEL] -= 1.5f;
      logits[ORD_CAP_TERRITORY] -= 2.0f;
      logits[ORD_CAP_CUTOFF] -= 2.0f;
    }
    if (vp_unowned_m == 0) {
      logits[ORD_CAP_VP] -= 3.5f; /* All VPs already ours -> spill excess squads onto Fuel/Territory! */
    }
    /* 1:1 with live_bridge.py: prevent 6-squad 0-Fuel VP blobs so at least 1-2 squads secure the Fuel supply chain! */
    if (!u->is_team_weapon && u->cap_rate > 0.01f && non_vp_unowned_m > 0) {
      if (allies_vp >= 2 && allies_fuel == 0) {
        logits[ORD_CAP_VP] -= 2.5f;
        logits[ORD_CAP_FUEL] += 1.8f;
      } else if (allies_vp >= 3) {
        logits[ORD_CAP_VP] -= 1.2f * (float)(allies_vp - 2);
      }
    }
    if (non_vp_unowned_m == 0) {
      logits[ORD_CAP_FUEL] -= 2.0f;
      logits[ORD_CAP_TERRITORY] -= 2.0f;
    }
    if (u->is_vehicle) {
      logits[ORD_GARRISON_SET] = -1e4f;
    }
    if (near_e < 0) {
      logits[ORD_ATTACK_NEAR] = -1e4f;
      logits[ORD_FLANK_LEFT] = -1e4f;
      logits[ORD_FLANK_RIGHT] = -1e4f;
      logits[ORD_KITE_REVERSE] = -1e4f;
      logits[ORD_HOLD_COVER] -= 3.0f;
      logits[ORD_GARRISON_SET] -= 3.0f;
    }
    bool can_support = (u->role == ROLE_ENG && near_dmg_veh >= 0) || (near_drop >= 0);
    if (!can_support) {
      logits[ORD_SUPPORT_REP] = -1e4f;
    }
    /* Prevent phantom retreats when squad is healthy & not outnumbered; preserve veteran squads near wipe! */
    float m_frac_r = u->is_vehicle ? sq_hp_frac : ((float)s->n_models / (float)u->n_models);
    bool healthy_safe = (!u->is_vehicle && m_frac_r >= 0.67f && sq_hp_frac >= 0.62f && s->suppression < 0.25f &&
                         (near_e < 0 || local_enemy <= local_ally * 1.15f));
    if (healthy_safe) {
      logits[ORD_RETREAT_HQ] = -1e4f;
    } else if (!u->is_vehicle && sim_dist(s->x, s->z, hqx, hqz) > 35.0f && near_e >= 0) {
      bool near_wipe = (s->n_models <= 1) || (u->n_models >= 5 && s->n_models <= 2 && sq_hp_frac < 0.36f) ||
                       (s->suppression >= 0.70f && s->n_models <= 2);
      if (near_wipe) logits[ORD_RETREAT_HQ] += 4.5f;
    }
    /* Infantry kite_rev just walks backward without firing -> reserve kite_rev for vehicles! */
    if (!u->is_vehicle) logits[ORD_KITE_REVERSE] -= 2.5f;

    int best_ord = 0;
    for (int k = 1; k < 12; ++k) if (logits[k] > logits[best_ord]) best_ord = k;
    s->order_mode = best_ord;
    if (!u->is_team_weapon) {
      if (best_ord == ORD_CAP_VP) pl->ord_cap_vp++;
      else if (best_ord == ORD_CAP_FUEL) pl->ord_cap_fuel++;
      else if (best_ord == ORD_CAP_TERRITORY || best_ord == ORD_CAP_CUTOFF) pl->ord_cap_terr++;
      else if (best_ord == ORD_HOLD_COVER) pl->ord_hold_cover++;
    }
    s->reverse_move = false;
    s->target_enemy = near_e;
    s->target_bias = coh2_fast_tanhf(out[13]);

    /* Leave garrison if moving out */
    if (s->garrison_id >= 0 && best_ord != ORD_GARRISON_SET && best_ord != ORD_HOLD_COVER) {
      st->gar_owner[s->garrison_id] = -1;
      st->gar_squad[s->garrison_id] = -1;
      s->garrison_id = -1;
    }

    /* Decode chosen order into concrete target/destination (1:1 parity with live_bridge.py!) */
    if (best_ord == ORD_RETREAT_HQ) {
      if (!u->is_vehicle) {
        if (sim_dist(s->x, s->z, hqx, hqz) > 30.0f) {
          s->retreating = true;
          s->garrison_id = -1;
          pl->retreats_done++;
        }
      } else {
        /* Vehicles reverse-withdraw to base for repair */
        s->dest_x = hqx; s->dest_z = hqz;
        s->target_pt = m->hq_node[pl->hq_side];
        s->reverse_move = true;
      }
    } else if (u->is_team_weapon && best_ord != ORD_KITE_REVERSE) {
      /* 1:1 live_bridge.py Team-Weapon Standoff: Maxim/MG42/Mortar/ZiS-3/PaK40 never suicide-cap front flags! */
      float ideal_r = (u->role == ROLE_MORTAR) ? 55.0f : ((u->role == ROLE_AT_GUN) ? 42.0f : 34.0f);
      int tgt_e = near_e;
      float tgt_d = near_ed;
      if (u->role == ROLE_AT_GUN) {
        float best_vd = 65.0f;
        for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
          if (!sim_is_enemy_visible(st, side, j)) continue;
          if (!COH2_UNITS[en->faction][en->sq[j].unit_idx].is_vehicle) continue;
          float vd = sim_dist(s->x, s->z, en->sq[j].x, en->sq[j].z);
          if (vd < best_vd) { best_vd = vd; tgt_e = j; tgt_d = vd; }
        }
      }
      s->target_enemy = tgt_e;
      if (tgt_e >= 0) {
        const SimSquad *es = &en->sq[tgt_e];
        /* NEVER pack up & walk backwards when enemy enters close range — stay deployed and fire/suppress! */
        if (tgt_d <= u->range_max * 0.96f) {
          s->dest_x = s->x; s->dest_z = s->z;
          float want_ang = atan2f(es->z - s->z, es->x - s->x);
          if (fabsf(sim_wrap_angle(want_ang - s->facing)) * (180.0f / SIM_PI) > u->arc_deg * 0.85f) {
            s->facing = want_ang;
            s->setup_prog = 0.0f;
          }
        } else {
          float dx = s->x - es->x, dz = s->z - es->z;
          float de = sqrtf(dx * dx + dz * dz) + 1e-4f;
          s->dest_x = coh2_clampf(es->x + (dx / de) * ideal_r, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
          s->dest_z = coh2_clampf(es->z + (dz / de) * ideal_r, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        }
        s->target_pt = -1;
      } else if (best_ord == ORD_CAP_VP || best_ord == ORD_CAP_FUEL ||
                 best_ord == ORD_CAP_TERRITORY || best_ord == ORD_CAP_CUTOFF) {
        int pt = sim_find_best_point(st, side, s->x, s->z, best_ord);
        s->target_pt = pt;
        if (pt >= 0) {
          s->dest_x = coh2_clampf(m->pts[pt].x - ax_ux * (ideal_r * 0.55f), m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
          s->dest_z = coh2_clampf(m->pts[pt].z - ax_uz * (ideal_r * 0.55f), m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        }
      } else {
        s->dest_x = s->x; s->dest_z = s->z;
        s->target_pt = -1;
      }
    } else if (best_ord == ORD_CAP_VP || best_ord == ORD_CAP_FUEL ||
               best_ord == ORD_CAP_TERRITORY || best_ord == ORD_CAP_CUTOFF) {
      int pt = sim_find_best_point(st, side, s->x, s->z, best_ord);
      s->target_pt = pt;
      if (pt >= 0) { s->dest_x = m->pts[pt].x; s->dest_z = m->pts[pt].z; }
    } else if ((best_ord == ORD_ATTACK_NEAR || best_ord == ORD_FLANK_LEFT || best_ord == ORD_FLANK_RIGHT) && near_e >= 0) {
      const SimSquad *es = &en->sq[near_e];
      float want_rng = u->range_max * (0.45f + 0.40f * coh2_sigmoidf(out[14]));
      if (u->role == ROLE_MORTAR) want_rng = u->range_max * 0.80f;
      if (u->role == ROLE_AT_GUN || u->role == ROLE_TD) want_rng = u->range_max * 0.85f;
      float dx = s->x - es->x, dz = s->z - es->z;
      float ang = atan2f(dz, dx);
      if (best_ord == ORD_FLANK_LEFT) ang += 0.85f;
      else if (best_ord == ORD_FLANK_RIGHT) ang -= 0.85f;
      s->dest_x = coh2_clampf(es->x + cosf(ang) * want_rng, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
      s->dest_z = coh2_clampf(es->z + sinf(ang) * want_rng, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
      s->target_pt = -1;
    } else if (best_ord == ORD_HOLD_COVER) {
      int cdx = m->cover_dx[gz][gx], cdz = m->cover_dz[gz][gx];
      s->dest_x = map_cx(m, gx + cdx);
      s->dest_z = map_cz(m, gz + cdz);
      s->target_pt = -1;
    } else if (best_ord == ORD_GARRISON_SET) {
      if (!u->is_team_weapon && !u->is_vehicle) {
        int bg = -1; float bd = 28.0f;
        for (int g = 0; g < m->n_gars; ++g) {
          if (!st->gar_destroyed[g] && st->gar_owner[g] == -1) {
            float d = sim_dist(s->x, s->z, m->gar_x[g], m->gar_z[g]);
            if (d < bd) { bd = d; bg = g; }
          }
        }
        if (bg >= 0) {
          s->dest_x = m->gar_x[bg]; s->dest_z = m->gar_z[bg];
          if (bd < 7.0f) { s->garrison_id = bg; st->gar_owner[bg] = side; st->gar_squad[bg] = i; }
        }
      } else {
        /* Team weapon: hold position and orient toward nearest threat or enemy HQ */
        s->dest_x = s->x; s->dest_z = s->z;
        float tx = (near_e >= 0) ? en->sq[near_e].x : ehqx;
        float tz = (near_e >= 0) ? en->sq[near_e].z : ehqz;
        s->facing = atan2f(tz - s->z, tx - s->x);
      }
      s->target_pt = -1;
    } else if (best_ord == ORD_KITE_REVERSE) {
      float tx = (near_e >= 0) ? en->sq[near_e].x : ehqx;
      float tz = (near_e >= 0) ? en->sq[near_e].z : ehqz;
      float dx = s->x - tx, dz = s->z - tz;
      float d = sqrtf(dx * dx + dz * dz) + 1e-4f;
      s->dest_x = coh2_clampf(s->x + (dx / d) * 18.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
      s->dest_z = coh2_clampf(s->z + (dz / d) * 18.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
      s->reverse_move = u->is_vehicle ? true : false;
      s->target_pt = -1;
    } else if (best_ord == ORD_SUPPORT_REP) {
      if (u->role == ROLE_ENG && near_dmg_veh >= 0) {
        s->dest_x = pl->sq[near_dmg_veh].x;
        s->dest_z = pl->sq[near_dmg_veh].z;
        s->target_pt = -1;
      } else if (near_drop >= 0) {
        s->dest_x = st->drops[near_drop].x; s->dest_z = st->drops[near_drop].z; s->target_pt = -1;
      }
    }

    /* Ability trigger when legal & target in range (respects Relic AI grenade/barrage dodge_chance!) */
    if (out[12] > 0.35f && u->abil != ABIL_NONE && s->ability_cd <= 0.0f && near_e >= 0) {
      SimSquad *es = &en->sq[near_e];
      const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
      float eff_dodge = COH2_AI_DIFFS[en->ai_diff].dodge_chance;
      if (en->ai_diff == AI_DIFF_EXPERT && st->expert_ramp > 0.0f && st->expert_ramp < 0.999f) {
        float hd = COH2_AI_DIFFS[AI_DIFF_HARD].dodge_chance;
        eff_dodge = hd + st->expert_ramp * (eff_dodge - hd);
      }
      bool ai_dodges = (en->ctrl_type == CTRL_BUILTIN_AI && !eu->is_vehicle && !es->retreating &&
                        es->suppression < 0.70f && srng_f01(&st->rng) < eff_dodge);
      if (u->abil == ABIL_AT_SNARE && eu->is_vehicle && near_ed <= 22.0f && pl->muni >= 25.0f &&
          (pl->faction == COH2_FAC_GERMAN || pl->global_upg_snare)) {
        pl->muni -= 25.0f; s->ability_cd = 25.0f;
        es->engine_crit_t = 18.0f;
        sim_apply_damage(st, side, s, 1 - side, es, 100.0f, 0.0f, 0.0f);
        pl->abilities_used++;
      } else if (u->abil == ABIL_MOLOTOV && !eu->is_vehicle && near_ed <= 24.0f && pl->muni >= 15.0f) {
        pl->muni -= 15.0f; s->ability_cd = 25.0f;
        if (es->garrison_id >= 0) { /* Flush garrison! */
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
      } else if (u->abil == ABIL_GRENADE && !eu->is_vehicle && near_ed <= 26.0f && pl->muni >= 30.0f) {
        pl->muni -= 30.0f; s->ability_cd = 30.0f;
        if (ai_dodges) {
          float ang = atan2f(es->z - s->z, es->x - s->x) + ((near_e & 1) ? 1.57f : -1.57f);
          es->dest_x = coh2_clampf(es->x + cosf(ang) * 13.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
          es->dest_z = coh2_clampf(es->z + sinf(ang) * 13.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
          sim_apply_damage(st, side, s, 1 - side, es, 20.0f, 0.0f, 0.0f); /* dodged! */
        } else {
          sim_apply_damage(st, side, s, 1 - side, es, 90.0f, 2.5f, 0.0f);
        }
        sim_deform_terrain(st, es->x, es->z, 65.0f);
        pl->abilities_used++;
      } else if (u->abil == ABIL_BARRAGE && near_ed <= u->range_max && near_ed >= 20.0f) {
        s->ability_cd = 38.0f;
        /* Authentic CoH2 indirect mortar barrage: effective vs stationary HMGs/garrisons, minimal vs tanks/dodging troops! */
        float b_dmg = eu->is_vehicle ? (eu->armor_front >= 30.0f ? 15.0f : 35.0f)
                                     : (es->is_moving || ai_dodges ? 16.0f : (s->unit_idx == 13 ? 78.0f : 55.0f));
        if (ai_dodges && !eu->is_team_weapon) {
          float ang = atan2f(es->z - s->z, es->x - s->x) + 1.2f;
          es->dest_x = coh2_clampf(es->x + cosf(ang) * 14.0f, m->min_x + 8.0f, m->min_x + m->map_w - 8.0f);
          es->dest_z = coh2_clampf(es->z + sinf(ang) * 14.0f, m->min_z + 8.0f, m->min_z + m->map_h - 8.0f);
        }
        sim_apply_damage(st, side, s, 1 - side, es, b_dmg, u->aoe_rad >= 4.0f ? 2.5f : 1.5f, 0.14f);
        sim_deform_terrain(st, es->x, es->z, u->aoe_rad >= 4.0f ? 95.0f : 75.0f);
        pl->abilities_used++;
      } else if (u->abil == ABIL_RAM && eu->is_vehicle && near_ed <= 22.0f) {
        s->ability_cd = 45.0f;
        es->engine_crit_t = 15.0f;
        es->stun_t = 5.0f;
        s->stun_t = 3.0f;
        sim_apply_damage(st, side, s, 1 - side, es, 160.0f, 0.0f, 0.0f);
        pl->abilities_used++;
      }
    }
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
      if (pl->bldg_built[2] && !pl->bldg_built[3] && !pl->bldg_in_progress[3] &&
          (own_armor >= 1 || pl->fuel >= 115.0f) && st->sim_sec > 240.0f * t_mul)
        sim_try_start_building(st, side, 3);
      /* Ostheer fields at least 1-2 T3 tanks (Ostwind/P4/StuG) before building Heavy Panzer Korps T4! */
      if (pl->bldg_built[3] && !pl->bldg_built[4] && !pl->bldg_in_progress[4] &&
          (own_tanks >= 1 || own_armor >= 2 || pl->fuel >= 230.0f) && st->sim_sec > 420.0f * t_mul)
        sim_try_start_building(st, side, 4);
    } else {
      if (pl->bldg_built[1] && !pl->bldg_built[2] && !pl->bldg_in_progress[2] && st->sim_sec > 75.0f * t_mul)
        sim_try_start_building(st, side, 2);
      if ((pl->bldg_built[1] || pl->bldg_built[2]) && !pl->bldg_built[3] && !pl->bldg_in_progress[3] &&
          (own_role[ROLE_INF] + own_role[ROLE_HMG] >= 3) && st->sim_sec > 210.0f * t_mul)
        sim_try_start_building(st, side, 3);
      if ((pl->bldg_built[1] || pl->bldg_built[2]) && !pl->bldg_built[4] && !pl->bldg_in_progress[4] &&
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
            else if (t == 3) eligible = pl->bldg_built[2] && (own_armor >= 1 || pl->fuel >= 115.0f) && st->sim_sec > 240.0f * t_mul;
            else if (t == 4) eligible = pl->bldg_built[3] && (own_tanks >= 1 || own_armor >= 2 || pl->fuel >= 230.0f) && st->sim_sec > 420.0f * t_mul;
          } else {
            if (t == 2) eligible = pl->bldg_built[1] && st->sim_sec > 75.0f * t_mul;
            else if (t == 3) eligible = (pl->bldg_built[1] || pl->bldg_built[2]) && (own_role[ROLE_INF] + own_role[ROLE_HMG] >= 3) && st->sim_sec > 210.0f * t_mul;
            else if (t == 4) eligible = (pl->bldg_built[1] || pl->bldg_built[2]) && (own_armor >= 1 || pl->fuel >= 150.0f) && st->sim_sec > 360.0f * t_mul;
          }
          const Coh2BldgSpec *b = &COH2_BLDGS[pl->faction][t];
          if (eligible && pl->fuel >= (b->fuel + b->phase_fuel) * 0.85f) {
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
          } else if (pl->bldg_built[1] && own_role[ROLE_HMG] < 1) {
            chosen_uid = 2; /* Early MG42 (pins Conscript blobs!) */
          } else if (pl->bldg_built[1] && own_role[ROLE_INF] < 2) {
            chosen_uid = pl->bldg_built[2] ? 5 : 1; /* 2nd Gren / Pgren */
          } else if (pl->bldg_built[1] && own_role[ROLE_MORTAR] < 1 && (en_role[ROLE_HMG] > 0 || pl->ai_diff >= AI_DIFF_HARD)) {
            chosen_uid = 3; /* GrW 34 Mortar */
          } else if (pl->bldg_built[1] && own_role[ROLE_HMG] < max_hmg) {
            chosen_uid = 2; /* 2nd MG42 */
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
        /* Authentic Ostheer Grenadier Kar98k Rifle Grenade (25 Muni, 80 dmg, 2.5m AoE — punishes static blobs!) */
        pl->muni -= 25.0f; s->ability_cd = 28.0f;
        float rg_dmg = es->is_moving ? 25.0f : 80.0f;
        sim_apply_damage(st, side, s, 1 - side, es, rg_dmg, 2.5f, 0.0f);
        sim_deform_terrain(st, es->x, es->z, 60.0f);
        pl->abilities_used++;
      } else if (u->abil == ABIL_GRENADE && pl->ai_diff >= AI_DIFF_HARD && !eu->is_vehicle && near_d <= 25.0f && pl->muni >= 30.0f) {
        pl->muni -= 30.0f; s->ability_cd = 30.0f;
        sim_apply_damage(st, side, s, 1 - side, es, 85.0f, 2.5f, 0.0f);
        sim_deform_terrain(st, es->x, es->z, 65.0f);
        pl->abilities_used++;
      } else if (u->abil == ABIL_MOLOTOV && pl->ai_diff >= AI_DIFF_HARD && !eu->is_vehicle && es->garrison_id >= 0 && near_d <= 24.0f && pl->muni >= 15.0f) {
        pl->muni -= 15.0f; s->ability_cd = 25.0f; es->burn_t = 6.0f;
        st->gar_owner[es->garrison_id] = -1; st->gar_squad[es->garrison_id] = -1; es->garrison_id = -1;
        pl->abilities_used++;
      } else if (u->abil == ABIL_BARRAGE && pl->ai_diff >= AI_DIFF_HARD && !eu->is_vehicle && near_d <= u->range_max && near_d >= 22.0f) {
        s->ability_cd = 38.0f;
        float bd = es->is_moving ? 18.0f : (s->unit_idx == 13 ? 75.0f : 55.0f);
        sim_apply_damage(st, side, s, 1 - side, es, bd, u->aoe_rad >= 4.0f ? 2.5f : 1.5f, 0.14f);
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

    if (u->cap_rate > 0.01f && !u->is_team_weapon && (cap_assigned < max_cap || near_d > 55.0f)) {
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

      /* Standard/Hard/Expert/ULTRA infantry garrison intact nearby building if enemy infantry is approaching! */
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

  if (credit_stats) ap->dmg_dealt += dmg;
  dp->dmg_taken += dmg;
  def->out_of_combat_t = 0.0f;
  /* Authentic CoH2 Command Point gain (2CP ~3.5-4.5m, 6CP ~10-12m, 8CP ~14-16m, 11CP Tiger ~18-21m!) */
  if (credit_stats) ap->cp = fminf(16.0f, ap->cp + dmg / 2600.0f);
  dp->cp = fminf(16.0f, dp->cp + dmg / 3400.0f);
  if (atk) {
    atk->xp += dmg * 0.4f;
    if (atk->vet < 3 && atk->xp >= (float)(atk->vet + 1) * 450.0f) atk->vet++;
  }

  if (du->is_vehicle) {
    def->cur_model_hp -= dmg;
    if (def->cur_model_hp <= 0.0f) {
      def->alive = false;
      if (credit_stats) { ap->squads_killed++; ap->vehicles_killed++; }
      dp->squads_lost++; dp->vehicles_lost++;
    }
  } else {
    /* Splash AoE hits multiple models in infantry squad simultaneously (authentic CoH2 HE lethality!) */
    float rem = dmg * (aoe_rad >= 1.5f ? (1.0f + 0.35f * fminf(3.0f, (float)(def->n_models - 1))) : 1.0f);
    while (rem > 0.0f && def->n_models > 0) {
      if (rem >= def->cur_model_hp) {
        rem -= def->cur_model_hp;
        def->n_models--;
        def->cur_model_hp = du->hp_model;
      } else {
        def->cur_model_hp -= rem;
        rem = 0.0f;
      }
    }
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
      if (du->is_team_weapon && rem < 110.0f) {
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

  for (int side = 0; side < 2; ++side) {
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

    /* Advance production queue (authentic CoH2 build times for all tiers!) */
    if (pl->prod_q_len > 0) {
      pl->prod_q_rem[0] -= dt;
      if (pl->prod_q_rem[0] <= 0.0f) {
        sim_spawn_squad(st, side, pl->prod_q_unit[0]);
        for (int k = 1; k < pl->prod_q_len; ++k) {
          pl->prod_q_unit[k - 1] = pl->prod_q_unit[k];
          pl->prod_q_rem[k - 1] = pl->prod_q_rem[k];
        }
        pl->prod_q_len--;
      }
    }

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
      s->out_of_combat_t += dt;
      if (s->suppression > 0.0f) s->suppression = fmaxf(0.0f, s->suppression - 0.055f * dt);

      /* Track Relic AI hurt delay timer for retreat_delay_time_max */
      if (!u->is_vehicle) {
        float h_frac = (float)s->n_models / (float)u->n_models;
        if (h_frac <= 0.45f || (s->suppression >= 0.72f && s->n_models <= 2)) s->hurt_delay_t += dt;
        else s->hurt_delay_t = 0.0f;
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
            s->n_models++;
            s->cur_model_hp = u->hp_model;
          }
        }
      }

      /* Authentic CoH2 HQ healing: ZERO passive healing unless HQ Medics upgrade (hq_healing_aura_mp) is purchased! */
      if (!u->is_vehicle && pl->global_upg_heal && d_hq < 36.0f && s->cur_model_hp < u->hp_model) {
        s->cur_model_hp = fminf(u->hp_model, s->cur_model_hp + 12.0f * dt);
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
            pl->bldg_hp[s->build_task_tier] = 1000.0f;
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
          sim_move_toward(st, s, hqx, hqz, m->hq_node[pl->hq_side], u->speed * 1.45f, dt, false, false);
        }
        continue;
      }

      /* Infantry recrew of adjacent abandoned team weapon! */
      if (!u->is_vehicle && !u->is_team_weapon && s->n_models >= 3 && s->garrison_id < 0) {
        for (int d = 0; d < SIM_MAX_DROPS; ++d) {
          if (!st->drops[d].active) continue;
          if (sim_dist(s->x, s->z, st->drops[d].x, st->drops[d].z) <= 10.5f) {
            int drop_role = COH2_UNITS[st->drops[d].faction][st->drops[d].unit_idx].role;
            int own_uid = (pl->faction == COH2_FAC_SOVIET)
                          ? (drop_role == ROLE_HMG ? 5 : (drop_role == ROLE_MORTAR ? 6 : 7))
                          : (drop_role == ROLE_HMG ? 2 : (drop_role == ROLE_MORTAR ? 3 : 6));
            const Coh2UnitSpec *wu = &COH2_UNITS[pl->faction][own_uid];
            if (pl->pop_used + wu->pop <= sim_player_pop_cap(pl)) {
              int nsq = sim_spawn_squad(st, side, own_uid);
              if (nsq >= 0) {
                pl->sq[nsq].x = st->drops[d].x;
                pl->sq[nsq].z = st->drops[d].z;
                pl->sq[nsq].n_models = (wu->n_models < 3) ? wu->n_models : 3;
                if (s->n_models >= 4) s->n_models--;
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

      /* Regular movement */
      s->is_moving = false;
      if (s->garrison_id < 0 && s->stun_t <= 0.0f) {
        float dist_dest = sim_dist(s->x, s->z, s->dest_x, s->dest_z);
        if (dist_dest > 2.5f) {
          float spd = u->speed;
          if (s->suppression >= 0.70f) spd *= 0.12f;
          else if (s->suppression >= 0.25f) spd *= 0.50f;
          bool crush = (u->is_vehicle && u->armor_front >= 30.0f);
          sim_move_toward(st, s, s->dest_x, s->dest_z, s->target_pt, spd, dt, s->reverse_move, crush);
          s->is_moving = true;
          if (u->is_team_weapon) s->setup_prog = 0.0f;
        } else if (u->is_team_weapon) {
          /* Authentic CoH2 team-weapon auto-facing: orient toward target_enemy (or enemy HQ) instead of backwards! */
          float ftx = m->hq_x[en->hq_side], ftz = m->hq_z[en->hq_side];
          if (s->target_enemy >= 0 && s->target_enemy < SIM_MAX_SQUADS && sim_is_enemy_visible(st, side, s->target_enemy)) {
            ftx = en->sq[s->target_enemy].x; ftz = en->sq[s->target_enemy].z;
          }
          float want_ang = atan2f(ftz - s->z, ftx - s->x);
          float ang_diff = fabsf(sim_wrap_angle(want_ang - s->facing)) * (180.0f / SIM_PI);
          if (s->setup_prog < u->setup_sec) {
            s->facing = want_ang;
            s->setup_prog += dt;
          } else if (u->arc_deg < 170.0f && ang_diff > u->arc_deg * 0.90f &&
                     s->target_enemy >= 0 && sim_is_enemy_visible(st, side, s->target_enemy)) {
            /* Enemy stepped outside firing cone -> pack & re-orient toward threat (authentic CoH2 auto-rotate!) */
            s->facing = want_ang;
            s->setup_prog = 0.0f;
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
    if (cappers[0] > 0 && cappers[1] == 0) {
      st->pt_capping_side[i] = 0;
      float rate = (0.045f + 0.015f * fminf(2.0f, cap_pow[0])) * dt;
      if (st->pt_owner[i] == 1) {
        st->pt_cap[i] -= rate * 1.4f; /* decapping is faster than capping */
        if (st->pt_cap[i] <= 0.0f) { st->pt_owner[i] = -1; st->pt_cap[i] = 0.0f; }
      } else if (st->pt_owner[i] == -1) {
        st->pt_cap[i] += rate;
        if (st->pt_cap[i] >= 1.0f) { st->pt_owner[i] = 0; st->pt_cap[i] = 1.0f; st->p[0].pts_captured++; }
      }
    } else if (cappers[1] > 0 && cappers[0] == 0) {
      st->pt_capping_side[i] = 1;
      float rate = (0.045f + 0.015f * fminf(2.0f, cap_pow[1])) * dt;
      if (st->pt_owner[i] == 0) {
        st->pt_cap[i] -= rate * 1.4f;
        if (st->pt_cap[i] <= 0.0f) { st->pt_owner[i] = -1; st->pt_cap[i] = 0.0f; }
      } else if (st->pt_owner[i] == -1) {
        st->pt_cap[i] += rate;
        if (st->pt_cap[i] >= 1.0f) { st->pt_owner[i] = 1; st->pt_cap[i] = 1.0f; st->p[1].pts_captured++; }
      }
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

  /* 3. Squad-vs-Squad Direct & Indirect Combat */
  for (int side = 0; side < 2; ++side) {
    SimPlayer *ap = &st->p[side], *dp = &st->p[1 - side];
    for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
      SimSquad *a = &ap->sq[i];
      if (!a->alive || a->retreating || a->stun_t > 0.0f || a->build_task_tier > 0) continue;
      const Coh2UnitSpec *au = &COH2_UNITS[ap->faction][a->unit_idx];
      if (au->is_team_weapon && a->setup_prog < au->setup_sec) continue;
      if (a->weapon_cd > 0.0f) continue;

      /* Pick best valid visible target within weapon range & arc */
      int best_t = -1;
      float best_score = -1e9f;
      for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
        const SimSquad *e = &dp->sq[j];
        if (!e->alive) continue;
        float d = sim_dist(a->x, a->z, e->x, e->z);
        if (d > au->range_max || d < au->range_min) continue;
        if (!sim_is_enemy_visible(st, side, j)) continue;
        /* Direct-fire weapons require unobstructed TrueSight LOS (indirect mortar shoots over buildings!) */
        if (au->role != ROLE_MORTAR && !sim_has_los(st, a->x, a->z, e->x, e->z)) continue;
        if (au->is_team_weapon && au->arc_deg < 170.0f) {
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
        /* AT guns/TDs prioritize armor; infantry/HMGs prioritize non-vehicles + model target_bias */
        float sc = -d * 0.05f;
        if ((au->role == ROLE_AT_GUN || au->role == ROLE_TD) && eu->is_vehicle) sc += 8.0f;
        else if (au->pen_near < 15.0f && eu->is_vehicle && eu->armor_front > 15.0f) sc -= 8.0f;
        else if (!eu->is_vehicle) sc += 2.0f;
        if (eu->is_vehicle || eu->role == ROLE_HMG) sc += 2.5f * a->target_bias;
        else sc -= 1.5f * a->target_bias;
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
          dp->bldg_hp[target_b] -= bdmg;
          ap->dmg_dealt += bdmg;
          dp->dmg_taken += bdmg;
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
      if (au->role == ROLE_MORTAR) {
        /* Indirect fire does NOT gain direct-fire target_size aim bonus; authentic 5.2s reload cycle */
        cyc = fmaxf(cyc, 5.2f);
        if (d < 20.0f) continue; /* inside minimum firing range — helpless when rushed! */
        if (t->is_moving || t->retreating) acc = 0.08f;
        else if (tu->is_vehicle) acc = 0.06f;
        else if (t->garrison_id >= 0 || tu->is_team_weapon) acc = 0.36f; /* counters static HMGs & houses! */
        else acc = 0.20f;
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
      if (a->has_upgrade) {
        if (au->role == ROLE_ENG) { dmg_mult = 1.9f; } /* Flamethrower! */
        else if (au->role == ROLE_INF && tu->is_vehicle && ap->faction == COH2_FAC_GERMAN) { pen = 135.0f; dmg_mult = 2.2f; } /* Panzerschreck! */
        else { dmg_mult = 1.38f; } /* MG42 LMG / PPSh / DP-28 */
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
      if (t->retreating) acc *= 0.45f;

      /* Dynamic Terrain Cover, Directional Flanking Negation, Craters & Destructible Garrisons! */
      int tgx = map_gx(m, t->x), tgz = map_gz(m, t->z);
      char tcell = st->dyn_grid[tgz][tgx];
      float supp_mult = 1.0f;
      if (!tu->is_vehicle) {
        if (t->garrison_id >= 0) {
          if (au->role == ROLE_MORTAR || (a->has_upgrade && au->role == ROLE_ENG)) dmg_mult *= 1.85f;
          else { acc *= 0.48f; dmg_mult *= 0.55f; supp_mult = 0.0f; }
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
          }
        } else if (t->is_moving && (tcell == '.' || tcell == 'R')) {
          /* Moving across open ground / roads without cover exposes squads to incoming fire! */
          acc = fminf(0.95f, acc * 1.15f);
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
      int n_fire = (au->is_vehicle || au->is_team_weapon) ? 1 : a->n_models;
      float eff_shots = au->shots_cycle + (au->shots_cycle_far - au->shots_cycle) * rfrac;
      float expected_hits = (float)n_fire * eff_shots * coh2_clampf(acc, 0.02f, 0.95f) * pen_prob;
      float total_dmg = expected_hits * au->dmg * dmg_mult;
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

    /* Authentic CoH2 Base Sector Defensive AT/MG Emplacements (guard HQ sector against cheap early dives!) */
    float hqx = m->hq_x[ap->hq_side], hqz = m->hq_z[ap->hq_side];
    if (st->base_mg_cd[side][0] > 0.0f) st->base_mg_cd[side][0] -= dt;
    if (st->base_mg_cd[side][0] <= 0.0f) {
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
static void sim_init_match(SimState *st, const Coh2Map *map,
                           int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                           int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                           uint64_t seed, bool swap_spawns) {
  memset(st, 0, sizeof(*st));
  st->map = map;
  st->rng.s = seed ? seed : 0x123456789abcdefULL;
  st->winner = -1;

  /* Copy per-match mutable terrain grid & cover durability (supports cover destruction & shell craters!) */
  memcpy(st->dyn_grid, map->grid, sizeof(st->dyn_grid));
  for (int z = 0; z < map->gh; ++z) {
    for (int x = 0; x < map->gw; ++x) {
      char c = st->dyn_grid[z][x];
      st->cover_hp[z][x] = (c == 'H') ? 160 : ((c == 'L') ? 80 : ((c == 'G') ? 255 : 0));
    }
  }

  for (int i = 0; i < map->n_pts; ++i) { st->pt_owner[i] = -1; st->pt_capping_side[i] = -1; }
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
    pl->ai_personality = (int)(srng_next(&st->rng) % 4ULL);
    /* Built-in AI ALWAYS gets full Commanders; LNN-MoE trains 50% with Commander / 50% Standard Army
       so it dominates BOTH live Commander play AND standard-army private RelicCoH2.exe sessions! */
    pl->cmd_available = (ctrls[s] == CTRL_BUILTIN_AI) ? true : ((srng_next(&st->rng) & 1ULL) != 0);
    pl->model = mods[s];
    pl->hq_side = swap_spawns ? (1 - s) : s;
    pl->mp = 440.0f;
    pl->fuel = 15.0f;
    pl->muni = 0.0f;
    pl->vp = SIM_START_VP;
    pl->bldg_built[0] = true; /* HQ starts built (3000 HP, matching real CoH2 hq_mp!) */
    pl->bldg_hp[0] = 3000.0f;
    float hqx = map->hq_x[pl->hq_side], hqz = map->hq_z[pl->hq_side];
    float dir_x = (hqx > 0.0f) ? -1.0f : 1.0f;
    pl->bldg_x[0] = hqx; pl->bldg_z[0] = hqz;
    for (int t = 1; t < COH2_NUM_BLDGS; ++t) {
      pl->bldg_x[t] = hqx + dir_x * (14.0f + 3.0f * (float)t);
      pl->bldg_z[t] = hqz + ((float)t - 2.5f) * 9.0f;
    }
    /* Starting squad: 1 Combat Engineer (Soviet) or 1 Pioneer (Ostheer) */
    sim_spawn_squad(st, s, 0);
  }
  sim_update_supply(st);
  /* Low-latency direct-bridge DR: 0.5s..2.0s (1, 2, 3, 4 ticks) matching optimized 5ms-poll / 2ms-SCAR live bridge! */
  static const int dr_periods[4] = { 1, 2, 3, 4 };
  st->model_micro_period = dr_periods[srng_next(&st->rng) % 4ULL];
  st->expert_ramp = 1.0f;
}

static SimResult sim_run_match_ramp(const Coh2Map *map,
                                    int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                    int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                    uint64_t seed, bool swap_spawns, int fixed_micro_period,
                                    float expert_ramp) {
  SimState st;
  sim_init_match(&st, map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, seed, swap_spawns);
  if (fixed_micro_period > 0) st.model_micro_period = fixed_micro_period;
  st.expert_ramp = (expert_ramp > 0.0f && expert_ramp <= 1.0f) ? expert_ramp : 1.0f;
  int mic_p = st.model_micro_period;
  int mac_p = (mic_p > 4) ? mic_p : 4;

  for (st.tick = 0; st.tick < SIM_MAX_TICKS; ++st.tick) {
    st.sim_sec = (float)st.tick * SIM_DT;

    if ((st.tick & 3) == 0) sim_update_supply(&st); /* every 2.0s */
    sim_refresh_visibility(&st);

    for (int side = 0; side < 2; ++side) {
      if (st.p[side].ctrl_type == CTRL_LNN_MOE) {
        if ((st.tick % mac_p) == 0) sim_model_macro_step(&st, side, SIM_DT * (float)mac_p);
        if ((st.tick % mic_p) == 0) sim_model_micro_step(&st, side, SIM_DT * (float)mic_p);
      } else {
        /* Authentic AI replan interval scaling: Easy=7s, Std=3s, Hard=2s, Expert=1.5s, ULTRA=1.0s! */
        int exp_period = (st.expert_ramp > 0.0f && st.expert_ramp < 0.50f) ? 4 : 3;
        int period = (st.p[side].ai_diff >= AI_DIFF_ULTRA) ? 2 :
                     ((st.p[side].ai_diff == AI_DIFF_EXPERT) ? exp_period :
                     ((st.p[side].ai_diff == AI_DIFF_HARD) ? 4 :
                     ((st.p[side].ai_diff == AI_DIFF_STANDARD) ? 6 : 14)));
        if ((st.tick % period) == (side & 1)) sim_builtin_ai_step(&st, side);
      }
    }

    sim_step_combat_and_world(&st);

    /* Authentic CoH2 termination: VP hits 0 OR Total Base Annihilation (HQ + ALL tech buildings destroyed!) */
    bool annih0 = (st.p[0].bldg_hp[0] <= 0.0f);
    bool annih1 = (st.p[1].bldg_hp[0] <= 0.0f);
    for (int b = 1; b < COH2_NUM_BLDGS; ++b) {
      if (st.p[0].bldg_built[b] && st.p[0].bldg_hp[b] > 0.0f) annih0 = false;
      if (st.p[1].bldg_built[b] && st.p[1].bldg_hp[b] > 0.0f) annih1 = false;
    }
    if (annih0 || annih1) {
      st.winner = annih0 ? 1 : 0;
      break;
    }
    if (st.p[0].vp <= 0.0f || st.p[1].vp <= 0.0f) {
      st.winner = (st.p[0].vp > st.p[1].vp) ? 0 : 1;
      break;
    }
  }

  if (st.winner < 0) {
    if (fabsf(st.p[0].vp - st.p[1].vp) > 0.5f) st.winner = (st.p[0].vp > st.p[1].vp) ? 0 : 1;
    else st.winner = (st.p[0].dmg_dealt >= st.p[1].dmg_dealt) ? 0 : 1;
  }

  SimResult res;
  memset(&res, 0, sizeof(res));
  res.winner = st.winner;
  res.sim_sec = st.sim_sec;
  res.terrain_changes = st.terrain_changes;
  res.gars_destroyed = st.gars_destroyed;
  for (int s = 0; s < 2; ++s) {
    const SimPlayer *pl = &st.p[s], *en = &st.p[1 - s];
    res.vp[s] = pl->vp;
    res.squads_killed[s] = pl->squads_killed;
    res.squads_lost[s] = pl->squads_lost;
    res.vehicles_killed[s] = pl->vehicles_killed;
    res.med_tanks_built[s] = pl->med_tanks_built;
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

    /* v5.8 Balanced High-Fidelity RTS Combined-Arms Fitness:
         1. Dominant terminal victory (+24 vs -14) so winning is ALWAYS king
         2. Moderate VP margin/lead (prevents T0 VP-suicide from drowning out Fuel & Tech during Expert losses!)
         3. Strong Fuel supply + Fuel denial + T2->T3->T4 + T-34/76 & T-34/85 (or P4/Panther/Tiger) armor mastery
         4. Squad preservation (retreat/reinforce discipline) + anti-armor destruction + MoE router diversity */
    float win_term = (res.winner == s) ? (24.0f + 3.0f * (1.0f - st.sim_sec / ((float)SIM_MAX_TICKS * SIM_DT))) : -14.0f;
    float vp_margin = (pl->vp - en->vp) / 70.0f;
    if (pl->bldg_hp[0] <= 0.0f) vp_margin = fminf(vp_margin, -6.0f); /* HQ annihilation negates any VP lead mirage! */
    float vp_time = coh2_clampf(pl->vp_lead_integral / 180.0f, -3.5f, 3.5f);
    float combat = coh2_clampf((pl->dmg_dealt - pl->dmg_taken) / 2200.0f
                 + 0.40f * (float)pl->squads_killed - 0.65f * (float)pl->squads_lost
                 + 1.80f * (float)pl->vehicles_killed - 0.55f * (float)pl->vehicles_lost, -7.0f, 8.0f);
    float pres_bonus = 0.06f * fminf(15.0f, (float)pl->retreats_done)
                     - ((pl->retreats_done > 45) ? (0.04f * fminf(50.0f, (float)(pl->retreats_done - 45))) : 0.0f)
                     + 0.04f * fminf(25.0f, (float)pl->reinforces_done)
                     + 0.35f * fminf(4.0f, (float)pl->cmd_callins_done)
                     + 0.35f * fminf(3.0f, (float)pl->recrews_done);
    float base_term = 0.60f * (float)pl->bldgs_killed - 0.90f * (float)pl->bldgs_lost
                    - 2.0f * (1.0f - pl->bldg_hp[0] / 3000.0f);
    float fuel_adv = coh2_clampf((pl->fuel_earned - en->fuel_earned * 0.55f) / 350.0f, -1.0f, 1.5f);
    float map_ctrl = 0.10f * fminf(30.0f, (float)pl->pts_captured)
                   + 1.60f * pl->tech_reached
                   + (pl->bldg_built[4] ? 2.50f : 0.0f)
                   + 6.50f * fminf(1.5f, pl->fuel_earned / 350.0f)
                   + 2.50f * fuel_adv
                   + 0.40f * fminf(4.0f, (float)pl->tanks_built)
                   + 2.80f * fminf(4.0f, (float)pl->med_tanks_built)
                   - 0.80f * fminf(3.0f, (float)pl->su76_built)
                   + (pl->global_upg_heal ? 0.65f : 0.0f)
                   + (pl->global_upg_snare ? 0.50f : 0.0f);
    float spend_pen = (pl->mp > 700.0f) ? -fminf(2.5f, (pl->mp - 700.0f) / 400.0f) : 0.0f;
    if (pl->fuel > 115.0f) {
      spend_pen -= fminf(4.0f, (pl->fuel - 115.0f) / 70.0f); /* convert fuel into T2->T3->T4 + T-34/76, T-34/85, P4, Panther! */
    }
    float moe_bonus = (pl->ctrl_type == CTRL_LNN_MOE) ? (1.2f * res.moe_balance[s]) : 0.0f;
    res.fitness[s] = win_term + vp_margin + vp_time + combat + pres_bonus + base_term + map_ctrl + spend_pen + moe_bonus;
  }
  return res;
}

static SimResult sim_run_match_ex(const Coh2Map *map,
                                  int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                                  int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                                  uint64_t seed, bool swap_spawns, int fixed_micro_period) {
  return sim_run_match_ramp(map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, seed, swap_spawns, fixed_micro_period, 1.0f);
}

static SimResult sim_run_match(const Coh2Map *map,
                               int fac0, int ctrl0, int diff0, const Coh2LnnMoeModel *m0,
                               int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                               uint64_t seed, bool swap_spawns) {
  return sim_run_match_ramp(map, fac0, ctrl0, diff0, m0, fac1, ctrl1, diff1, m1, seed, swap_spawns, 0, 1.0f);
}

#endif /* COH2_SIM_CORE_H */
