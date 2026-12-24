#ifndef COH2_GYM_TRAJ_H
#define COH2_GYM_TRAJ_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Same binary layout. V3 uses cumulative production and local mic/pt
   conversion bonuses. V2 duplicated global rewards in those two fields. */
#define GYM_TRAJ_MAGIC_V2 0x47594D32u
#define GYM_TRAJ_MAGIC_V3 0x47594D33u
/* V4: both factions use VP returns. Only Soviet point residuals are scaled. */
#define GYM_TRAJ_MAGIC 0x47594D34u
#define GYM_SELFPLAY_DIFF 4  /* matchup tag only. Neither seat runs an AI. */
#define GYM_SOV_PT_SCALE 0.40f
#define GYM_MAX_MAC_CANDS 20
#define GYM_MAX_PT_CANDS  20
#define GYM_MAC_IN 52
#define GYM_MAC_H  64
#define GYM_MIC_IN 48
#define GYM_MIC_H  44
#define GYM_PT_FEAT 16

typedef struct {
    uint32_t magic;
    int32_t  faction;      /* 0=soviet, 1=german */
    int32_t  diff;         /* 0=easy, 1=std, 2=hard, 3=expert, 4=selfplay */
    int32_t  winner;       /* +1 own win, -1 own loss, 0 draw */
    float    own_vp;
    float    opp_vp;
    float    game_sec;
    int32_t  n_mac;
    int32_t  n_mic;
    int32_t  n_pt;
    int32_t  k_sq;
    int32_t  l_sq;
    int32_t  k_veh;
    int32_t  bldg_done;
    int32_t  units_done;
    int32_t  t3_done;
    int32_t  t4_done;
    int32_t  mt_done;
    int32_t  cmds_ok;
    int32_t  cmds_fail;
    float    t3_sec;
    float    t4_sec;
    float    fuel_earned;
    int32_t  map_idx;
    int32_t  worker_id;
    int32_t  episode_id;
    int32_t  model_gen;
    float    temp_mac;
    float    temp_mic;
    float    temp_pt;
    float    temp_gate;
    float    total_reward;
} GymTrajHeader;

typedef struct {
    float    x[GYM_MAC_IN];
    float    h_in[GYM_MAC_H];
    float    dt;
    float    t_sec;
    int32_t  n_cands;
    int32_t  cand_idx[GYM_MAX_MAC_CANDS];   /* 0..18 output index */
    float    cand_bias[GYM_MAX_MAC_CANDS];  /* soft bias added to logit */
    int32_t  chosen_ci;                     /* -1 if no cand */
    float    logp_cand;
    uint32_t gate_mask;                     /* bits 0..2 = reinf(19), save(20), upg(21) */
    uint32_t gate_taken;
    float    logp_gates;
    float    reward;
} GymMacStep;

typedef struct {
    int32_t  sq_id;
    float    x[GYM_MIC_IN];
    float    h_in[GYM_MIC_H];
    float    dt;
    float    t_sec;
    uint32_t ord_mask;                      /* 12-bit legal mask */
    float    ord_bias[12];
    int32_t  chosen_ord;
    float    logp_ord;
    float    reward;
} GymMicStep;

typedef struct {
    float    sq_h[GYM_MIC_H];
    float    t_sec;
    int32_t  n_cands;
    float    pf[GYM_MAX_PT_CANDS][GYM_PT_FEAT];
    float    base_sc[GYM_MAX_PT_CANDS];
    int32_t  chosen_ci;
    float    logp_pt;
    float    reward;
} GymPtStep;

#ifdef __cplusplus
}
#endif

#endif /* COH2_GYM_TRAJ_H */
