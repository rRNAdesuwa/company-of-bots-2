/* GYM2 archive only. Mirror trajectory.py; no dependency on a live bridge ABI. */
#ifndef MJA_GYM2_ARCHIVE_H
#define MJA_GYM2_ARCHIVE_H
#include <stdint.h>
typedef struct {
    int32_t magic, faction, diff, winner;
    float own_vp, opp_vp, game_sec;
    int32_t n_mac, n_mic, n_pt, k_sq, l_sq, k_veh, bldg_done, units_done;
    int32_t t3_done, t4_done, mt_done, cmds_ok, cmds_fail;
    float t3_sec, t4_sec, fuel_earned;
    int32_t map_idx, worker_id, episode_id, model_gen;
    float temp_mac, temp_mic, temp_pt, temp_gate, total_reward;
} GymTrajHeader;
typedef struct {
    float x[52], h_in[64], dt, t_sec;
    int32_t n_cands, cand_idx[20];
    float cand_bias[20];
    int32_t chosen_ci;
    float logp_cand;
    int32_t gate_mask, gate_taken;
    float logp_gates, reward;
} GymMacStep;
typedef struct {
    int32_t sq_id;
    float x[48], h_in[44], dt, t_sec;
    int32_t ord_mask;
    float ord_bias[12];
    int32_t chosen_ord;
    float logp_ord, reward;
} GymMicStep;
typedef struct {
    float sq_h[44], t_sec;
    int32_t n_cands;
    float pf[20][16], base_sc[20];
    int32_t chosen_ci;
    float logp_pt, reward;
} GymPtStep;
#endif
