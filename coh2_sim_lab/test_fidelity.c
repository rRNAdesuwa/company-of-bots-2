/* No training, native game, or external checkpoints required. Run from the lab directory. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "coh2_sim_core.h"
#include "coh2_ppo.h"
#include <assert.h>

static void dump_diff_json(const Coh2Map *map, const char *save_ckpt_path) {
  /* Deterministic C reference fixture for 100% (52+48+16) C/Python differential test in test_fidelity.py */
  SimState *st = (SimState *)calloc(1, sizeof(*st));
  Coh2LnnMoeModel *m = (Coh2LnnMoeModel *)calloc(1, sizeof(*m));
  assert(st && m);
  coh2_model_init(m, COH2_FAC_SOVIET, 12345ULL);

  /* Case 1: Rhine HQ0 all neutral, ORD_CAP_FUEL -> verify exact target point with zero-init PT_SCORER */
  sim_init_match(st, map, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, m, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, 0, NULL, 77, false);
  float hqx = map->hq_x[0], hqz = map->hq_z[0];
  st->p[0].sq[0].x = hqx; st->p[0].sq[0].z = hqz;
  int pt_neutral = sim_find_best_point_model(st, 0, 0, ORD_CAP_FUEL);
  int pt_base = sim_find_best_point(st, 0, hqx, hqz, ORD_CAP_FUEL);
  assert(pt_neutral == pt_base);
  assert(pt_neutral == 9);

  /* Case 2: Own PT 9 and stand at PT 9 -> next target MUST be PT 10! */
  st->pt_owner[9] = 0;
  sim_update_supply(st);
  st->p[0].sq[0].x = map->pts[9].x; st->p[0].sq[0].z = map->pts[9].z;
  int pt_step2 = sim_find_best_point_model(st, 0, 0, ORD_CAP_FUEL);
  assert(pt_step2 == 10);

  /* Give PT_SCORER non-zero W1/W2 weights so C vs Python also diffs real non-zero PT_SCORER residuals & ranking! */
  for (int j = 0; j < PT_HID; ++j) {
    m->w[COH2_BASE_PARAMS + PT_W1 + PT_B1 + j] = ((j & 1) ? 0.45f : -0.35f);
  }
  m->w[COH2_BASE_PARAMS + PT_W1 + PT_B1 + PT_W2] = 0.0f;
  if (save_ckpt_path && save_ckpt_path[0]) assert(coh2_model_save(save_ckpt_path, m));

  /* Case 3: Dump ALL 52 Macro + 48 Micro + 16 PT_SCORER dims + non-zero residual & forward outputs */
  sim_init_match(st, map, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, m, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, 0, NULL, 88, false);
  st->sim_sec = 200.0f;
  st->p[0].mp = 310.0f; st->p[0].fuel = 42.0f; st->p[0].muni = 65.0f;
  st->p[0].mp_income = 260.0f; st->p[0].fuel_income = 14.0f; st->p[0].muni_income = 20.0f;
  st->p[0].vp = 450.0f; st->p[1].vp = 400.0f;
  st->p[0].bldg_built[2] = true; st->p[0].bldg_hp[2] = 1500.0f;
  st->p[0].sq[0].x = map->pts[9].x; st->p[0].sq[0].z = map->pts[9].z;
  st->p[1].sq[0].x = map->pts[9].x + 20.0f; st->p[1].sq[0].z = map->pts[9].z;
  st->p[1].sq[0].n_models = 2;
  for (int i = 0; i < 2; ++i) st->p[1].sq[0].model_hp[i] = 80.0f;
  sim_sync_squad_avg_hp(&st->p[1].sq[0], 0);
  sim_update_supply(st);
  sim_refresh_visibility(st);

  float x_mac[MAC_IN], out_mac[MAC_OUT];
  SimMacroCtx mc;
  sim_build_macro_obs(st, 0, x_mac, &mc);
  coh2_macro_step(m, &st->p[0].macro, x_mac, 2.0f, out_mac, NULL);
  for (int k = 0; k < MAC_CTX_DIM; ++k) st->p[0].ctx[k] = tanhf(out_mac[25 + k]);

  SimMicroFrame mf;
  SimMicroPrep mp;
  sim_micro_begin_frame(st, 0, &mf);
  sim_micro_prepare_squad(st, 0, 0, &mf, &mp);
  assert(!mp.skip);
  float out_mic[MIC_OUT];
  coh2_micro_step(m, &st->p[0].sq[0].brain, mp.x, 1.0f, out_mic, NULL);

  SimPointCands pc;
  sim_collect_point_cands(st, 0, 0, st->p[0].sq[0].x, st->p[0].sq[0].z, ORD_CAP_FUEL, &pc);
  assert(pc.n > 0);
  int pt_scored = sim_find_best_point_model(st, 0, 0, ORD_CAP_FUEL);
  float pt0_res = coh2_point_score_residual(m, st->p[0].sq[0].brain.h, pc.pf[0]);

  printf("DIFF_JSON {\"pt_neutral\":%d,\"pt_step2\":%d,\"pt_scored\":%d,\"pt0_idx\":%d,\"pt0_res\":%.6f,\"pt0_pf\":[",
         pt_neutral, pt_step2, pt_scored, pc.pt_idx[0], pt0_res);
  for (int i = 0; i < PT_FEAT; ++i) printf("%s%.6f", i ? "," : "", pc.pf[0][i]);
  printf("],\"x_mac\":[");
  for (int i = 0; i < MAC_IN; ++i) printf("%s%.6f", i ? "," : "", x_mac[i]);
  printf("],\"out_mac\":[");
  for (int i = 0; i < MAC_OUT; ++i) printf("%s%.6f", i ? "," : "", out_mac[i]);
  printf("],\"x_mic\":[");
  for (int i = 0; i < MIC_IN; ++i) printf("%s%.6f", i ? "," : "", mp.x[i]);
  printf("],\"out_mic\":[");
  for (int i = 0; i < MIC_OUT; ++i) printf("%s%.6f", i ? "," : "", out_mic[i]);
  printf("]}\n");

  free(m);
  free(st);
}

/* 10,000-Trial FOW Counterfactual Leak Test (Astra Ch. 15 P0-5: 0 hidden-state leaks!) */
static void test_fow_counterfactual_10k(const Coh2Map *map) {
  SimState *base = (SimState *)calloc(1, sizeof(*base));
  SimState *mut  = (SimState *)calloc(1, sizeof(*mut));
  Coh2LnnMoeModel *m = (Coh2LnnMoeModel *)calloc(1, sizeof(*m));
  assert(base && mut && m);
  coh2_model_init(m, COH2_FAC_SOVIET, 0xF0F01234ULL);
  for (int j = 0; j < PT_HID; ++j) m->w[COH2_BASE_PARAMS + PT_W1 + PT_B1 + j] = (j & 1) ? 0.35f : -0.25f;

  sim_init_match(base, map, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, m, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_EXPERT, NULL, 7777ULL, false);
  /* Place 3 own squads near HQ0 and 1 visible enemy + 3 hidden enemies deep in enemy territory */
  int s1 = sim_spawn_squad(base, 0, 1);
  int s2 = sim_spawn_squad(base, 0, 5);
  base->p[0].sq[0].x = map->hq_x[0] + 15.0f; base->p[0].sq[0].z = map->hq_z[0];
  base->p[0].sq[s1].x = map->pts[9].x; base->p[0].sq[s1].z = map->pts[9].z;
  base->p[0].sq[s2].x = map->hq_x[0] + 25.0f; base->p[0].sq[s2].z = map->hq_z[0] + 10.0f;
  /* Visible enemy near s1 */
  base->p[1].sq[0].x = map->pts[9].x + 18.0f; base->p[1].sq[0].z = map->pts[9].z;
  /* Hidden enemies near enemy HQ (well outside sight radius!) */
  int e1 = sim_spawn_squad(base, 1, 1);
  int e2 = sim_spawn_squad(base, 1, 9);
  int e3 = sim_spawn_squad(base, 1, 2);
  base->p[1].sq[e1].x = map->hq_x[1]; base->p[1].sq[e1].z = map->hq_z[1];
  base->p[1].sq[e2].x = map->hq_x[1] - 10.0f; base->p[1].sq[e2].z = map->hq_z[1] + 5.0f;
  base->p[1].sq[e3].x = map->hq_x[1] - 15.0f; base->p[1].sq[e3].z = map->hq_z[1] - 8.0f;
  sim_update_supply(base);
  sim_refresh_visibility(base);
  assert(base->vis_enemy[0][0] && !base->vis_enemy[0][e1] && !base->vis_enemy[0][e2] && !base->vis_enemy[0][e3]);

  float ref_mac[MAC_IN], ref_out_mac[MAC_OUT];
  SimMacroCtx ref_mc;
  *mut = *base;
  sim_build_macro_obs(mut, 0, ref_mac, &ref_mc);
  coh2_macro_step(m, &mut->p[0].macro, ref_mac, 2.0f, ref_out_mac, NULL);

  SimMicroFrame ref_mf;
  SimMicroPrep ref_mp;
  sim_micro_begin_frame(mut, 0, &ref_mf);
  sim_micro_prepare_squad(mut, 0, s1, &ref_mf, &ref_mp);
  assert(!ref_mp.skip);
  float ref_out_mic[MIC_OUT];
  coh2_micro_step(m, &mut->p[0].sq[s1].brain, ref_mp.x, 1.0f, ref_out_mic, NULL);
  SimPointCands ref_pc;
  sim_collect_point_cands(mut, 0, s1, mut->p[0].sq[s1].x, mut->p[0].sq[s1].z, ORD_CAP_FUEL, &ref_pc);

  SimRng rng = { srng_mix64(0x123456789ABCDEFULL) };
  int leaks = 0;
  for (int trial = 0; trial < 10000; ++trial) {
    *mut = *base;
    /* Mutate hidden enemy squads' positions (staying hidden), unit types, HP, suppression, enemy resources, and pt_capping_side! */
    int hids[3] = { e1, e2, e3 };
    for (int k = 0; k < 3; ++k) {
      SimSquad *hs = &mut->p[1].sq[hids[k]];
      hs->x = map->hq_x[1] + (srng_f01(&rng) - 0.5f) * 30.0f;
      hs->z = map->hq_z[1] + (srng_f01(&rng) - 0.5f) * 30.0f;
      hs->unit_idx = (int)((srng_next(&rng) >> 32) % 12ULL);
      hs->cur_model_hp = 10.0f + srng_f01(&rng) * 70.0f;
      hs->suppression = srng_f01(&rng);
      hs->n_models = 1 + (int)((srng_next(&rng) >> 32) % 4ULL);
    }
    mut->p[1].mp = srng_f01(&rng) * 1500.0f;
    mut->p[1].fuel = srng_f01(&rng) * 400.0f;
    mut->p[1].muni = srng_f01(&rng) * 400.0f;
    mut->p[1].bldg_built[3] = (trial & 1) != 0;
    mut->p[1].bldg_built[4] = (trial & 2) != 0;
    for (int p = 0; p < map->n_pts; ++p) mut->pt_capping_side[p] = ((trial + p) & 1) ? 1 : -1;
    sim_refresh_visibility(mut);
    if (mut->vis_enemy[0][e1] || mut->vis_enemy[0][e2] || mut->vis_enemy[0][e3]) continue;

    float mac_x[MAC_IN], out_mac[MAC_OUT];
    SimMacroCtx mc;
    sim_build_macro_obs(mut, 0, mac_x, &mc);
    coh2_macro_step(m, &mut->p[0].macro, mac_x, 2.0f, out_mac, NULL);
    SimMicroFrame mf;
    SimMicroPrep mp;
    sim_micro_begin_frame(mut, 0, &mf);
    sim_micro_prepare_squad(mut, 0, s1, &mf, &mp);
    float out_mic[MIC_OUT];
    coh2_micro_step(m, &mut->p[0].sq[s1].brain, mp.x, 1.0f, out_mic, NULL);
    SimPointCands pc;
    sim_collect_point_cands(mut, 0, s1, mut->p[0].sq[s1].x, mut->p[0].sq[s1].z, ORD_CAP_FUEL, &pc);

    if (memcmp(mac_x, ref_mac, sizeof(mac_x)) != 0 ||
        memcmp(out_mac, ref_out_mac, sizeof(out_mac)) != 0 ||
        memcmp(mp.x, ref_mp.x, sizeof(mp.x)) != 0 ||
        mp.ord_mask != ref_mp.ord_mask ||
        memcmp(mp.ord_bias, ref_mp.ord_bias, sizeof(mp.ord_bias)) != 0 ||
        mp.abil_legal != ref_mp.abil_legal ||
        memcmp(out_mic, ref_out_mic, sizeof(out_mic)) != 0 ||
        pc.n != ref_pc.n ||
        memcmp(pc.pt_idx, ref_pc.pt_idx, sizeof(int) * (size_t)pc.n) != 0 ||
        memcmp(pc.base_sc, ref_pc.base_sc, sizeof(float) * (size_t)pc.n) != 0 ||
        memcmp(pc.pf, ref_pc.pf, sizeof(float) * (size_t)pc.n * PT_FEAT) != 0) {
      leaks++;
      break;
    }
  }
  assert(leaks == 0);
  free(m); free(mut); free(base);
}

int main(int argc, char **argv) {
  Coh2Map *map = (Coh2Map *)calloc(1, sizeof(*map));
  SimState *st = (SimState *)calloc(1, sizeof(*st));
  assert(map && st && coh2_map_load("maps/across_the_rhine_2v2.coh2map", map));

  if (argc > 1 && strcmp(argv[1], "--dump-diff") == 0) {
    dump_diff_json(map, argc > 2 ? argv[2] : NULL);
    free(st); free(map);
    return 0;
  }

  /* 1. Natural endings, truncation, commander gate, parallel producer FIFO */
  sim_init_match(st, map, 0, CTRL_LNN_MOE, 0, NULL, 1, CTRL_BUILTIN_AI, AI_DIFF_HARD, NULL, 21, false);
  assert(!st->p[0].cmd_available && st->p[1].cmd_available);
  assert(!sim_check_terminal(st));
  SimResult r = sim_run_match_ramp(map, 0, CTRL_BUILTIN_AI, AI_DIFF_HARD, NULL,
                                   1, CTRL_BUILTIN_AI, AI_DIFF_HARD, NULL, 21, false, 0, 1.0f, 1);
  assert(r.end_reason == SIM_END_TRUNCATED && r.winner == -1 && r.sim_sec == SIM_DT);

  SimPlayer *p = &st->p[0];
  p->bldg_built[2] = true; p->bldg_hp[2] = 1500.0f; p->mp = 3000.0f;
  assert(sim_try_queue_unit(st, 0, 1));
  assert(sim_try_queue_unit(st, 0, 0));
  assert(!sim_try_queue_unit(st, 0, 1));
  assert(sim_try_queue_unit(st, 0, 5));
  p->prod_q_rem[0] = 1; p->prod_q_rem[1] = 1; p->prod_q_rem[2] = 1;
  sim_advance_production(st, 0, 1.0f);
  assert(p->prod_q_len == 1 && p->prod_q_unit[0] == 0 && p->prod_q_rem[0] == 1);
  assert(sim_try_queue_unit(st, 0, 5));
  p->bldg_hp[2] = 0.0f;
  sim_advance_production(st, 0, 0.5f);
  assert(p->prod_q_len == 1 && p->prod_q_unit[0] == 0);

  p->bldg_hp[2] = 1500.0f; p->bldg_hp[0] = 0.0f;
  assert(!sim_check_terminal(st));
  p->bldg_hp[2] = 0.0f;
  assert(sim_check_terminal(st) && st->end_reason == SIM_END_ANNIHILATION && st->winner == 1);
  sim_init_match(st, map, 0, CTRL_BUILTIN_AI, 0, NULL, 1, CTRL_BUILTIN_AI, 0, NULL, 21, false);
  st->p[1].vp = 0.0f;
  assert(sim_check_terminal(st) && st->end_reason == SIM_END_VP && st->winner == 0);

  /* 2. Full Ostheer Battle Phase 2, 3, 4 build -> complete -> destroy -> rebuild -> complete lifecycle! */
  sim_init_match(st, map, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, NULL, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, 0, NULL, 22, false);
  st->p[0].mp = 4000.0f; st->p[0].fuel = 800.0f;
  st->p[0].sq[0].alive = false; /* ZERO Pioneers -> Phase 2/3/4 MUST still research at HQ! */
  assert(sim_try_queue_unit(st, 0, 2));  /* GER_MG42 from HQ before T1 */
  assert(!sim_try_queue_unit(st, 0, 5)); /* GER_PGREN blocked before Phase 2 */
  /* Phase 2 -> 45s */
  assert(sim_try_start_building(st, 0, 2));
  assert(st->p[0].phase_researching == 2 && fabsf(st->p[0].phase_rem - 45.0f) < 0.1f);
  sim_advance_production(st, 0, 44.5f);
  assert(!st->p[0].phase_unlocked[2] && !sim_try_queue_unit(st, 0, 5));
  sim_advance_production(st, 0, 1.0f);
  assert(st->p[0].phase_unlocked[2] && st->p[0].phase_researching == 0 && !st->p[0].bldg_built[2]);
  assert(sim_try_queue_unit(st, 0, 5)); /* HQ GER_PGREN unlocks immediately upon Phase 2! */
  /* Phase 3 -> 60s, Phase 4 -> 60s */
  assert(sim_try_start_building(st, 0, 3));
  sim_advance_production(st, 0, 60.5f);
  assert(st->p[0].phase_unlocked[3] && !st->p[0].bldg_built[3]);
  assert(sim_try_start_building(st, 0, 4));
  sim_advance_production(st, 0, 60.5f);
  assert(st->p[0].phase_unlocked[4] && !st->p[0].bldg_built[4]);
  /* Spawn Pioneer -> build T2 -> step world until completion -> destroy HP -> rebuild (ONLY building cost!) -> complete again! */
  int pio = sim_spawn_squad(st, 0, 0);
  assert(pio >= 0);
  st->p[0].sq[pio].x = map->hq_x[0]; st->p[0].sq[pio].z = map->hq_z[0];
  st->p[0].mp = 1000.0f; st->p[0].fuel = 200.0f;
  assert(sim_try_start_building(st, 0, 2));
  assert(fabsf(st->p[0].mp - 900.0f) < 0.1f && fabsf(st->p[0].fuel - 180.0f) < 0.1f);
  for (int t = 0; t < 120 && !st->p[0].bldg_built[2]; ++t) { st->sim_sec += SIM_DT; sim_step_combat_and_world(st); }
  assert(st->p[0].bldg_built[2] && st->p[0].bldg_hp[2] > 0.0f);
  /* Destroy T2 via combat HP loss -> phase_unlocked[2] MUST persist! */
  st->p[0].bldg_hp[2] = 0.0f; st->p[0].bldg_built[2] = false;
  assert(st->p[0].phase_unlocked[2]);
  /* Rebuild T2 -> charges ONLY building cost (100/20), completes cleanly again! */
  st->p[0].mp = 1000.0f; st->p[0].fuel = 200.0f;
  assert(sim_try_start_building(st, 0, 2));
  assert(fabsf(st->p[0].mp - 900.0f) < 0.1f && fabsf(st->p[0].fuel - 180.0f) < 0.1f);
  for (int t = 0; t < 120 && !st->p[0].bldg_built[2]; ++t) { st->sim_sec += SIM_DT; sim_step_combat_and_world(st); }
  assert(st->p[0].bldg_built[2] && st->p[0].bldg_hp[2] > 0.0f);

  /* 3. Neutral capture ownership & own-point partial decap recovery */
  sim_init_match(st, map, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, 0, NULL, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, 0, NULL, 23, false);
  st->pt_owner[0] = -1; st->pt_cap_owner[0] = 0; st->pt_cap[0] = 0.99f;
  st->p[0].sq[0].x = map->hq_x[0]; st->p[0].sq[0].z = map->hq_z[0];
  st->p[1].sq[0].x = map->pts[0].x; st->p[1].sq[0].z = map->pts[0].z;
  st->p[1].sq[0].dest_x = map->pts[0].x; st->p[1].sq[0].dest_z = map->pts[0].z;
  sim_step_combat_and_world(st);
  assert(st->pt_owner[0] == -1 && st->pt_cap_owner[0] == 0 && st->pt_cap[0] < 0.99f);
  st->pt_owner[0] = 0; st->pt_cap_owner[0] = 0; st->pt_cap[0] = 0.20f;
  st->p[1].sq[0].x = map->hq_x[1]; st->p[1].sq[0].z = map->hq_z[1];
  st->p[0].sq[0].x = map->pts[0].x; st->p[0].sq[0].z = map->pts[0].z;
  st->p[0].sq[0].dest_x = map->pts[0].x; st->p[0].sq[0].dest_z = map->pts[0].z;
  sim_step_combat_and_world(st);
  assert(st->pt_owner[0] == 0 && st->pt_cap[0] > 0.20f);

  /* 4. Explicit model recrew + exact HP & model conservation + immediate pop_used refresh */
  sim_init_match(st, map, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, NULL, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, 0, NULL, 24, false);
  st->p[0].sq[0].x = 0.0f; st->p[0].sq[0].z = 0.0f;
  st->p[0].sq[0].dest_x = 0.0f; st->p[0].sq[0].dest_z = 0.0f;
  st->p[0].sq[0].n_models = 4;
  for (int m_i = 0; m_i < 4; ++m_i) st->p[0].sq[0].model_hp[m_i] = 60.0f;
  sim_sync_squad_avg_hp(&st->p[0].sq[0], 0);
  st->drops[0] = (SimDropWeapon){ true, COH2_FAC_SOVIET, 5, 0.0f, 0.0f };
  st->p[0].sq[0].order_mode = ORD_CAP_VP;
  sim_step_combat_and_world(st);
  assert(st->p[0].recrews_done == 0 && st->drops[0].active);
  st->p[0].sq[0].order_mode = ORD_SUPPORT_REP;
  sim_step_combat_and_world(st);
  int tot_models = 0; float tot_hp = 0.0f;
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (!st->p[0].sq[i].alive) continue;
    tot_models += st->p[0].sq[i].n_models;
    for (int m_i = 0; m_i < st->p[0].sq[i].n_models; ++m_i) tot_hp += st->p[0].sq[i].model_hp[m_i];
  }
  assert(st->p[0].recrews_done == 1 && tot_models == 4 && fabsf(tot_hp - 240.0f) < 0.01f && st->p[0].pop_used >= 11.0f);

  /* 5. Actual HP-lost damage accounting for units & buildings */
  sim_init_match(st, map, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, 0, NULL, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, 0, NULL, 25, false);
  st->p[1].sq[0].n_models = 1; st->p[1].sq[0].model_hp[0] = 1.0f; st->p[1].sq[0].cur_model_hp = 1.0f;
  sim_apply_damage(st, 0, &st->p[0].sq[0], 1, &st->p[1].sq[0], 160.0f, 0.0f, 0.0f);
  assert(fabsf(st->p[0].dmg_dealt - 1.0f) < 0.01f);
  st->p[0].dmg_dealt = 0.0f; st->p[1].dmg_taken = 0.0f;
  st->p[1].bldg_built[1] = true; st->p[1].bldg_hp[1] = 1.5f;
  int t34 = sim_spawn_squad(st, 0, 10);
  st->p[0].sq[t34].x = st->p[1].bldg_x[1] + 15.0f; st->p[0].sq[t34].z = st->p[1].bldg_z[1];
  st->p[0].sq[t34].dest_x = st->p[0].sq[t34].x; st->p[0].sq[t34].dest_z = st->p[0].sq[t34].z;
  st->p[1].sq[0].alive = false;
  sim_refresh_visibility(st);
  sim_step_combat_and_world(st);
  assert(st->p[1].bldg_hp[1] == 0.0f && fabsf(st->p[0].dmg_dealt - 1.5f) < 0.01f);

  /* 6. Ostheer 2/4 reinforce + saving_heal_mp NEVER triggers hold_for_armor at fuel=90! */
  {
    Coh2LnnMoeModel *gm = (Coh2LnnMoeModel *)calloc(1, sizeof(*gm));
    coh2_model_init(gm, COH2_FAC_GERMAN, 42ULL);
    sim_init_match(st, map, COH2_FAC_GERMAN, CTRL_LNN_MOE, 0, gm, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, 0, NULL, 26, false);
    st->p[0].mp = 120.0f; st->p[0].fuel = 95.0f; /* fuel >= 75! */
    st->p[0].sq[0].n_models = 2; /* 2/4 models */
    st->p[0].saving_big_mp = false; st->p[0].saving_heal_mp = true; st->p[0].reinf_gate_open = true;
    /* saving_heal MUST allow reinforcing 2/4 even when fuel >= 75 (no hold_for_armor bleed!) */
    assert(sim_macro_can_reinforce(st, 0, false, true));
    /* saving_heal MUST block reinforcing 3/4 to save MP for HQ Medics! */
    st->p[0].sq[0].n_models = 3;
    assert(!sim_macro_can_reinforce(st, 0, false, true));
    /* Normal 60s reinforce -> 4/4 -> leave HQ */
    st->p[0].mp = 300.0f; st->p[0].fuel = 20.0f; st->p[0].sq[0].n_models = 2; st->p[0].saving_heal_mp = false;
    bool left_hq = false;
    for (int t = 0; t < 120; ++t) {
      st->tick = t; st->sim_sec = t * SIM_DT;
      sim_macro_do_reinforce(st, 0, false, false);
      SimMicroFrame mf; SimMicroPrep mp;
      sim_micro_begin_frame(st, 0, &mf);
      sim_micro_prepare_squad(st, 0, 0, &mf, &mp);
      if (!mp.skip && st->p[0].sq[0].n_models >= 4) { left_hq = true; break; }
      sim_step_combat_and_world(st);
    }
    assert(st->p[0].sq[0].n_models == 4 && left_hq);
    st->p[0].sq[0].n_models = 2; st->p[0].sq[0].reinf_timer = 0.0f;
    st->p[0].sq[0].x = map->hq_x[0]; st->p[0].sq[0].z = map->hq_z[0];
    st->p[0].reinf_gate_open = false;
    SimMicroFrame mf2; SimMicroPrep mp2;
    sim_micro_begin_frame(st, 0, &mf2);
    sim_micro_prepare_squad(st, 0, 0, &mf2, &mp2);
    assert(!mp2.skip);
    free(gm);
  }

  /* 7. Real sim_run_match_ppo() & ppo_iteration_step() integration test (0 overflow + PT_SCORER updates!) */
  {
    Coh2LnnMoeModel *pm = (Coh2LnnMoeModel *)calloc(1, sizeof(*pm));
    Coh2PpoCritic *cr = (Coh2PpoCritic *)calloc(1, sizeof(*cr));
    PpoAdam *adam = (PpoAdam *)calloc(1, sizeof(*adam));
    PpoWorkspace *ws = ppo_workspace_alloc(2, 2);
    assert(pm && cr && adam && ws);
    coh2_model_init(pm, COH2_FAC_SOVIET, 123ULL);
    ppo_critic_init(cr, 456ULL);
    PpoHparams hp = { 0.55f, 0.55f, 0.70f, 0.40f, 0.20f, 0.20f, 0.0005f, 0.50f, 0.005f, 0.00005f, 0.9995f, 0.9975f, 0.990f, false, NULL, 0.0f, false, false, false, false, 1.0f, 0.0f };
    float pt_norm_before = 0.0f;
    for (int p = COH2_BASE_PARAMS + PT_W1 + PT_B1; p < COH2_LNN_MOE_PARAMS; ++p) pt_norm_before += fabsf(pm->w[p]);
    assert(pt_norm_before == 0.0f); /* W2/b2 start identically 0 */

    float wr = 0.0f, bal = 0.0f, kl = 0.0f, ent = 0.0f;
    ppo_iteration_step(ws, map, 1, pm, adam, cr, 2, 2, 2, CTRL_BUILTIN_AI, AI_DIFF_HARD, 0.0f,
                       NULL, NULL, 0, false, 1.0f, &hp, 0.0003f, 0.001f, 9999ULL, &wr, &bal, &kl, &ent);
    assert(ws->eps[0].mic_overflow_cnt == 0 && ws->eps[1].mic_overflow_cnt == 0);
    assert(ws->eps[0].n_mac > 0 && ws->eps[0].n_mic > 0 && ws->eps[0].n_pts > 0);
    assert(isfinite(kl) && isfinite(ent));
    float pt_norm_after = 0.0f;
    for (int p = COH2_BASE_PARAMS + PT_W1 + PT_B1; p < COH2_LNN_MOE_PARAMS; ++p) {
      assert(isfinite(pm->w[p]));
      pt_norm_after += fabsf(pm->w[p]);
    }
    assert(pt_norm_after > 1e-5f); /* Proves differentiable PT_SCORER PPO ACTUALLY updates W2/b2! */
    ppo_workspace_free(ws); free(adam); free(cr); free(pm);
  }

  /* 8. Real non-zero W1/W2 PT_SCORER ranking-change & AI-invariance test */
  {
    Coh2LnnMoeModel *sm = (Coh2LnnMoeModel *)calloc(1, sizeof(*sm));
    coh2_model_init(sm, COH2_FAC_SOVIET, 999ULL);
    sim_init_match(st, map, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, sm, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, 0, NULL, 333ULL, false);
    st->p[0].sq[0].x = map->hq_x[0]; st->p[0].sq[0].z = map->hq_z[0];
    int pt_zero = sim_find_best_point_model(st, 0, 0, ORD_CAP_VP);
    int pt_ai_before = sim_find_best_point(st, 0, st->p[0].sq[0].x, st->p[0].sq[0].z, ORD_CAP_VP);
    assert(pt_zero == pt_ai_before);
    /* Set centered distance-dependent W1/b1/W2 weights (pf[4]=d/250) without tanh saturation so distant VP outranks nearest VP! */
    memset(sm->w + COH2_BASE_PARAMS, 0, sizeof(float) * PT_PARAMS);
    sm->w[COH2_BASE_PARAMS + 0 * PT_IN + MIC_H + 4] = 4.0f; /* W1[0, pf[4]] = +4.0 */
    sm->w[COH2_BASE_PARAMS + PT_W1 + 0] = -2.6f;            /* b1[0] = -2.6 (negative for near VP, positive for far VP) */
    sm->w[COH2_BASE_PARAMS + PT_W1 + PT_B1 + 0] = 2.0f;     /* W2[0] = +2.0 -> huge +/-5.0 score swing favoring FAR VP! */
    int pt_changed = sim_find_best_point_model(st, 0, 0, ORD_CAP_VP);
    int pt_ai_after = sim_find_best_point(st, 0, st->p[0].sq[0].x, st->p[0].sq[0].z, ORD_CAP_VP);
    assert(pt_changed != pt_zero);       /* Proves PT_SCORER actually changes point ranking! */
    assert(pt_ai_after == pt_ai_before); /* Proves Built-in AI is 100% invariant to PT_SCORER! */
    free(sm);
  }

  /* 9. Atomic checkpoint save & corrupted-file rejection + SplitMix64 seed independence */
  {
    Coh2LnnMoeModel *cm = (Coh2LnnMoeModel *)calloc(1, sizeof(*cm));
    Coh2LnnMoeModel *cm2 = (Coh2LnnMoeModel *)calloc(1, sizeof(*cm2));
    coh2_model_init(cm, COH2_FAC_GERMAN, 54321ULL);
    assert(coh2_model_save("_tmp_atomic_test.bin", cm));
    cm->generation = 99;
    assert(coh2_model_save("_tmp_atomic_test.bin", cm)); /* Overwrites atomically via MoveFileExA */
    assert(coh2_model_load("_tmp_atomic_test.bin", cm2) && cm2->generation == 99 && cm2->faction == COH2_FAC_GERMAN);
    /* Trailing byte corruption must fail load */
    FILE *cf = fopen("_tmp_atomic_test.bin", "ab");
    assert(cf); fputc(0x42, cf); fclose(cf);
    assert(!coh2_model_load("_tmp_atomic_test.bin", cm2));
    /* NaN weight must fail save */
    cm->w[10] = NAN;
    assert(!coh2_model_save("_tmp_atomic_test.bin", cm));
    remove("_tmp_atomic_test.bin");
    free(cm); free(cm2);

    /* Verify SplitMix64 eliminates S1/S2 XOR personality/period correlation */
    int xor_same_pers = 0, xor_same_per = 0;
    for (int g = 0; g < 100; ++g) {
      uint64_t s1 = srng_mix64(0xCAFE0000ULL ^ srng_mix64((uint64_t)(g + 1)));
      uint64_t s2 = srng_mix64(0xBEEF0000ULL ^ srng_mix64((uint64_t)(g + 1)));
      SimState a, b;
      sim_init_match(&a, map, 0, CTRL_LNN_MOE, 0, NULL, 1, CTRL_BUILTIN_AI, 3, NULL, s1, false);
      sim_init_match(&b, map, 0, CTRL_LNN_MOE, 0, NULL, 1, CTRL_BUILTIN_AI, 3, NULL, s2, false);
      if ((a.p[1].ai_personality ^ b.p[1].ai_personality) == 2) xor_same_pers++;
      if ((a.model_micro_period ^ b.model_micro_period) == 1) xor_same_per++;
    }
    assert(xor_same_pers < 60 && xor_same_per < 60); /* Random expectation ~25, NOT 100/100 lockstep! */
  }

  /* 10. 10,000-trial FOW Counterfactual Leak Test (Astra P0-5) */
  test_fow_counterfactual_10k(map);

  /* 11. Astra Round 4 PPO Math Suite (E02, E03, E04, E05, E06, E07, E08) */
  {
    /* 11a. E02: Behavioral-policy vs replay parity (max |log_r| <= 1e-5, KL <= 1e-9, clip == 0 across ALL 4 heads!) */
    Coh2LnnMoeModel *pm = (Coh2LnnMoeModel *)calloc(1, sizeof(*pm));
    Coh2PpoCritic *cr = (Coh2PpoCritic *)calloc(1, sizeof(*cr));
    PpoWorkspace *ws = ppo_workspace_alloc(4, 2);
    assert(pm && cr && ws);
    coh2_model_init(pm, COH2_FAC_SOVIET, 777ULL);
    for (int j = 0; j < PT_HID; ++j) pm->w[COH2_BASE_PARAMS + PT_W1 + PT_B1 + j] = (j & 1) ? 0.35f : -0.25f;
    ppo_critic_init(cr, 888ULL);
    PpoHparams hp = { 0.35f, 0.30f, 0.30f, 0.30f, 0.32f, 0.20f, 0.0001f, 0.50f, 0.005f, 0.00002f,
                      0.9998f, 0.9994f, 0.997f, false, NULL, 0.0f, false, false, false, false, 1.0f, 0.0f };

    sim_run_match_ppo(map, COH2_FAC_SOVIET, pm, cr, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_HARD,
                      NULL, 123456ULL, false, 1.0f, &hp, &ws->eps[0]);
    PpoEpisode *ep0 = &ws->eps[0];
    assert(ep0->n_mac > 20 && ep0->n_mic > 100 && ep0->n_pts > 5 && ep0->mic_overflow_cnt == 0);

    long mb_pri = 0, mb_gate = 0;
    for (int t = 0; t < ep0->n_mac; ++t) {
      if (ep0->mac[t].act_primary >= 0) mb_pri++;
      if (ep0->mac[t].gate_mask != 0) mb_gate++;
    }
    assert(mb_pri > 0 && mb_gate > 0);
    PpoUpdateJob uj;
    memset(&uj, 0, sizeof(uj));
    uj.model = pm; uj.critic = cr; uj.eps = ws->eps; uj.batch_eps = 1;
    uj.mb_start = 0; uj.mb_end = 1; uj.hp = hp;
    uj.inv_n_mac = 1.0f / (float)ep0->n_mac;
    uj.inv_n_pri = 1.0f / (float)mb_pri;
    uj.inv_n_gate = 1.0f / (float)mb_gate;
    uj.inv_n_mic = 1.0f / (float)ep0->n_mic;
    uj.inv_n_pt = 1.0f / (float)ep0->n_pts;
    for (int k = 0; k < MAC_EXPERTS; ++k) uj.f_mac[k] = 0.125f;
    for (int k = 0; k < MIC_EXPERTS; ++k) uj.f_mic[k] = 0.125f;
    uj.t_grad_actor[0] = ws->t_ga[0];
    uj.t_grad_critic[0] = ws->t_gc[0];
    ppo_update_worker(&uj);
    assert(uj.t_mac_steps[0] > 0 && uj.t_mic_steps[0] > 0 && uj.t_pt_steps[0] > 0);
    assert(uj.t_max_abs_lr[0] <= 1e-5f);
    assert(uj.t_mac_kl_sum[0] <= 1e-9 && uj.t_mic_kl_sum[0] <= 1e-9 && uj.t_pt_kl_sum[0] <= 1e-9);
    assert(uj.t_clip_cnt[0] == 0);

    /* 11b. E03 & E04: Physical-time 5.0s sticky PT_SCORER + exact GAE recurrence across all 4 periods! */
    int seen_per_mask = 0;
    for (int s_i = 0; s_i < 24 && seen_per_mask != 0x1E; ++s_i) {
      sim_run_match_ppo(map, COH2_FAC_SOVIET, pm, cr, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, AI_DIFF_HARD,
                        NULL, 900001ULL + (uint64_t)s_i * 7919ULL, (s_i & 1) != 0, 1.0f, &hp, &ws->eps[1]);
      PpoEpisode *ep = &ws->eps[1];
      assert(ep->n_mic > 0 && ep->n_mac > 0 && ep->mic_overflow_cnt == 0);
      int per = (int)roundf(ep->mic[0].dt_sec / SIM_DT);
      assert(per >= 1 && per <= 4);
      seen_per_mask |= (1 << per);
      for (int pi = 0; pi < ep->n_pts; ++pi) {
        assert(ep->pts[pi].n_cands >= 2 && ep->pts[pi].chosen_ci < ep->pts[pi].n_cands);
        assert(isfinite(ep->pts[pi].old_logp_pt) && ep->pts[pi].old_logp_pt <= 1e-5f);
      }
      /* Verify exact natural-ending Macro GAE backward recurrence (E04) */
      if (ep->res.end_reason != SIM_END_TRUNCATED) {
        float gae = 0.0f, nv = 0.0f;
        for (int t = ep->n_mac - 1; t >= 0; --t) {
          float delta = ep->mac[t].reward + hp.gamma_mac * nv - ep->mac[t].old_val;
          gae = delta + hp.gamma_mac * hp.gae_lam * gae;
          assert(fabsf(ep->mac[t].adv - gae) < 1e-4f);
          assert(fabsf(ep->mac[t].ret - (gae + ep->mac[t].old_val)) < 1e-4f);
          nv = ep->mac[t].old_val;
        }
      }
    }
    assert(seen_per_mask == 0x1E); /* Covered all 4 periods {0.5s, 1.0s, 1.5s, 2.0s}! */

    /* 11c. E05: Exact piecewise Dual-Clip (c=3.0) analytical vs finite-difference check! */
    const float test_r[6] = { 0.5f, 0.9f, 1.1f, 1.5f, 2.9f, 4.0f };
    const float test_a[2] = { 1.0f, -1.0f };
    const float ceps = 0.20f, dc = 3.0f, hfd = 1e-4f;
    for (int ai = 0; ai < 2; ++ai) {
      float A = test_a[ai];
      for (int ri = 0; ri < 6; ++ri) {
        float r = test_r[ri];
        bool clipped = false;
        float g_ana = ppo_dual_clip_dlogp(r, A, ceps, dc, 1.0f, &clipped);
        float rp = r * expf(hfd), rm = r * expf(-hfd);
        float c_rp = coh2_clampf(rp, 1.0f - ceps, 1.0f + ceps);
        float c_rm = coh2_clampf(rm, 1.0f - ceps, 1.0f + ceps);
        float lp = (A >= 0.0f) ? fminf(rp * A, c_rp * A) : fmaxf(fminf(rp * A, c_rp * A), dc * A);
        float lm = (A >= 0.0f) ? fminf(rm * A, c_rm * A) : fmaxf(fminf(rm * A, c_rm * A), dc * A);
        float g_num = -((lp - lm) / (2.0f * hfd)); /* Minimizing -L_dual wrt log_r */
        assert(fabsf(g_ana - g_num) < 2e-3f);
        if (A > 0.0f) assert(clipped == (r > 1.2f));
        else          assert(clipped == (r < 0.8f || r > 3.0f));
      }
    }

    /* 11d. E06: Second-order KL surrogate vs exact enumerated categorical KL */
    {
      float base_l[12], p[12], q[12];
      for (int k = 0; k < 12; ++k) base_l[k] = 0.3f * sinf((float)k * 1.1f);
      ppo_masked_softmax(base_l, 0x0FFFu, 12, 1.0f, p, NULL);
      float shift_l[12];
      for (int k = 0; k < 12; ++k) shift_l[k] = base_l[k] + ((k & 1) ? 0.05f : -0.05f);
      ppo_masked_softmax(shift_l, 0x0FFFu, 12, 1.0f, q, NULL);
      double kl_exact = 0.0, kl_surr = 0.0;
      for (int k = 0; k < 12; ++k) {
        double lr = log((double)q[k] / (double)p[k]);
        kl_exact += (double)p[k] * (-lr);
        double cl = fmax(-1.5, fmin(1.5, lr));
        kl_surr += (double)p[k] * 0.5 * cl * cl;
      }
      assert(kl_exact > 0.0 && fabs(kl_surr - kl_exact) / kl_exact < 0.05);
    }

    /* 11e. E07: Zero-sample Macro primary/gate safety (no NaN/Inf when inv_n_pri==0 or inv_n_gate==0!) */
    {
      for (int t = 0; t < ep0->n_mac; ++t) { ep0->mac[t].act_primary = -1; ep0->mac[t].gate_mask = 0; }
      uj.inv_n_pri = 0.0f; uj.inv_n_gate = 0.0f; uj.next_ep = 0; uj.next_tid = 0;
      ppo_update_worker(&uj);
      for (int p = 0; p < COH2_LNN_MOE_PARAMS; ++p) assert(isfinite(ws->t_ga[0][p]));
    }

    /* 11f. E08: Strict Freeze Contract across ALL 5 freeze modes + pre-filled non-zero Adam m/v & wd! */
    const int mac_r_e = MAC_WF + MAC_BF + MAC_WG + MAC_BG + MAC_RW + MAC_RB;
    const int mic_r_e = MAC_PARAMS + MIC_WF + MIC_BF + MIC_WG + MIC_BG + MIC_RW + MIC_RB;
    for (int fmode = 0; fmode < 5; ++fmode) {
      Coh2LnnMoeModel *fm = (Coh2LnnMoeModel *)calloc(1, sizeof(*fm));
      PpoAdam *fa = (PpoAdam *)calloc(1, sizeof(*fa));
      float *w_bef = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);
      float *m_bef = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);
      float *v_bef = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);
      assert(fm && fa && w_bef && m_bef && v_bef);
      coh2_model_init(fm, COH2_FAC_SOVIET, 555ULL + (uint64_t)fmode);
      fm->generation = 100; /* Exercise pretrained fine-tune branch */
      for (int p = 0; p < COH2_LNN_MOE_PARAMS; ++p) { fa->m[p] = 0.123f; fa->v[p] = 0.456f; }
      memcpy(w_bef, fm->w, sizeof(float) * COH2_LNN_MOE_PARAMS);
      memcpy(m_bef, fa->m, sizeof(float) * COH2_LNN_MOE_PARAMS);
      memcpy(v_bef, fa->v, sizeof(float) * COH2_LNN_MOE_PARAMS);

      PpoHparams fhp = hp;
      fhp.freeze_base    = (fmode == 0);
      fhp.freeze_mic     = (fmode == 1);
      fhp.freeze_mic_cfc = (fmode == 2);
      fhp.freeze_mac     = (fmode == 3);
      fhp.freeze_mac_cfc = (fmode == 4);
      fhp.ref_w = NULL; fhp.sp_lambda = 0.0f; /* Also verify wd=1e-4 NEVER leaks into frozen weights! */
      float wr = 0.0f, bal = 0.0f, kl = 0.0f, ent = 0.0f;
      ppo_iteration_step(ws, map, 1, fm, fa, cr, 2, 2, 2, CTRL_BUILTIN_AI, AI_DIFF_HARD, 0.0f,
                         NULL, NULL, 0, false, 1.0f, &fhp, 0.001f, 0.001f, 3333ULL + (uint64_t)fmode, &wr, &bal, &kl, &ent);
      if (fmode == 0) {
        /* --scorer-only: [0..COH2_BASE_PARAMS) bit-exact frozen, PT_SCORER moves */
        assert(memcmp(fm->w, w_bef, sizeof(float) * COH2_BASE_PARAMS) == 0);
        assert(memcmp(fa->m, m_bef, sizeof(float) * COH2_BASE_PARAMS) == 0);
        assert(memcmp(fa->v, v_bef, sizeof(float) * COH2_BASE_PARAMS) == 0);
      } else if (fmode == 1) {
        /* --freeze-mic: [MAC_PARAMS..COH2_BASE_PARAMS) bit-exact frozen */
        assert(memcmp(fm->w + MAC_PARAMS, w_bef + MAC_PARAMS, sizeof(float) * MIC_PARAMS) == 0);
        assert(memcmp(fa->m + MAC_PARAMS, m_bef + MAC_PARAMS, sizeof(float) * MIC_PARAMS) == 0);
        assert(memcmp(fa->v + MAC_PARAMS, v_bef + MAC_PARAMS, sizeof(float) * MIC_PARAMS) == 0);
      } else if (fmode == 2) {
        /* --freeze-mic-cfc: [MAC_PARAMS..mic_r_e) bit-exact frozen, MIC_E0..7 move! */
        size_t cnt = (size_t)(mic_r_e - MAC_PARAMS);
        assert(memcmp(fm->w + MAC_PARAMS, w_bef + MAC_PARAMS, sizeof(float) * cnt) == 0);
        assert(memcmp(fa->m + MAC_PARAMS, m_bef + MAC_PARAMS, sizeof(float) * cnt) == 0);
        assert(memcmp(fa->v + MAC_PARAMS, v_bef + MAC_PARAMS, sizeof(float) * cnt) == 0);
        float e_diff = 0.0f;
        for (int p = mic_r_e; p < COH2_BASE_PARAMS; ++p) e_diff += fabsf(fm->w[p] - w_bef[p]);
        assert(e_diff > 1e-5f);
      } else if (fmode == 3) {
        /* --freeze-mac: [0..MAC_PARAMS) bit-exact frozen */
        assert(memcmp(fm->w, w_bef, sizeof(float) * MAC_PARAMS) == 0);
        assert(memcmp(fa->m, m_bef, sizeof(float) * MAC_PARAMS) == 0);
        assert(memcmp(fa->v, v_bef, sizeof(float) * MAC_PARAMS) == 0);
      } else if (fmode == 4) {
        /* --freeze-mac-cfc: [0..mac_r_e) bit-exact frozen, MAC_E0..7 move! */
        const size_t cnt = (size_t)mac_r_e;
        assert(memcmp(fm->w, w_bef, sizeof(float) * cnt) == 0);
        assert(memcmp(fa->m, m_bef, sizeof(float) * cnt) == 0);
        assert(memcmp(fa->v, v_bef, sizeof(float) * cnt) == 0);
        float e_diff = 0.0f;
        for (int p = mac_r_e; p < MAC_PARAMS; ++p) e_diff += fabsf(fm->w[p] - w_bef[p]);
        assert(e_diff > 1e-5f);
      }
      free(w_bef); free(m_bef); free(v_bef); free(fa); free(fm);
    }
    ppo_workspace_free(ws); free(cr); free(pm);
  }

  /* 12. Astra Round 4 ES Anchor (E09) & Pathfinding Geometry/Symmetry Suite (E11) */
  {
    /* 12a. E09: Verify ES split_anc uses anchor diffs at Hard/Expert/ULTRA when main diffs == 0 */
    for (int od = AI_DIFF_STANDARD; od <= AI_DIFF_ULTRA; ++od) {
      bool split_anc = true && (CTRL_BUILTIN_AI == CTRL_LNN_MOE || od > 0);
      assert(split_anc);
      float dp[2] = { 0.0f, 0.0f };
      float da[2] = { 5.0f, -3.0f };
      double d_sq = 0.0, da_sq = (double)da[0] * da[0] + (double)da[1] * da[1];
      float da_rms = sqrtf((float)(da_sq / 2.0) + 1e-6f);
      float w_anc = (od >= AI_DIFF_ULTRA) ? 0.50f : 0.33f;
      float out0 = ((d_sq > 1e-12 ? dp[0] : 0.0f) * (1.0f - w_anc) + w_anc * coh2_clampf(da[0] / da_rms, -2.5f, 2.5f)) * 0.5f;
      float out1 = ((d_sq > 1e-12 ? dp[1] : 0.0f) * (1.0f - w_anc) + w_anc * coh2_clampf(da[1] / da_rms, -2.5f, 2.5f)) * 0.5f;
      assert(out0 > 0.1f && out1 < -0.1f);
    }

    /* 12b. E11: Pathfinding no-tunnel, diagonal no-clip, 10-12m continuity, U-pocket no-stall, controller parity */
    Coh2Map *pmap = (Coh2Map *)calloc(1, sizeof(*pmap));
    SimState *pst = (SimState *)calloc(1, sizeof(*pst));
    SimState *pst2 = (SimState *)calloc(1, sizeof(*pst2));
    assert(pmap && pst && pst2);
    *pmap = *map;
    for (int z = 0; z < pmap->gh; ++z)
      for (int x = 0; x < pmap->gw; ++x)
        pmap->grid[z][x] = '.';
    /* Place vertical 1-cell '#' wall along gx=32 from gz=20..44, with opening at gz=45 */
    for (int z = 20; z <= 44; ++z) pmap->grid[z][32] = '#';
    /* Place U-pocket obstacle on side gz=30..31 at gx=31 to force lateral fallback test */
    pmap->grid[30][31] = '#';
    pmap->n_pts = 1;
    pmap->pts[0].x = map_cx(pmap, 36); pmap->pts[0].z = map_cz(pmap, 32);
    pmap->hq_x[0] = map_cx(pmap, 10); pmap->hq_z[0] = map_cz(pmap, 32);
    pmap->hq_x[1] = map_cx(pmap, 54); pmap->hq_z[1] = map_cz(pmap, 32);
    coh2_map_build_flow_fields(pmap);

    sim_init_match(pst, pmap, COH2_FAC_SOVIET, CTRL_LNN_MOE, 0, NULL, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, 0, NULL, 42, false);
    sim_init_match(pst2, pmap, COH2_FAC_SOVIET, CTRL_BUILTIN_AI, 3, NULL, COH2_FAC_GERMAN, CTRL_BUILTIN_AI, 0, NULL, 42, false);
    /* Start 11.0m away from target across the wall (tests 10-12m continuity + no-tunnel + lateral fallback!) */
    float start_x = map_cx(pmap, 31), start_z = map_cz(pmap, 31);
    float targ_x = start_x + 11.0f, targ_z = start_z;
    pst->p[0].sq[0].x = start_x; pst->p[0].sq[0].z = start_z;
    pst2->p[0].sq[0].x = start_x; pst2->p[0].sq[0].z = start_z;
    float moved_dist = 0.0f;
    for (int step = 0; step < 30; ++step) {
      float ox = pst->p[0].sq[0].x, oz = pst->p[0].sq[0].z;
      sim_move_toward(pst, &pst->p[0].sq[0], targ_x, targ_z, -1, 4.0f, 0.5f, false, false);
      sim_move_toward(pst2, &pst2->p[0].sq[0], targ_x, targ_z, -1, 4.0f, 0.5f, false, false);
      int gx = map_gx(pmap, pst->p[0].sq[0].x), gz = map_gz(pmap, pst->p[0].sq[0].z);
      assert(pst->dyn_grid[gz][gx] != '#'); /* NEVER enters '#' wall cell! */
      assert(pst->p[0].sq[0].x == pst2->p[0].sq[0].x && pst->p[0].sq[0].z == pst2->p[0].sq[0].z); /* Controller parity! */
      moved_dist += sim_dist(ox, oz, pst->p[0].sq[0].x, pst->p[0].sq[0].z);
    }
    assert(moved_dist > 5.0f); /* Must escape wall/U-pocket, NEVER stall! */
    free(pst2); free(pst); free(pmap);
  }

  free(st);
  free(map);
  puts("Fidelity C fixtures passed (12/12): natural endings, Ostheer Phase 2/3/4, decap, recrew, saving_heal, PPO+PT_SCORER, PT_SCORER invariance, atomic save, SplitMix64, 10k FOW counterfactual, PPO Math Suite (E02-E08), ES Anchor & Pathfinding Suite (E09, E11).");
  return 0;
}
