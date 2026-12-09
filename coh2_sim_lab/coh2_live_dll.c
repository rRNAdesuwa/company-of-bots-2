/*
   CoH2 LNN-MoE Live Inference Shared Library (coh2_live_dll.c)
   ------------------------------------------------------------
   Exports the EXACT SAME C11 CfC LNN-MoE core (`coh2_lnn_moe.h`) as a tiny Windows DLL
   so Python (`live_play.py`) can load our CPU-trained Soviet & Ostheer `.bin` checkpoints
   directly into a live RelicCoH2.exe match with ~15 us inference latency!
*/
#include "coh2_lnn_moe.h"

#ifdef _WIN32
#define COH2_EXPORT __declspec(dllexport)
#else
#define COH2_EXPORT
#endif

typedef struct {
  Coh2LnnMoeModel model;
  Coh2MacroState macro;
  int n_squads;
  int64_t squad_ids[64];
  Coh2MicroState squad_states[64];
} LiveSession;

COH2_EXPORT void *coh2_live_create(const char *ckpt_path) {
  LiveSession *s = (LiveSession *)calloc(1, sizeof(LiveSession));
  if (!s) return NULL;
  if (!coh2_model_load(ckpt_path, &s->model)) {
    free(s);
    return NULL;
  }
  return s;
}

COH2_EXPORT void coh2_live_destroy(void *handle) {
  if (handle) free(handle);
}

COH2_EXPORT void coh2_live_reset(void *handle) {
  LiveSession *s = (LiveSession *)handle;
  if (!s) return;
  memset(&s->macro, 0, sizeof(s->macro));
  s->n_squads = 0;
  memset(s->squad_ids, 0, sizeof(s->squad_ids));
  memset(s->squad_states, 0, sizeof(s->squad_states));
}

COH2_EXPORT int coh2_live_info(void *handle, int *faction, int *gen, int *stage, float *best_wr) {
  LiveSession *s = (LiveSession *)handle;
  if (!s || !s->model.loaded) return 0;
  if (faction) *faction = s->model.faction;
  if (gen) *gen = s->model.generation;
  if (stage) *stage = s->model.stage;
  if (best_wr) *best_wr = s->model.best_vs_expert_wr;
  return 1;
}

COH2_EXPORT void coh2_live_macro(void *handle, const float x[MAC_IN], float dt_sec, float out[MAC_OUT]) {
  LiveSession *s = (LiveSession *)handle;
  if (!s) return;
  coh2_macro_step(&s->model, &s->macro, x, dt_sec, out, NULL);
}

COH2_EXPORT void coh2_live_micro(void *handle, int64_t squad_id, const float x[MIC_IN],
                                 float dt_sec, float out[MIC_OUT]) {
  LiveSession *s = (LiveSession *)handle;
  if (!s) return;
  int slot = -1;
  for (int i = 0; i < s->n_squads; ++i) {
    if (s->squad_ids[i] == squad_id) { slot = i; break; }
  }
  if (slot < 0) {
    slot = (s->n_squads < 64) ? s->n_squads++ : (int)((uint64_t)squad_id % 64ULL);
    s->squad_ids[slot] = squad_id;
    memset(&s->squad_states[slot], 0, sizeof(Coh2MicroState));
  }
  coh2_micro_step(&s->model, &s->squad_states[slot], x, dt_sec, out, NULL);
}
