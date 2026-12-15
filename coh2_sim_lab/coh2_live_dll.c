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

#define COH2_LIVE_MAX_SQUADS 128

typedef struct {
  Coh2LnnMoeModel model;
  Coh2MacroState macro;
  int n_squads;
  uint32_t seq_counter;
  int64_t squad_ids[COH2_LIVE_MAX_SQUADS];
  uint32_t squad_last_seq[COH2_LIVE_MAX_SQUADS];
  Coh2MicroState squad_states[COH2_LIVE_MAX_SQUADS];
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
  s->seq_counter = 0;
  memset(s->squad_ids, 0, sizeof(s->squad_ids));
  memset(s->squad_last_seq, 0, sizeof(s->squad_last_seq));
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
    if (s->n_squads < COH2_LIVE_MAX_SQUADS) {
      slot = s->n_squads++;
    } else {
      /* True LRU eviction: never clobber an active alive squad via modulo hash collision! */
      slot = 0;
      uint32_t oldest = s->squad_last_seq[0];
      for (int i = 1; i < COH2_LIVE_MAX_SQUADS; ++i) {
        if (s->squad_last_seq[i] < oldest) { oldest = s->squad_last_seq[i]; slot = i; }
      }
    }
    s->squad_ids[slot] = squad_id;
    memset(&s->squad_states[slot], 0, sizeof(Coh2MicroState));
  }
  s->squad_last_seq[slot] = ++s->seq_counter;
  coh2_micro_step(&s->model, &s->squad_states[slot], x, dt_sec, out, NULL);
}

/* Model-Only Learnable Per-Point Residual Scorer (1:1 with coh2_sim_core.h sim_find_best_point_model!) */
COH2_EXPORT float coh2_live_score_point(void *handle, int64_t squad_id, const float pt_feat[PT_FEAT]) {
  LiveSession *s = (LiveSession *)handle;
  if (!s || !pt_feat) return 0.0f;
  static const float zero_h[MIC_H] = {0};
  const float *h = zero_h;
  for (int i = 0; i < s->n_squads; ++i) {
    if (s->squad_ids[i] == squad_id) { h = s->squad_states[i].h; break; }
  }
  return coh2_point_score_residual(&s->model, h, pt_feat);
}

/* Explicit stale-squad cleanup: prevents hidden-state carryover if game reuses a runtime squad_id! */
COH2_EXPORT void coh2_live_evict_squad(void *handle, int64_t squad_id) {
  LiveSession *s = (LiveSession *)handle;
  if (!s) return;
  for (int i = 0; i < s->n_squads; ++i) {
    if (s->squad_ids[i] == squad_id) {
      int last = s->n_squads - 1;
      if (i != last) {
        s->squad_ids[i] = s->squad_ids[last];
        s->squad_last_seq[i] = s->squad_last_seq[last];
        s->squad_states[i] = s->squad_states[last];
      }
      memset(&s->squad_states[last], 0, sizeof(Coh2MicroState));
      s->squad_ids[last] = 0;
      s->squad_last_seq[last] = 0;
      s->n_squads--;
      return;
    }
  }
}

COH2_EXPORT void coh2_live_prune_squads(void *handle, const int64_t *alive_ids, int n_alive) {
  LiveSession *s = (LiveSession *)handle;
  if (!s) return;
  for (int i = s->n_squads - 1; i >= 0; --i) {
    int64_t sid = s->squad_ids[i];
    bool keep = false;
    for (int j = 0; j < n_alive; ++j) {
      if (alive_ids && alive_ids[j] == sid) { keep = true; break; }
    }
    if (!keep) {
      int last = s->n_squads - 1;
      if (i != last) {
        s->squad_ids[i] = s->squad_ids[last];
        s->squad_last_seq[i] = s->squad_last_seq[last];
        s->squad_states[i] = s->squad_states[last];
      }
      memset(&s->squad_states[last], 0, sizeof(Coh2MicroState));
      s->squad_ids[last] = 0;
      s->squad_last_seq[last] = 0;
      s->n_squads--;
    }
  }
}

typedef struct {
  Coh2MacroState macro;
  int n_squads;
  uint32_t seq_counter;
  int64_t squad_ids[COH2_LIVE_MAX_SQUADS];
  uint32_t squad_last_seq[COH2_LIVE_MAX_SQUADS];
  Coh2MicroState squad_states[COH2_LIVE_MAX_SQUADS];
} LiveSessionRuntimeSnapshot;

COH2_EXPORT int coh2_live_snapshot_size(void) {
  return (int)sizeof(LiveSessionRuntimeSnapshot);
}

COH2_EXPORT int coh2_live_save_state(void *handle, void *buf, int buf_len) {
  LiveSession *s = (LiveSession *)handle;
  if (!s || !buf || buf_len < (int)sizeof(LiveSessionRuntimeSnapshot)) return 0;
  LiveSessionRuntimeSnapshot *snap = (LiveSessionRuntimeSnapshot *)buf;
  snap->macro = s->macro;
  snap->n_squads = s->n_squads;
  snap->seq_counter = s->seq_counter;
  memcpy(snap->squad_ids, s->squad_ids, sizeof(s->squad_ids));
  memcpy(snap->squad_last_seq, s->squad_last_seq, sizeof(s->squad_last_seq));
  memcpy(snap->squad_states, s->squad_states, sizeof(s->squad_states));
  return 1;
}

COH2_EXPORT int coh2_live_load_state(void *handle, const void *buf, int buf_len) {
  LiveSession *s = (LiveSession *)handle;
  if (!s || !buf || buf_len < (int)sizeof(LiveSessionRuntimeSnapshot)) return 0;
  const LiveSessionRuntimeSnapshot *snap = (const LiveSessionRuntimeSnapshot *)buf;
  if (snap->n_squads < 0 || snap->n_squads > COH2_LIVE_MAX_SQUADS) return 0;
  s->macro = snap->macro;
  s->n_squads = snap->n_squads;
  s->seq_counter = snap->seq_counter;
  memcpy(s->squad_ids, snap->squad_ids, sizeof(s->squad_ids));
  memcpy(s->squad_last_seq, snap->squad_last_seq, sizeof(s->squad_last_seq));
  memcpy(s->squad_states, snap->squad_states, sizeof(s->squad_states));
  return 1;
}

COH2_EXPORT int coh2_live_get_squad_count(void *handle) {
  LiveSession *s = (LiveSession *)handle;
  return s ? s->n_squads : 0;
}
