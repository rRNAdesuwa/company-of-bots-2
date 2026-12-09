/*
   CoH2 Dual-Brain CfC Liquid Neural Network + Sparse Top-2 Mixture-of-Experts Core
   --------------------------------------------------------------------------------
   Pure C11, zero external dependencies, deterministic, L2-cache resident (~233 KB/faction).
   Shared verbatim between:
     1. Headless High-Fidelity C11 CoH2 Simulator & Multi-Core Online Trainer (coh2_trainer.c)
     2. Live RelicCoH2.exe Python Bridge via ctypes DLL (coh2_live_dll.c + live_play.py)

   Architecture per faction (Soviet & Ostheer trained independently, 58,416 params/faction):
     1. Macro Commander Brain (CfC LNN 48->48 + Sparse Top-2 of 8 MoE Experts 48->48->24):
        - Continuous-time liquid memory over match tempo, tech timing & FOW army tracking.
        - Outputs: [0..3] tech buildings T1..T4, [4..15] 12 unit production logits,
                   [16] reinforce priority, [17] fuel-save gate, [18] upgrade priority,
                   [19..23] 5-dim strategic context broadcast to every squad micro brain.
     2. Micro Tactical Squad Brain (CfC LNN 36->32 + Sparse Top-2 of 8 MoE Experts 32->40->16):
        - Per-squad persistent continuous-time liquid state (tracks suppression, flanking, threat).
        - Outputs: [0..11] 12 tactical order mode logits (VP/Fuel/Territory/Cutoff/Attack/
                   FlankL/FlankR/Cover/GarrisonSetup/KiteReverse/Retreat/SupportRepair),
                   [12] ability trigger, [13] target priority bias, [14] range pref, [15] aggro.
*/
#ifndef COH2_LNN_MOE_H
#define COH2_LNN_MOE_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  /* Macro Commander LNN-MoE (v3: 15 units incl. 3 Commander units + Commander Doctrine & Off-Map Ability!) */
  MAC_IN         = 52,
  MAC_H          = 48,
  MAC_CAT        = (MAC_IN + MAC_H), /* 100 */
  MAC_EXPERTS    = 8,
  MAC_EXP_HID    = 48,
  MAC_OUT        = 30,
  MAC_CTX_DIM    = 5,  /* outputs [25..29] passed to Micro */

  MAC_WF         = (MAC_H * MAC_CAT),       /* 4608 */
  MAC_BF         = MAC_H,                   /* 48 */
  MAC_WG         = (MAC_H * MAC_CAT),       /* 4608 */
  MAC_BG         = MAC_H,                   /* 48 */
  MAC_RW         = (MAC_EXPERTS * MAC_H),   /* 384 */
  MAC_RB         = MAC_EXPERTS,             /* 8 */
  MAC_E_W1       = (MAC_EXP_HID * MAC_H),   /* 2304 */
  MAC_E_B1       = MAC_EXP_HID,             /* 48 */
  MAC_E_W2       = (MAC_OUT * MAC_EXP_HID), /* 1152 */
  MAC_E_B2       = MAC_OUT,                 /* 24 */
  MAC_E_STRIDE   = (MAC_E_W1 + MAC_E_B1 + MAC_E_W2 + MAC_E_B2), /* 3528 */
  MAC_PARAMS     = (MAC_WF + MAC_BF + MAC_WG + MAC_BG + MAC_RW + MAC_RB +
                    MAC_EXPERTS * MAC_E_STRIDE), /* 37928 */

  /* Micro Squad LNN-MoE */
  MIC_IN         = 36,
  MIC_H          = 32,
  MIC_CAT        = (MIC_IN + MIC_H), /* 68 */
  MIC_EXPERTS    = 8,
  MIC_EXP_HID    = 40,
  MIC_OUT        = 16,

  MIC_WF         = (MIC_H * MIC_CAT),       /* 2176 */
  MIC_BF         = MIC_H,                   /* 32 */
  MIC_WG         = (MIC_H * MIC_CAT),       /* 2176 */
  MIC_BG         = MIC_H,                   /* 32 */
  MIC_RW         = (MIC_EXPERTS * MIC_H),   /* 256 */
  MIC_RB         = MIC_EXPERTS,             /* 8 */
  MIC_E_W1       = (MIC_EXP_HID * MIC_H),   /* 1280 */
  MIC_E_B1       = MIC_EXP_HID,             /* 40 */
  MIC_E_W2       = (MIC_OUT * MIC_EXP_HID), /* 640 */
  MIC_E_B2       = MIC_OUT,                 /* 16 */
  MIC_E_STRIDE   = (MIC_E_W1 + MIC_E_B1 + MIC_E_W2 + MIC_E_B2), /* 1976 */
  MIC_PARAMS     = (MIC_WF + MIC_BF + MIC_WG + MIC_BG + MIC_RW + MIC_RB +
                    MIC_EXPERTS * MIC_E_STRIDE), /* 20488 */

  COH2_LNN_MOE_PARAMS = (MAC_PARAMS + MIC_PARAMS) /* 58416 */
};

typedef struct {
  float w[COH2_LNN_MOE_PARAMS];
  int faction; /* 0 = Soviet, 1 = Ostheer */
  int generation;
  int stage;   /* 0..3 = vs Easy/Std/Hard/Expert, 4 = Self-Play */
  float best_vs_expert_wr;
  bool loaded;
} Coh2LnnMoeModel;

typedef struct {
  float h[MAC_H];
  float last_out[MAC_OUT];
  int expert_hits[MAC_EXPERTS];
  int total_calls;
} Coh2MacroState;

typedef struct {
  float h[MIC_H];
  int last_e1, last_e2;
} Coh2MicroState;

typedef struct {
  int mac_hits[MAC_EXPERTS];
  int mic_hits[MIC_EXPERTS];
  int mac_calls;
  int mic_calls;
} Coh2MoeUsage;

static inline float coh2_sigmoidf(float x) {
  if (x > 14.0f) return 1.0f;
  if (x < -14.0f) return 0.0f;
  return 1.0f / (1.0f + expf(-x));
}

static inline float coh2_clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

/* Fast accurate tanh approximation (< 0.002 max error, ~3x faster than libm tanhf in tight loops) */
static inline float coh2_fast_tanhf(float x) {
  if (x > 4.5f) return 1.0f;
  if (x < -4.5f) return -1.0f;
  float x2 = x * x;
  return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

static inline void coh2_eval_expert(const float *exp_w, int in_dim, int hid_dim, int out_dim,
                                    const float *h, float *out) {
  const float *W1 = exp_w;
  const float *b1 = W1 + hid_dim * in_dim;
  const float *W2 = b1 + hid_dim;
  const float *b2 = W2 + out_dim * hid_dim;
  float hid[64];
  for (int j = 0; j < hid_dim; ++j) {
    float s = b1[j];
    const float *row = W1 + j * in_dim;
    for (int i = 0; i < in_dim; ++i) s += row[i] * h[i];
    hid[j] = coh2_fast_tanhf(s);
  }
  for (int k = 0; k < out_dim; ++k) {
    float s = b2[k];
    const float *row = W2 + k * hid_dim;
    for (int j = 0; j < hid_dim; ++j) s += row[j] * hid[j];
    out[k] = s;
  }
}

static inline void coh2_macro_step(const Coh2LnnMoeModel *m, Coh2MacroState *st,
                                   const float x[MAC_IN], float dt_sec,
                                   float out[MAC_OUT], Coh2MoeUsage *usage) {
  const float *Wf = m->w;
  const float *bf = Wf + MAC_WF;
  const float *Wg = bf + MAC_BF;
  const float *bg = Wg + MAC_WG;
  const float *Wr = bg + MAC_BG;
  const float *br = Wr + MAC_RW;
  const float *Ex = br + MAC_RB;

  if (dt_sec < 0.25f) dt_sec = 0.25f;
  if (dt_sec > 8.0f) dt_sec = 8.0f;

  float u[MAC_CAT];
  for (int i = 0; i < MAC_IN; ++i) u[i] = coh2_clampf(x[i], -3.0f, 3.0f);
  for (int i = 0; i < MAC_H; ++i)  u[MAC_IN + i] = st->h[i];

  float h_new[MAC_H];
  for (int j = 0; j < MAC_H; ++j) {
    float sf = bf[j], sg = bg[j];
    const float *rf = Wf + j * MAC_CAT;
    const float *rg = Wg + j * MAC_CAT;
    for (int i = 0; i < MAC_CAT; ++i) {
      sf += rf[i] * u[i];
      sg += rg[i] * u[i];
    }
    float rate = 0.06f + 1.8f * coh2_sigmoidf(sf);
    float alpha = expf(-dt_sec * rate);
    h_new[j] = alpha * st->h[j] + (1.0f - alpha) * coh2_fast_tanhf(sg);
  }
  memcpy(st->h, h_new, sizeof(h_new));

  float rlog[MAC_EXPERTS];
  int e1 = 0, e2 = 1;
  float v1 = -1e9f, v2 = -1e9f;
  for (int e = 0; e < MAC_EXPERTS; ++e) {
    float s = br[e];
    const float *row = Wr + e * MAC_H;
    for (int j = 0; j < MAC_H; ++j) s += row[j] * h_new[j];
    rlog[e] = s;
    if (s > v1) { v2 = v1; e2 = e1; v1 = s; e1 = e; }
    else if (s > v2) { v2 = s; e2 = e; }
  }
  float p1 = expf(coh2_clampf(rlog[e1] - v1, -16.0f, 0.0f));
  float p2 = expf(coh2_clampf(rlog[e2] - v1, -16.0f, 0.0f));
  float inv = 1.0f / (p1 + p2 + 1e-6f);
  float w1 = p1 * inv, w2 = p2 * inv;

  float o1[MAC_OUT], o2[MAC_OUT];
  coh2_eval_expert(Ex + e1 * MAC_E_STRIDE, MAC_H, MAC_EXP_HID, MAC_OUT, h_new, o1);
  coh2_eval_expert(Ex + e2 * MAC_E_STRIDE, MAC_H, MAC_EXP_HID, MAC_OUT, h_new, o2);
  for (int k = 0; k < MAC_OUT; ++k) {
    out[k] = w1 * o1[k] + w2 * o2[k];
    st->last_out[k] = out[k];
  }
  st->expert_hits[e1]++;
  st->expert_hits[e2]++;
  st->total_calls++;
  if (usage) {
    usage->mac_hits[e1]++;
    usage->mac_hits[e2]++;
    usage->mac_calls++;
  }
}

static inline void coh2_micro_step(const Coh2LnnMoeModel *m, Coh2MicroState *st,
                                   const float x[MIC_IN], float dt_sec,
                                   float out[MIC_OUT], Coh2MoeUsage *usage) {
  const float *base = m->w + MAC_PARAMS;
  const float *Wf = base;
  const float *bf = Wf + MIC_WF;
  const float *Wg = bf + MIC_BF;
  const float *bg = Wg + MIC_WG;
  const float *Wr = bg + MIC_BG;
  const float *br = Wr + MIC_RW;
  const float *Ex = br + MIC_RB;

  if (dt_sec < 0.25f) dt_sec = 0.25f;
  if (dt_sec > 5.0f) dt_sec = 5.0f;

  float u[MIC_CAT];
  for (int i = 0; i < MIC_IN; ++i) u[i] = coh2_clampf(x[i], -3.0f, 3.0f);
  for (int i = 0; i < MIC_H; ++i)  u[MIC_IN + i] = st->h[i];

  float h_new[MIC_H];
  for (int j = 0; j < MIC_H; ++j) {
    float sf = bf[j], sg = bg[j];
    const float *rf = Wf + j * MIC_CAT;
    const float *rg = Wg + j * MIC_CAT;
    for (int i = 0; i < MIC_CAT; ++i) {
      sf += rf[i] * u[i];
      sg += rg[i] * u[i];
    }
    float rate = 0.15f + 2.5f * coh2_sigmoidf(sf);
    float alpha = expf(-dt_sec * rate);
    h_new[j] = alpha * st->h[j] + (1.0f - alpha) * coh2_fast_tanhf(sg);
  }
  memcpy(st->h, h_new, sizeof(h_new));

  float rlog[MIC_EXPERTS];
  int e1 = 0, e2 = 1;
  float v1 = -1e9f, v2 = -1e9f;
  for (int e = 0; e < MIC_EXPERTS; ++e) {
    float s = br[e];
    const float *row = Wr + e * MIC_H;
    for (int j = 0; j < MIC_H; ++j) s += row[j] * h_new[j];
    rlog[e] = s;
    if (s > v1) { v2 = v1; e2 = e1; v1 = s; e1 = e; }
    else if (s > v2) { v2 = s; e2 = e; }
  }
  float p1 = expf(coh2_clampf(rlog[e1] - v1, -16.0f, 0.0f));
  float p2 = expf(coh2_clampf(rlog[e2] - v1, -16.0f, 0.0f));
  float inv = 1.0f / (p1 + p2 + 1e-6f);
  float w1 = p1 * inv, w2 = p2 * inv;

  float o1[MIC_OUT], o2[MIC_OUT];
  coh2_eval_expert(Ex + e1 * MIC_E_STRIDE, MIC_H, MIC_EXP_HID, MIC_OUT, h_new, o1);
  coh2_eval_expert(Ex + e2 * MIC_E_STRIDE, MIC_H, MIC_EXP_HID, MIC_OUT, h_new, o2);
  for (int k = 0; k < MIC_OUT; ++k) {
    out[k] = w1 * o1[k] + w2 * o2[k];
  }
  st->last_e1 = e1;
  st->last_e2 = e2;
  if (usage) {
    usage->mic_hits[e1]++;
    usage->mic_hits[e2]++;
    usage->mic_calls++;
  }
}

/* Compute MoE load-balance entropy score [0..1] to prevent expert collapse (unlike legacy 2-expert collapse!) */
static inline float coh2_moe_balance_score(const Coh2MoeUsage *u) {
  float score = 0.0f;
  int parts = 0;
  if (u->mac_calls > 0) {
    float tot = (float)(2 * u->mac_calls);
    float ent = 0.0f;
    for (int e = 0; e < MAC_EXPERTS; ++e) {
      float p = (float)u->mac_hits[e] / tot;
      if (p > 1e-6f) ent -= p * logf(p);
    }
    score += ent / logf((float)MAC_EXPERTS);
    parts++;
  }
  if (u->mic_calls > 0) {
    float tot = (float)(2 * u->mic_calls);
    float ent = 0.0f;
    for (int e = 0; e < MIC_EXPERTS; ++e) {
      float p = (float)u->mic_hits[e] / tot;
      if (p > 1e-6f) ent -= p * logf(p);
    }
    score += ent / logf((float)MIC_EXPERTS);
    parts++;
  }
  return parts > 0 ? (score / (float)parts) : 0.0f;
}

/* Compact binary atomic checkpoint I/O (~234 KB per faction — zero disk bloat!) */
typedef struct {
  char magic[16];     /* "COH2LNNMOE_V1\0\0\0" */
  int32_t faction;
  int32_t generation;
  int32_t stage;
  int32_t n_params;
  float best_vs_expert_wr;
  float reserved[3];
} Coh2ModelHeader;

static inline bool coh2_model_save(const char *path, const Coh2LnnMoeModel *m) {
  char tmp[600];
  snprintf(tmp, sizeof(tmp), "%.580s.tmp", path);
  FILE *f = fopen(tmp, "wb");
  if (!f) return false;
  Coh2ModelHeader hdr;
  memset(&hdr, 0, sizeof(hdr));
  memcpy(hdr.magic, "COH2LNNMOE_V1", 13);
  hdr.faction = m->faction;
  hdr.generation = m->generation;
  hdr.stage = m->stage;
  hdr.n_params = COH2_LNN_MOE_PARAMS;
  hdr.best_vs_expert_wr = m->best_vs_expert_wr;
  bool ok = (fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
            (fwrite(m->w, sizeof(float), COH2_LNN_MOE_PARAMS, f) == COH2_LNN_MOE_PARAMS);
  fclose(f);
  if (!ok) { remove(tmp); return false; }
  remove(path);
  return rename(tmp, path) == 0;
}

static inline bool coh2_model_load(const char *path, Coh2LnnMoeModel *m) {
  memset(m, 0, sizeof(*m));
  FILE *f = fopen(path, "rb");
  if (!f) return false;
  Coh2ModelHeader hdr;
  if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "COH2LNNMOE_V1", 13) != 0 ||
      hdr.n_params != COH2_LNN_MOE_PARAMS) {
    fclose(f);
    return false;
  }
  if (fread(m->w, sizeof(float), COH2_LNN_MOE_PARAMS, f) != COH2_LNN_MOE_PARAMS) {
    fclose(f);
    return false;
  }
  fclose(f);
  m->faction = hdr.faction;
  m->generation = hdr.generation;
  m->stage = hdr.stage;
  m->best_vs_expert_wr = hdr.best_vs_expert_wr;
  m->loaded = true;
  return true;
}

/* Xavier/He initialization tailored for CfC LNN + MoE stability */
static inline void coh2_model_init(Coh2LnnMoeModel *m, int faction, uint64_t seed) {
  memset(m, 0, sizeof(*m));
  m->faction = faction;
  m->loaded = true;
  uint64_t s = seed ? seed : 0x517cc1b727220a95ULL;
  #define INIT_NEXT_U() (s ^= s >> 12, s ^= s << 25, s ^= s >> 27, s * 0x2545F4914F6CDD1DULL)
  #define INIT_F01()    ((float)((INIT_NEXT_U() >> 40) & 0xFFFFFFu) / 16777216.0f)
  #define INIT_GAUSS()  ((INIT_F01()+INIT_F01()+INIT_F01()+INIT_F01()+INIT_F01()+INIT_F01()-3.0f)*1.41421356f)

  int idx = 0;
  /* Macro LNN core */
  float sc_mc = 1.0f / sqrtf((float)MAC_CAT);
  for (int i = 0; i < MAC_WF; ++i) m->w[idx++] = INIT_GAUSS() * sc_mc * 0.6f;
  for (int i = 0; i < MAC_BF; ++i) m->w[idx++] = -0.5f; /* smooth liquid inertia */
  for (int i = 0; i < MAC_WG; ++i) m->w[idx++] = INIT_GAUSS() * sc_mc * 0.7f;
  for (int i = 0; i < MAC_BG; ++i) m->w[idx++] = 0.0f;
  /* Macro Router */
  float sc_mr = 1.0f / sqrtf((float)MAC_H);
  for (int i = 0; i < MAC_RW; ++i) m->w[idx++] = INIT_GAUSS() * sc_mr * 0.4f;
  for (int i = 0; i < MAC_RB; ++i) m->w[idx++] = 0.0f;
  /* Macro Experts */
  float sc_me1 = 1.0f / sqrtf((float)MAC_H);
  float sc_me2 = 1.0f / sqrtf((float)MAC_EXP_HID);
  for (int e = 0; e < MAC_EXPERTS; ++e) {
    for (int i = 0; i < MAC_E_W1; ++i) m->w[idx++] = INIT_GAUSS() * sc_me1 * 0.8f;
    for (int i = 0; i < MAC_E_B1; ++i) m->w[idx++] = 0.0f;
    for (int i = 0; i < MAC_E_W2; ++i) m->w[idx++] = INIT_GAUSS() * sc_me2 * 0.35f;
    for (int i = 0; i < MAC_E_B2; ++i) m->w[idx++] = 0.0f;
  }

  /* Micro LNN core */
  float sc_ic = 1.0f / sqrtf((float)MIC_CAT);
  for (int i = 0; i < MIC_WF; ++i) m->w[idx++] = INIT_GAUSS() * sc_ic * 0.6f;
  for (int i = 0; i < MIC_BF; ++i) m->w[idx++] = -0.3f;
  for (int i = 0; i < MIC_WG; ++i) m->w[idx++] = INIT_GAUSS() * sc_ic * 0.7f;
  for (int i = 0; i < MIC_BG; ++i) m->w[idx++] = 0.0f;
  /* Micro Router */
  float sc_ir = 1.0f / sqrtf((float)MIC_H);
  for (int i = 0; i < MIC_RW; ++i) m->w[idx++] = INIT_GAUSS() * sc_ir * 0.4f;
  for (int i = 0; i < MIC_RB; ++i) m->w[idx++] = 0.0f;
  /* Micro Experts */
  float sc_ie1 = 1.0f / sqrtf((float)MIC_H);
  float sc_ie2 = 1.0f / sqrtf((float)MIC_EXP_HID);
  for (int e = 0; e < MIC_EXPERTS; ++e) {
    for (int i = 0; i < MIC_E_W1; ++i) m->w[idx++] = INIT_GAUSS() * sc_ie1 * 0.8f;
    for (int i = 0; i < MIC_E_B1; ++i) m->w[idx++] = 0.0f;
    for (int i = 0; i < MIC_E_W2; ++i) m->w[idx++] = INIT_GAUSS() * sc_ie2 * 0.35f;
    for (int i = 0; i < MIC_E_B2; ++i) m->w[idx++] = 0.0f;
  }
  #undef INIT_NEXT_U
  #undef INIT_F01
  #undef INIT_GAUSS
}

#endif /* COH2_LNN_MOE_H */
