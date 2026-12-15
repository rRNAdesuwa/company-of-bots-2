/*
   CoH2 Pure C11 Exact-Gradient Actor-Critic PPO + GAE + Switch-MoE + PT_SCORER Engine (v8.0)
   ------------------------------------------------------------------------------------------
   - 100% bit-for-bit compatible with Coh2LnnMoeModel (97,961 float32 params) &
     coh2_live_infer.dll / live_bridge.py (ZERO checkpoint format changes!).
   - Analytical reverse-mode backprop through:
       * CfC Continuous-Time Liquid Cell (Wf, bf, Wg, bg) + truncated BPTT
       * Sparse Top-2 MoE Router (Wr, br) + Switch-Transformer Load-Balance loss
       * 8 Macro Experts + 8 Micro Experts (W1, b1, W2, b2, exact tanhf)
       * End-to-end Macro->Micro 5-dim strategic context (out[25..29] -> x_mic[31..35])
       * Differentiable Masked-Softmax PT_SCORER target-point policy + d_sq_h chain to Micro CfC!
   - Dynamically growable trajectory buffers (0% overflow guaranteed), per-tier advantage normalization,
     and exact side-alternation / terminal-supply / last-tick-death parity with sim_run_match.
*/
#ifndef COH2_PPO_H
#define COH2_PPO_H

#include "coh2_sim_core.h"

#define PPO_INIT_MAC_CAP   1400
#define PPO_INIT_MIC_CAP   40000
#define PPO_INIT_PTS_CAP   20000
#define PPO_MAX_BATCH_EPS  256
#define PPO_CRITIC_MAC_IN  (MAC_IN + MAC_H)   /* 116 */
#define PPO_CRITIC_MAC_HID 64
#define PPO_CRITIC_MIC_IN  (MIC_IN + MIC_H)   /* 92 */
#define PPO_CRITIC_MIC_HID 48
#define PPO_CRITIC_MAC_P   (PPO_CRITIC_MAC_HID * PPO_CRITIC_MAC_IN + PPO_CRITIC_MAC_HID + PPO_CRITIC_MAC_HID + 1)
#define PPO_CRITIC_MIC_P   (PPO_CRITIC_MIC_HID * PPO_CRITIC_MIC_IN + PPO_CRITIC_MIC_HID + PPO_CRITIC_MIC_HID + 1)
#define PPO_CRITIC_TOTAL_P (PPO_CRITIC_MAC_P + PPO_CRITIC_MIC_P)

/* Exact derivative of tanhf(x) (matches coh2_fast_tanhf(x) == tanhf(x) with zero discontinuity!) */
static inline float coh2_fast_tanh_deriv(float x) {
  float y = tanhf(x);
  return 1.0f - y * y;
}

/* Exact Dual-Clip PPO surrogate derivative wrt log_prob (Ye et al. 2020, c = 3.0):
   Minimizing L = -L_dual(r, A) where:
     A >= 0: L_dual = min(r*A, clip(r, 1-eps, 1+eps)*A)            -> dL/d(log_r) = 0 if r > 1+eps else -r*A
     A <  0: L_dual = max(min(r*A, clip(r, 1-eps, 1+eps)*A), c*A)  -> dL/d(log_r) = 0 if r < 1-eps or r > c else -r*A */
static inline float ppo_dual_clip_dlogp(float ratio, float adv, float clip_eps, float dual_c, float inv_n, bool *out_clipped) {
  bool clipped = (adv >= 0.0f && ratio > 1.0f + clip_eps) ||
                 (adv < 0.0f && (ratio < 1.0f - clip_eps || ratio > dual_c));
  if (out_clipped) *out_clipped = clipped;
  return clipped ? 0.0f : (-ratio * adv * inv_n);
}

static inline float ppo_rand_gauss(SimRng *rng) {
  float u1 = srng_f01(rng); if (u1 < 1e-6f) u1 = 1e-6f;
  float u2 = srng_f01(rng);
  return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * SIM_PI * u2);
}

/* ============================================================================
   1. Forward-With-Cache & Exact Analytical Reverse-Mode Backprop
   ============================================================================ */
typedef struct {
  float raw_x[MAC_IN];
  float u[MAC_CAT];
  float sf[MAC_H], sg[MAC_H], sig_f[MAC_H], alpha[MAC_H], g_val[MAC_H], h_new[MAC_H];
  float rlog[MAC_EXPERTS];
  int e1, e2;
  float w1, w2;
  float s1_1[MAC_EXP_HID], hid1[MAC_EXP_HID], o1[MAC_OUT];
  float s1_2[MAC_EXP_HID], hid2[MAC_EXP_HID], o2[MAC_OUT];
  float dt_sec;
} Coh2MacroCache;

typedef struct {
  float raw_x[MIC_IN];
  float u[MIC_CAT];
  float sf[MIC_H], sg[MIC_H], sig_f[MIC_H], alpha[MIC_H], g_val[MIC_H], h_new[MIC_H];
  float rlog[MIC_EXPERTS];
  int e1, e2;
  float w1, w2;
  float s1_1[MIC_EXP_HID], hid1[MIC_EXP_HID], o1[MIC_OUT];
  float s1_2[MIC_EXP_HID], hid2[MIC_EXP_HID], o2[MIC_OUT];
  float dt_sec;
} Coh2MicroCache;

static inline void coh2_eval_expert_cache(const float *exp_w, int in_dim, int hid_dim, int out_dim,
                                          const float *h, float *s1, float *hid, float *out) {
  const float *W1 = exp_w;
  const float *b1 = W1 + hid_dim * in_dim;
  const float *W2 = b1 + hid_dim;
  const float *b2 = W2 + out_dim * hid_dim;
  for (int j = 0; j < hid_dim; ++j) {
    float s = b1[j];
    const float *row = W1 + j * in_dim;
    for (int i = 0; i < in_dim; ++i) s += row[i] * h[i];
    s1[j] = s;
    hid[j] = coh2_fast_tanhf(s);
  }
  for (int k = 0; k < out_dim; ++k) {
    float s = b2[k];
    const float *row = W2 + k * hid_dim;
    for (int j = 0; j < hid_dim; ++j) s += row[j] * hid[j];
    out[k] = s;
  }
}

static inline void coh2_eval_expert_backward(const float *exp_w, float *g_exp,
                                             int in_dim, int hid_dim, int out_dim,
                                             const float *h, const float *s1, const float *hid,
                                             const float *d_out, float *d_h) {
  const float *W1 = exp_w;
  const float *b1 = W1 + hid_dim * in_dim;
  const float *W2 = b1 + hid_dim;
  float *gW1 = g_exp;
  float *gb1 = gW1 + hid_dim * in_dim;
  float *gW2 = gb1 + hid_dim;
  float *gb2 = gW2 + out_dim * hid_dim;

  float d_hid[64];
  for (int j = 0; j < hid_dim; ++j) d_hid[j] = 0.0f;
  for (int k = 0; k < out_dim; ++k) {
    float dok = d_out[k];
    if (dok == 0.0f) continue;
    gb2[k] += dok;
    const float *w2r = W2 + k * hid_dim;
    float *gw2r = gW2 + k * hid_dim;
    for (int j = 0; j < hid_dim; ++j) {
      gw2r[j] += dok * hid[j];
      d_hid[j] += dok * w2r[j];
    }
  }
  for (int j = 0; j < hid_dim; ++j) {
    float ds = d_hid[j] * coh2_fast_tanh_deriv(s1[j]);
    if (ds == 0.0f) continue;
    gb1[j] += ds;
    const float *w1r = W1 + j * in_dim;
    float *gw1r = gW1 + j * in_dim;
    for (int i = 0; i < in_dim; ++i) {
      gw1r[i] += ds * h[i];
      d_h[i] += ds * w1r[i];
    }
  }
}

static void coh2_macro_forward_cache(const Coh2LnnMoeModel *m, const float h_prev[MAC_H],
                                     const float x[MAC_IN], float dt_sec,
                                     float out[MAC_OUT], Coh2MacroCache *c) {
  const float *Wf = m->w;
  const float *bf = Wf + MAC_WF;
  const float *Wg = bf + MAC_BF;
  const float *bg = Wg + MAC_WG;
  const float *Wr = bg + MAC_BG;
  const float *br = Wr + MAC_RW;
  const float *Ex = br + MAC_RB;

  if (dt_sec < 0.25f) dt_sec = 0.25f;
  if (dt_sec > 8.0f) dt_sec = 8.0f;
  c->dt_sec = dt_sec;

  for (int i = 0; i < MAC_IN; ++i) { c->raw_x[i] = x[i]; c->u[i] = coh2_clampf(x[i], -3.0f, 3.0f); }
  for (int i = 0; i < MAC_H; ++i)  { c->u[MAC_IN + i] = h_prev[i]; }

  for (int j = 0; j < MAC_H; ++j) {
    float sf = bf[j], sg = bg[j];
    const float *rf = Wf + j * MAC_CAT;
    const float *rg = Wg + j * MAC_CAT;
    for (int i = 0; i < MAC_CAT; ++i) {
      sf += rf[i] * c->u[i];
      sg += rg[i] * c->u[i];
    }
    float sig = coh2_sigmoidf(sf);
    float rate = 0.06f + 1.8f * sig;
    float alpha = expf(-dt_sec * rate);
    float gv = coh2_fast_tanhf(sg);
    c->sf[j] = sf; c->sg[j] = sg; c->sig_f[j] = sig; c->alpha[j] = alpha; c->g_val[j] = gv;
    c->h_new[j] = alpha * h_prev[j] + (1.0f - alpha) * gv;
  }

  int e1 = 0, e2 = 1;
  float v1 = -1e9f, v2 = -1e9f;
  for (int e = 0; e < MAC_EXPERTS; ++e) {
    float s = br[e];
    const float *row = Wr + e * MAC_H;
    for (int j = 0; j < MAC_H; ++j) s += row[j] * c->h_new[j];
    c->rlog[e] = s;
    if (s > v1) { v2 = v1; e2 = e1; v1 = s; e1 = e; }
    else if (s > v2) { v2 = s; e2 = e; }
  }
  c->e1 = e1; c->e2 = e2;
  float p1 = expf(coh2_clampf(c->rlog[e1] - v1, -16.0f, 0.0f));
  float p2 = expf(coh2_clampf(c->rlog[e2] - v1, -16.0f, 0.0f));
  float inv = 1.0f / (p1 + p2 + 1e-6f);
  c->w1 = p1 * inv; c->w2 = p2 * inv;

  coh2_eval_expert_cache(Ex + e1 * MAC_E_STRIDE, MAC_H, MAC_EXP_HID, MAC_OUT, c->h_new, c->s1_1, c->hid1, c->o1);
  coh2_eval_expert_cache(Ex + e2 * MAC_E_STRIDE, MAC_H, MAC_EXP_HID, MAC_OUT, c->h_new, c->s1_2, c->hid2, c->o2);
  for (int k = 0; k < MAC_OUT; ++k) out[k] = c->w1 * c->o1[k] + c->w2 * c->o2[k];
}

static void coh2_macro_backward(const Coh2LnnMoeModel *m, const Coh2MacroCache *c,
                                const float d_out[MAC_OUT], const float *d_h_next,
                                const float *aux_rlog_grad, float *grad_w,
                                float d_h_prev[MAC_H]) {
  const float *Wf = m->w;
  const float *bf = Wf + MAC_WF;
  const float *Wg = bf + MAC_BF;
  const float *bg = Wg + MAC_WG;
  const float *Wr = bg + MAC_BG;
  const float *br = Wr + MAC_RW;
  const float *Ex = br + MAC_RB;

  float *gWf = grad_w;
  float *gbf = gWf + MAC_WF;
  float *gWg = gbf + MAC_BF;
  float *gbg = gWg + MAC_WG;
  float *gWr = gbg + MAC_BG;
  float *gbr = gWr + MAC_RW;
  float *gEx = gbr + MAC_RB;

  float d_h[MAC_H];
  for (int j = 0; j < MAC_H; ++j) d_h[j] = d_h_next ? d_h_next[j] : 0.0f;

  float do1[MAC_OUT], do2[MAC_OUT];
  float dw1 = 0.0f, dw2 = 0.0f;
  for (int k = 0; k < MAC_OUT; ++k) {
    do1[k] = c->w1 * d_out[k];
    do2[k] = c->w2 * d_out[k];
    dw1 += d_out[k] * c->o1[k];
    dw2 += d_out[k] * c->o2[k];
  }
  coh2_eval_expert_backward(Ex + c->e1 * MAC_E_STRIDE, gEx + c->e1 * MAC_E_STRIDE,
                            MAC_H, MAC_EXP_HID, MAC_OUT, c->h_new, c->s1_1, c->hid1, do1, d_h);
  coh2_eval_expert_backward(Ex + c->e2 * MAC_E_STRIDE, gEx + c->e2 * MAC_E_STRIDE,
                            MAC_H, MAC_EXP_HID, MAC_OUT, c->h_new, c->s1_2, c->hid2, do2, d_h);

  float d_rlog[MAC_EXPERTS];
  for (int e = 0; e < MAC_EXPERTS; ++e) d_rlog[e] = aux_rlog_grad ? aux_rlog_grad[e] : 0.0f;
  float diff12 = c->rlog[c->e2] - c->rlog[c->e1];
  if (diff12 > -16.0f && diff12 < 0.0f) {
    float d_d12 = c->w2 * (dw2 * (1.0f - c->w2) - dw1 * c->w1);
    d_rlog[c->e2] += d_d12;
    d_rlog[c->e1] -= d_d12;
  }
  for (int e = 0; e < MAC_EXPERTS; ++e) {
    float dr = d_rlog[e];
    if (dr == 0.0f) continue;
    gbr[e] += dr;
    const float *wr_row = Wr + e * MAC_H;
    float *gwr_row = gWr + e * MAC_H;
    for (int j = 0; j < MAC_H; ++j) {
      gwr_row[j] += dr * c->h_new[j];
      d_h[j] += dr * wr_row[j];
    }
  }

  for (int i = 0; i < MAC_H; ++i) d_h_prev[i] = 0.0f;
  for (int j = 0; j < MAC_H; ++j) {
    float dhj = d_h[j];
    float h_prev_j = c->u[MAC_IN + j];
    d_h_prev[j] += dhj * c->alpha[j];

    float d_sf = 0.0f;
    if (c->sf[j] > -14.0f && c->sf[j] < 14.0f) {
      float d_alpha = dhj * (h_prev_j - c->g_val[j]);
      d_sf = d_alpha * (-c->dt_sec * c->alpha[j] * 1.8f * c->sig_f[j] * (1.0f - c->sig_f[j]));
    }
    float d_sg = dhj * (1.0f - c->alpha[j]) * coh2_fast_tanh_deriv(c->sg[j]);
    gbf[j] += d_sf;
    gbg[j] += d_sg;

    const float *rf = Wf + j * MAC_CAT;
    const float *rg = Wg + j * MAC_CAT;
    float *grf = gWf + j * MAC_CAT;
    float *grg = gWg + j * MAC_CAT;
    for (int i = 0; i < MAC_IN; ++i) {
      grf[i] += d_sf * c->u[i];
      grg[i] += d_sg * c->u[i];
    }
    for (int i = 0; i < MAC_H; ++i) {
      float ui = c->u[MAC_IN + i];
      grf[MAC_IN + i] += d_sf * ui;
      grg[MAC_IN + i] += d_sg * ui;
      d_h_prev[i] += d_sf * rf[MAC_IN + i] + d_sg * rg[MAC_IN + i];
    }
  }
}

static void coh2_micro_forward_cache(const Coh2LnnMoeModel *m, const float h_prev[MIC_H],
                                     const float x[MIC_IN], float dt_sec,
                                     float out[MIC_OUT], Coh2MicroCache *c) {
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
  c->dt_sec = dt_sec;

  for (int i = 0; i < MIC_IN; ++i) { c->raw_x[i] = x[i]; c->u[i] = coh2_clampf(x[i], -3.0f, 3.0f); }
  for (int i = 0; i < MIC_H; ++i)  { c->u[MIC_IN + i] = h_prev[i]; }

  for (int j = 0; j < MIC_H; ++j) {
    float sf = bf[j], sg = bg[j];
    const float *rf = Wf + j * MIC_CAT;
    const float *rg = Wg + j * MIC_CAT;
    for (int i = 0; i < MIC_CAT; ++i) {
      sf += rf[i] * c->u[i];
      sg += rg[i] * c->u[i];
    }
    float sig = coh2_sigmoidf(sf);
    float rate = 0.15f + 2.5f * sig;
    float alpha = expf(-dt_sec * rate);
    float gv = coh2_fast_tanhf(sg);
    c->sf[j] = sf; c->sg[j] = sg; c->sig_f[j] = sig; c->alpha[j] = alpha; c->g_val[j] = gv;
    c->h_new[j] = alpha * h_prev[j] + (1.0f - alpha) * gv;
  }

  int e1 = 0, e2 = 1;
  float v1 = -1e9f, v2 = -1e9f;
  for (int e = 0; e < MIC_EXPERTS; ++e) {
    float s = br[e];
    const float *row = Wr + e * MIC_H;
    for (int j = 0; j < MIC_H; ++j) s += row[j] * c->h_new[j];
    c->rlog[e] = s;
    if (s > v1) { v2 = v1; e2 = e1; v1 = s; e1 = e; }
    else if (s > v2) { v2 = s; e2 = e; }
  }
  c->e1 = e1; c->e2 = e2;
  float p1 = expf(coh2_clampf(c->rlog[e1] - v1, -16.0f, 0.0f));
  float p2 = expf(coh2_clampf(c->rlog[e2] - v1, -16.0f, 0.0f));
  float inv = 1.0f / (p1 + p2 + 1e-6f);
  c->w1 = p1 * inv; c->w2 = p2 * inv;

  coh2_eval_expert_cache(Ex + e1 * MIC_E_STRIDE, MIC_H, MIC_EXP_HID, MIC_OUT, c->h_new, c->s1_1, c->hid1, c->o1);
  coh2_eval_expert_cache(Ex + e2 * MIC_E_STRIDE, MIC_H, MIC_EXP_HID, MIC_OUT, c->h_new, c->s1_2, c->hid2, c->o2);
  for (int k = 0; k < MIC_OUT; ++k) out[k] = c->w1 * c->o1[k] + c->w2 * c->o2[k];
}

static void coh2_micro_backward(const Coh2LnnMoeModel *m, const Coh2MicroCache *c,
                                const float d_out[MIC_OUT], const float *d_h_next,
                                const float *aux_rlog_grad, float *grad_w,
                                float d_h_prev[MIC_H], float *d_x_ctx) {
  const float *base = m->w + MAC_PARAMS;
  const float *Wf = base;
  const float *bf = Wf + MIC_WF;
  const float *Wg = bf + MIC_BF;
  const float *bg = Wg + MIC_WG;
  const float *Wr = bg + MIC_BG;
  const float *br = Wr + MIC_RW;
  const float *Ex = br + MIC_RB;

  float *gbase = grad_w + MAC_PARAMS;
  float *gWf = gbase;
  float *gbf = gWf + MIC_WF;
  float *gWg = gbf + MIC_BF;
  float *gbg = gWg + MIC_WG;
  float *gWr = gbg + MIC_BG;
  float *gbr = gWr + MIC_RW;
  float *gEx = gbr + MIC_RB;

  float d_h[MIC_H];
  for (int j = 0; j < MIC_H; ++j) d_h[j] = d_h_next ? d_h_next[j] : 0.0f;

  float do1[MIC_OUT], do2[MIC_OUT];
  float dw1 = 0.0f, dw2 = 0.0f;
  for (int k = 0; k < MIC_OUT; ++k) {
    do1[k] = c->w1 * d_out[k];
    do2[k] = c->w2 * d_out[k];
    dw1 += d_out[k] * c->o1[k];
    dw2 += d_out[k] * c->o2[k];
  }
  coh2_eval_expert_backward(Ex + c->e1 * MIC_E_STRIDE, gEx + c->e1 * MIC_E_STRIDE,
                            MIC_H, MIC_EXP_HID, MIC_OUT, c->h_new, c->s1_1, c->hid1, do1, d_h);
  coh2_eval_expert_backward(Ex + c->e2 * MIC_E_STRIDE, gEx + c->e2 * MIC_E_STRIDE,
                            MIC_H, MIC_EXP_HID, MIC_OUT, c->h_new, c->s1_2, c->hid2, do2, d_h);

  float d_rlog[MIC_EXPERTS];
  for (int e = 0; e < MIC_EXPERTS; ++e) d_rlog[e] = aux_rlog_grad ? aux_rlog_grad[e] : 0.0f;
  float diff12 = c->rlog[c->e2] - c->rlog[c->e1];
  if (diff12 > -16.0f && diff12 < 0.0f) {
    float d_d12 = c->w2 * (dw2 * (1.0f - c->w2) - dw1 * c->w1);
    d_rlog[c->e2] += d_d12;
    d_rlog[c->e1] -= d_d12;
  }
  for (int e = 0; e < MIC_EXPERTS; ++e) {
    float dr = d_rlog[e];
    if (dr == 0.0f) continue;
    gbr[e] += dr;
    const float *wr_row = Wr + e * MIC_H;
    float *gwr_row = gWr + e * MIC_H;
    for (int j = 0; j < MIC_H; ++j) {
      gwr_row[j] += dr * c->h_new[j];
      d_h[j] += dr * wr_row[j];
    }
  }

  for (int i = 0; i < MIC_H; ++i) d_h_prev[i] = 0.0f;
  for (int j = 0; j < MIC_H; ++j) {
    float dhj = d_h[j];
    float h_prev_j = c->u[MIC_IN + j];
    d_h_prev[j] += dhj * c->alpha[j];

    float d_sf = 0.0f;
    if (c->sf[j] > -14.0f && c->sf[j] < 14.0f) {
      float d_alpha = dhj * (h_prev_j - c->g_val[j]);
      d_sf = d_alpha * (-c->dt_sec * c->alpha[j] * 2.5f * c->sig_f[j] * (1.0f - c->sig_f[j]));
    }
    float d_sg = dhj * (1.0f - c->alpha[j]) * coh2_fast_tanh_deriv(c->sg[j]);
    gbf[j] += d_sf;
    gbg[j] += d_sg;

    const float *rf = Wf + j * MIC_CAT;
    const float *rg = Wg + j * MIC_CAT;
    float *grf = gWf + j * MIC_CAT;
    float *grg = gWg + j * MIC_CAT;
    for (int i = 0; i < MIC_IN; ++i) {
      grf[i] += d_sf * c->u[i];
      grg[i] += d_sg * c->u[i];
    }
    if (d_x_ctx) {
      for (int k = 0; k < MAC_CTX_DIM; ++k) {
        int xi = 31 + k;
        if (c->raw_x[xi] > -3.0f && c->raw_x[xi] < 3.0f) {
          d_x_ctx[k] += d_sf * rf[xi] + d_sg * rg[xi];
        }
      }
    }
    for (int i = 0; i < MIC_H; ++i) {
      float ui = c->u[MIC_IN + i];
      grf[MIC_IN + i] += d_sf * ui;
      grg[MIC_IN + i] += d_sg * ui;
      d_h_prev[i] += d_sf * rf[MIC_IN + i] + d_sg * rg[MIC_IN + i];
    }
  }
}

/* Exact Forward-With-Cache & Analytical Reverse-Mode Backprop for PT_SCORER (1,489 params + d_sq_h!) */
typedef struct {
  float inp[PT_IN];
  float hid[PT_HID];
  float y2;
} Coh2PtCache;

static inline float coh2_point_score_forward_cache(const Coh2LnnMoeModel *m,
                                                   const float sq_h[MIC_H],
                                                   const float pf[PT_FEAT],
                                                   Coh2PtCache *c) {
  const float *base = m->w + COH2_BASE_PARAMS;
  const float *W1 = base;
  const float *b1 = W1 + PT_W1;
  const float *W2 = b1 + PT_B1;
  const float *b2 = W2 + PT_W2;
  for (int i = 0; i < MIC_H; ++i) c->inp[i] = sq_h[i];
  for (int i = 0; i < PT_FEAT; ++i) c->inp[MIC_H + i] = coh2_clampf(pf[i], -3.0f, 3.0f);
  float s2 = b2[0];
  for (int j = 0; j < PT_HID; ++j) {
    float s1 = b1[j];
    const float *row = W1 + j * PT_IN;
    for (int i = 0; i < PT_IN; ++i) s1 += row[i] * c->inp[i];
    float hj = tanhf(s1);
    c->hid[j] = hj;
    s2 += W2[j] * hj;
  }
  c->y2 = tanhf(s2);
  return 6.0f * c->y2;
}

static inline void coh2_point_score_backward(const Coh2LnnMoeModel *m, const Coh2PtCache *c,
                                             float d_res, float *grad_w, float *d_sq_h) {
  if (d_res == 0.0f) return;
  const float *base = m->w + COH2_BASE_PARAMS;
  const float *W1 = base;
  const float *W2 = W1 + PT_W1 + PT_B1;
  float *gbase = grad_w + COH2_BASE_PARAMS;
  float *gW1 = gbase;
  float *gb1 = gW1 + PT_W1;
  float *gW2 = gb1 + PT_B1;
  float *gb2 = gW2 + PT_W2;
  float d_s2 = d_res * 6.0f * (1.0f - c->y2 * c->y2);
  gb2[0] += d_s2;
  for (int j = 0; j < PT_HID; ++j) {
    float hj = c->hid[j];
    gW2[j] += d_s2 * hj;
    float d_s1 = d_s2 * W2[j] * (1.0f - hj * hj);
    if (d_s1 == 0.0f) continue;
    gb1[j] += d_s1;
    const float *w1r = W1 + j * PT_IN;
    float *gw1r = gW1 + j * PT_IN;
    for (int i = 0; i < PT_IN; ++i) gw1r[i] += d_s1 * c->inp[i];
    if (d_sq_h) {
      for (int i = 0; i < MIC_H; ++i) d_sq_h[i] += d_s1 * w1r[i];
    }
  }
}

/* ============================================================================
   2. Separate Train-Only Value Critics (Macro Critic + Micro Critic)
   ============================================================================ */
typedef struct {
  float w[PPO_CRITIC_TOTAL_P];
  float m[PPO_CRITIC_TOTAL_P];
  float v[PPO_CRITIC_TOTAL_P];
  int t;
} Coh2PpoCritic;

static void ppo_critic_init(Coh2PpoCritic *cr, uint64_t seed) {
  memset(cr, 0, sizeof(*cr));
  SimRng rng = { seed ? seed : 0xCAFEBABE12345678ULL };
  int idx = 0;
  float s1 = 0.8f / sqrtf((float)PPO_CRITIC_MAC_IN);
  for (int i = 0; i < PPO_CRITIC_MAC_HID * PPO_CRITIC_MAC_IN; ++i) cr->w[idx++] = ppo_rand_gauss(&rng) * s1;
  for (int i = 0; i < PPO_CRITIC_MAC_HID; ++i) cr->w[idx++] = 0.0f;
  float s2 = 0.1f / sqrtf((float)PPO_CRITIC_MAC_HID);
  for (int i = 0; i < PPO_CRITIC_MAC_HID; ++i) cr->w[idx++] = ppo_rand_gauss(&rng) * s2;
  cr->w[idx++] = 0.0f;

  float s3 = 0.8f / sqrtf((float)PPO_CRITIC_MIC_IN);
  for (int i = 0; i < PPO_CRITIC_MIC_HID * PPO_CRITIC_MIC_IN; ++i) cr->w[idx++] = ppo_rand_gauss(&rng) * s3;
  for (int i = 0; i < PPO_CRITIC_MIC_HID; ++i) cr->w[idx++] = 0.0f;
  float s4 = 0.1f / sqrtf((float)PPO_CRITIC_MIC_HID);
  for (int i = 0; i < PPO_CRITIC_MIC_HID; ++i) cr->w[idx++] = ppo_rand_gauss(&rng) * s4;
  cr->w[idx++] = 0.0f;
}

static float ppo_critic_eval(const float *cw, int in_dim, int hid_dim, const float *in_vec,
                             float *s1_out, float *hid_out) {
  const float *W1 = cw;
  const float *b1 = W1 + hid_dim * in_dim;
  const float *W2 = b1 + hid_dim;
  const float *b2 = W2 + hid_dim;
  float val = b2[0];
  for (int j = 0; j < hid_dim; ++j) {
    float s = b1[j];
    const float *r = W1 + j * in_dim;
    for (int i = 0; i < in_dim; ++i) s += r[i] * in_vec[i];
    float h = coh2_fast_tanhf(s);
    if (s1_out) s1_out[j] = s;
    if (hid_out) hid_out[j] = h;
    val += W2[j] * h;
  }
  return val;
}

static void ppo_critic_backward(const float *cw, float *gw, int in_dim, int hid_dim,
                                const float *in_vec, const float *s1, const float *hid, float d_val) {
  const float *W2 = cw + hid_dim * in_dim + hid_dim;
  float *gW1 = gw;
  float *gb1 = gW1 + hid_dim * in_dim;
  float *gW2 = gb1 + hid_dim;
  float *gb2 = gW2 + hid_dim;
  gb2[0] += d_val;
  for (int j = 0; j < hid_dim; ++j) {
    gW2[j] += d_val * hid[j];
    float ds = d_val * W2[j] * coh2_fast_tanh_deriv(s1[j]);
    gb1[j] += ds;
    float *gr = gW1 + j * in_dim;
    for (int i = 0; i < in_dim; ++i) gr[i] += ds * in_vec[i];
  }
}

/* ============================================================================
   3. Built-in Finite-Difference Analytical Gradient Verification (--mode test-grad)
   ============================================================================ */
static bool ppo_verify_gradients(void) {
  printf("[GRAD-TEST] Verifying analytical CfC + Top-2 MoE + BPTT + Context + PT_SCORER gradients...\n");
  Coh2LnnMoeModel m;
  coh2_model_init(&m, COH2_FAC_SOVIET, 0x13579BDFULL);
  SimRng rng = { srng_mix64(0x2468ACE0ULL) };
  /* Give PT_SCORER non-zero W2/b2/b1 so BOTH W1, b1, W2, b2 and d_sq_h->Micro CfC are strictly verified! */
  for (int i = 0; i < PT_B1; ++i) m.w[COH2_BASE_PARAMS + PT_W1 + i] = 0.25f * ppo_rand_gauss(&rng);
  for (int i = 0; i < PT_W2; ++i) m.w[COH2_BASE_PARAMS + PT_W1 + PT_B1 + i] = 0.30f * ppo_rand_gauss(&rng);
  m.w[COH2_BASE_PARAMS + PT_W1 + PT_B1 + PT_W2] = 0.15f;

  /* 3-step Macro BPTT test */
  float x_mac[3][MAC_IN], h0[MAC_H], dout_mac[3][MAC_OUT], aux_m[3][MAC_EXPERTS];
  for (int i = 0; i < MAC_H; ++i) h0[i] = 0.2f * ppo_rand_gauss(&rng);
  for (int t = 0; t < 3; ++t) {
    for (int i = 0; i < MAC_IN; ++i) x_mac[t][i] = 0.4f * ppo_rand_gauss(&rng);
    for (int k = 0; k < MAC_OUT; ++k) dout_mac[t][k] = 0.5f * ppo_rand_gauss(&rng);
    for (int e = 0; e < MAC_EXPERTS; ++e) aux_m[t][e] = 0.1f * ppo_rand_gauss(&rng);
  }
  float *grad = (float *)calloc(COH2_LNN_MOE_PARAMS, sizeof(float));
  Coh2MacroCache mc[3];
  float hc[MAC_H], out[MAC_OUT];
  memcpy(hc, h0, sizeof(hc));
  for (int t = 0; t < 3; ++t) {
    coh2_macro_forward_cache(&m, hc, x_mac[t], 2.0f, out, &mc[t]);
    memcpy(hc, mc[t].h_new, sizeof(hc));
  }
  float dh_next[MAC_H] = {0}, dh_prev[MAC_H] = {0};
  for (int t = 2; t >= 0; --t) {
    coh2_macro_backward(&m, &mc[t], dout_mac[t], dh_next, aux_m[t], grad, dh_prev);
    memcpy(dh_next, dh_prev, sizeof(dh_next));
  }

  /* Verify 30 params spanning Macro/Micro CfC, Routers, Experts, AND PT_SCORER W1/b1/W2/b2 + d_sq_h! */
  int check_idx[30] = {
    0, 123, MAC_WF + 5, MAC_WF + MAC_BF + 77, MAC_WF + MAC_BF + MAC_WG + 3,
    MAC_WF + MAC_BF + MAC_WG + MAC_BG + 11, MAC_WF + MAC_BF + MAC_WG + MAC_BG + MAC_RW + 2,
    MAC_WF + MAC_BF + MAC_WG + MAC_BG + MAC_RW + MAC_RB + mc[0].e1 * MAC_E_STRIDE + 17,
    MAC_WF + MAC_BF + MAC_WG + MAC_BG + MAC_RW + MAC_RB + mc[0].e1 * MAC_E_STRIDE + MAC_E_W1 + 4,
    MAC_WF + MAC_BF + MAC_WG + MAC_BG + MAC_RW + MAC_RB + mc[0].e1 * MAC_E_STRIDE + MAC_E_W1 + MAC_E_B1 + 29,
    MAC_WF + MAC_BF + MAC_WG + MAC_BG + MAC_RW + MAC_RB + mc[0].e1 * MAC_E_STRIDE + MAC_E_W1 + MAC_E_B1 + MAC_E_W2 + 3,
    MAC_WF + MAC_BF + MAC_WG + MAC_BG + MAC_RW + MAC_RB + mc[1].e2 * MAC_E_STRIDE + 55,
    MAC_PARAMS + 7, MAC_PARAMS + MIC_WF + 4, MAC_PARAMS + MIC_WF + MIC_BF + 33,
    MAC_PARAMS + MIC_WF + MIC_BF + MIC_WG + 2,
    MAC_PARAMS + MIC_WF + MIC_BF + MIC_WG + MIC_BG + 9,
    MAC_PARAMS + MIC_WF + MIC_BF + MIC_WG + MIC_BG + MIC_RW + 1,
    0, 0, 0, 0, 0, 0,
    COH2_BASE_PARAMS + 13,
    COH2_BASE_PARAMS + 511,
    COH2_BASE_PARAMS + PT_W1 + 7,
    COH2_BASE_PARAMS + PT_W1 + PT_B1 + 3,
    COH2_BASE_PARAMS + PT_W1 + PT_B1 + 19,
    COH2_BASE_PARAMS + PT_W1 + PT_B1 + PT_W2
  };

  /* 3-step Micro BPTT + d_x_ctx + chained PT_SCORER(t=1, 3 candidates) test */
  float x_mic[3][MIC_IN], hm0[MIC_H], dout_mic[3][MIC_OUT], aux_i[3][MIC_EXPERTS];
  float pt_pf[3][PT_FEAT], pt_w[3] = { 0.45f, -0.30f, 0.20f };
  for (int i = 0; i < MIC_H; ++i) hm0[i] = 0.2f * ppo_rand_gauss(&rng);
  for (int t = 0; t < 3; ++t) {
    for (int i = 0; i < MIC_IN; ++i) x_mic[t][i] = 0.4f * ppo_rand_gauss(&rng);
    for (int k = 0; k < MIC_OUT; ++k) dout_mic[t][k] = 0.5f * ppo_rand_gauss(&rng);
    for (int e = 0; e < MIC_EXPERTS; ++e) aux_i[t][e] = 0.1f * ppo_rand_gauss(&rng);
    for (int f = 0; f < PT_FEAT; ++f) pt_pf[t][f] = 0.5f * ppo_rand_gauss(&rng);
  }
  Coh2MicroCache ic[3];
  Coh2PtCache ptc[3];
  float hi[MIC_H], outi[MIC_OUT];
  memcpy(hi, hm0, sizeof(hi));
  for (int t = 0; t < 3; ++t) {
    coh2_micro_forward_cache(&m, hi, x_mic[t], 1.5f, outi, &ic[t]);
    memcpy(hi, ic[t].h_new, sizeof(hi));
  }
  for (int c = 0; c < 3; ++c) {
    (void)coh2_point_score_forward_cache(&m, ic[1].h_new, pt_pf[c], &ptc[c]);
  }
  float dhi_next[MIC_H] = {0}, dhi_prev[MIC_H] = {0}, dx_ctx[MAC_CTX_DIM] = {0};
  for (int t = 2; t >= 0; --t) {
    if (t == 1) {
      for (int c = 0; c < 3; ++c) coh2_point_score_backward(&m, &ptc[c], pt_w[c], grad, dhi_next);
    }
    coh2_micro_backward(&m, &ic[t], dout_mic[t], dhi_next, aux_i[t], grad, dhi_prev, (t == 1) ? dx_ctx : NULL);
    memcpy(dhi_next, dhi_prev, sizeof(dhi_next));
  }
  int mic_ex_base = MAC_PARAMS + MIC_WF + MIC_BF + MIC_WG + MIC_BG + MIC_RW + MIC_RB;
  check_idx[18] = mic_ex_base + ic[0].e1 * MIC_E_STRIDE + 19;
  check_idx[19] = mic_ex_base + ic[0].e1 * MIC_E_STRIDE + MIC_E_W1 + 5;
  check_idx[20] = mic_ex_base + ic[0].e1 * MIC_E_STRIDE + MIC_E_W1 + MIC_E_B1 + 11;
  check_idx[21] = mic_ex_base + ic[0].e1 * MIC_E_STRIDE + MIC_E_W1 + MIC_E_B1 + MIC_E_W2 + 2;
  check_idx[22] = mic_ex_base + ic[2].e2 * MIC_E_STRIDE + 41;
  check_idx[23] = mic_ex_base + ic[2].e2 * MIC_E_STRIDE + MIC_E_W1 + MIC_E_B1 + 77;

  float eps = 8.0e-3f; /* optimal float32 central-difference step (~eps_mach^(1/3)) */
  float max_rel = 0.0f;
  for (int ci = 0; ci < 30; ++ci) {
    int p = check_idx[ci];
    float orig = m.w[p];
    double L_plus = 0.0, L_minus = 0.0;
    for (int sgn = -1; sgn <= 1; sgn += 2) {
      m.w[p] = orig + (float)sgn * eps;
      double loss = 0.0;
      if (p < MAC_PARAMS) {
        memcpy(hc, h0, sizeof(hc));
        for (int t = 0; t < 3; ++t) {
          Coh2MacroCache tc;
          coh2_macro_forward_cache(&m, hc, x_mac[t], 2.0f, out, &tc);
          memcpy(hc, tc.h_new, sizeof(hc));
          for (int k = 0; k < MAC_OUT; ++k) loss += (double)dout_mac[t][k] * (double)out[k];
          for (int e = 0; e < MAC_EXPERTS; ++e) loss += (double)aux_m[t][e] * (double)tc.rlog[e];
        }
      } else {
        memcpy(hi, hm0, sizeof(hi));
        for (int t = 0; t < 3; ++t) {
          Coh2MicroCache tc;
          coh2_micro_forward_cache(&m, hi, x_mic[t], 1.5f, outi, &tc);
          memcpy(hi, tc.h_new, sizeof(hi));
          for (int k = 0; k < MIC_OUT; ++k) loss += (double)dout_mic[t][k] * (double)outi[k];
          for (int e = 0; e < MIC_EXPERTS; ++e) loss += (double)aux_i[t][e] * (double)tc.rlog[e];
          if (t == 1) {
            for (int c = 0; c < 3; ++c) {
              Coh2PtCache tpc;
              loss += (double)pt_w[c] * (double)coh2_point_score_forward_cache(&m, tc.h_new, pt_pf[c], &tpc);
            }
          }
        }
      }
      if (sgn > 0) L_plus = loss; else L_minus = loss;
    }
    m.w[p] = orig;
    float num = (float)((L_plus - L_minus) / (2.0 * (double)eps));
    float ana = grad[p];
    float rel = fabsf(num - ana) / fmaxf(5e-3f, fabsf(num) + fabsf(ana));
    if (rel > 5e-3f) {
      printf("  [DIFF ci=%2d p=%5d] num=%+.6f ana=%+.6f rel=%.6f\n", ci, p, num, ana, rel);
    }
    if (rel > max_rel) max_rel = rel;
  }

  /* Verify Micro -> Macro d_x_ctx[0..4] gradient at step t=1 (including PT_SCORER chain!) */
  float max_ctx_rel = 0.0f;
  for (int k = 0; k < MAC_CTX_DIM; ++k) {
    float orig = x_mic[1][31 + k];
    double Lp = 0.0, Lm = 0.0;
    for (int sgn = -1; sgn <= 1; sgn += 2) {
      x_mic[1][31 + k] = orig + (float)sgn * eps;
      double loss = 0.0;
      memcpy(hi, hm0, sizeof(hi));
      for (int t = 0; t < 3; ++t) {
        Coh2MicroCache tc;
        coh2_micro_forward_cache(&m, hi, x_mic[t], 1.5f, outi, &tc);
        memcpy(hi, tc.h_new, sizeof(hi));
        for (int j = 0; j < MIC_OUT; ++j) loss += (double)dout_mic[t][j] * (double)outi[j];
        for (int e = 0; e < MIC_EXPERTS; ++e) loss += (double)aux_i[t][e] * (double)tc.rlog[e];
        if (t == 1) {
          for (int c = 0; c < 3; ++c) {
            Coh2PtCache tpc;
            loss += (double)pt_w[c] * (double)coh2_point_score_forward_cache(&m, tc.h_new, pt_pf[c], &tpc);
          }
        }
      }
      if (sgn > 0) Lp = loss; else Lm = loss;
    }
    x_mic[1][31 + k] = orig;
    float num = (float)((Lp - Lm) / (2.0 * (double)eps));
    float rel = fabsf(num - dx_ctx[k]) / fmaxf(1e-4f, fabsf(num) + fabsf(dx_ctx[k]));
    if (rel > max_ctx_rel) max_ctx_rel = rel;
  }

  free(grad);
  bool ok = (max_rel < 5e-3f && max_ctx_rel < 5e-3f);
  printf("[GRAD-TEST] %s | max_param_rel_err=%.6f | max_ctx_rel_err=%.6f (incl. PT_SCORER chain!)\n",
         ok ? "PASS" : "FAIL", max_rel, max_ctx_rel);
  return ok;
}

/* ============================================================================
   4. Ephemeral Episode Trajectory Buffers (Zero Disk I/O, Reused in RAM!)
   ============================================================================ */
typedef struct {
  float x[MAC_IN];
  float h_prev[MAC_H];
  float dt_sec;
  uint32_t legal_mask;
  uint32_t anti_armor_mask;
  float sc_bias[19];
  uint8_t seen_armor_flag;
  int8_t act_primary;      /* -1 if < 2 legal choices, else 0..18 */
  uint8_t gate_mask;       /* bit0=reinf[19], bit1=savef[20], bit2=upg[21], bit3=cmd[22] */
  uint8_t gate_act;
  float old_logp_pri;      /* primary build/unit categorical logprob (un-starved!) */
  float old_logp;          /* gate Bernoulli logprob sum */
  float old_val;
  float reward;
  float adv;
  float ret;
  float d_ctx_acc[MAC_CTX_DIM];
} PpoMacStep;

typedef struct {
  uint8_t n_cands;
  uint8_t chosen_ci;
  float old_logp_pt;
  float base_sc[SIM_MAX_PTS];
  float pf[SIM_MAX_PTS][PT_FEAT];
} PpoPtStep;

typedef struct {
  float x[MIC_IN];
  float h_prev[MIC_H];
  float dt_sec;
  int16_t sq_slot;
  int32_t prev_step_idx;   /* int32_t: never overflows >32767 micro steps! */
  int32_t macro_step_idx;
  int32_t pt_step_idx;     /* -1 if no stochastic PT_SCORER point decision, else index in ep->pts */
  uint16_t ord_mask;
  float ord_bias[12];
  int8_t act_ord;
  uint8_t abil_legal;
  uint8_t act_abil;
  uint8_t cont_active;
  float act_c13, act_c14;
  float old_logp;
  float old_val;
  float reward;
  float adv;
  float ret;
  uint8_t done;
} PpoMicStep;

typedef struct {
  PpoMacStep *mac;
  int cap_mac;
  PpoMicStep *mic;
  int cap_mic;
  PpoPtStep *pts;
  int cap_pts;
  int n_mac;
  int n_mic;
  int n_pts;
  int mic_overflow_cnt;
  int tier_bucket;         /* 0=Hard/anchor, 1=Ramped Expert, 2=Full Expert/Main, 3=ULTRA */
  int map_idx;             /* Map index for per-(tier, map, spawn) stratified advantage centering */
  uint8_t swap_spawns;     /* 0=Spawn0, 1=Spawn1 for spawn-parity stratified GRPO+GAE */
  SimResult res;
  int mac_hits[MAC_EXPERTS];
  int mic_hits[MIC_EXPERTS];
} PpoEpisode;

static inline bool ppo_ep_ensure_mac(PpoEpisode *ep, int need) {
  if (need <= ep->cap_mac) return true;
  int nc = ep->cap_mac > 0 ? ep->cap_mac * 2 : PPO_INIT_MAC_CAP;
  while (nc < need) nc *= 2;
  PpoMacStep *nb = (PpoMacStep *)realloc(ep->mac, sizeof(PpoMacStep) * (size_t)nc);
  if (!nb) return false;
  ep->mac = nb; ep->cap_mac = nc;
  return true;
}
static inline bool ppo_ep_ensure_mic(PpoEpisode *ep, int need) {
  if (need <= ep->cap_mic) return true;
  int nc = ep->cap_mic > 0 ? ep->cap_mic * 2 : PPO_INIT_MIC_CAP;
  while (nc < need) nc *= 2;
  PpoMicStep *nb = (PpoMicStep *)realloc(ep->mic, sizeof(PpoMicStep) * (size_t)nc);
  if (!nb) return false;
  ep->mic = nb; ep->cap_mic = nc;
  return true;
}
static inline bool ppo_ep_ensure_pts(PpoEpisode *ep, int need) {
  if (need <= ep->cap_pts) return true;
  int nc = ep->cap_pts > 0 ? ep->cap_pts * 2 : PPO_INIT_PTS_CAP;
  while (nc < need) nc *= 2;
  PpoPtStep *nb = (PpoPtStep *)realloc(ep->pts, sizeof(PpoPtStep) * (size_t)nc);
  if (!nb) return false;
  ep->pts = nb; ep->cap_pts = nc;
  return true;
}

typedef struct {
  float t_mac;
  float t_mic;
  float t_pt;
  float t_gate;
  float sigma_c;
  float clip_eps;
  float ent_coef;
  float vf_coef;
  float aux_coef;
  float l2_logit;
  float gamma_mac;
  float gamma_mic;
  float gae_lam;
  bool freeze_base;        /* true -> train ONLY PT_SCORER (1,489 params), base 96,472 frozen! */
  const float *ref_w;      /* optional L2-SP reference weights (AlphaStar-style anchor on base 96k params) */
  float sp_lambda;         /* L2-SP pull strength toward ref_w (0.0f = disabled) */
  bool freeze_mic;         /* true -> freeze Micro 32,096 params; train Macro + PT_SCORER! */
  bool freeze_mic_cfc;     /* true -> freeze ONLY MIC_CFC+MIC_RW (0% Top-2 flips!), train all 8 MIC_E0..7 MLPs at full LR! */
  bool freeze_mac;         /* true -> freeze Macro 64,376 params (zero ctx drift -> mathematically 0.00% Top-2 flips with freeze_mic_cfc!) */
  bool freeze_mac_cfc;     /* true -> freeze MAC_CFC + MAC_Router (15,496 params), train MAC_E0..7 at full LR */
  float lr_mac_mult;       /* Macro LR multiplier relative to lr_actor (default 1.0f) */
  float rhine_weight;      /* Optional training-only Rhine map weight (0.0f = uniform 20%/map; e.g. 0.35f = 35% Rhine!) */
} PpoHparams;

static float g_ppo_last_mac_kl = 0.0f;
static float g_ppo_last_mic_kl = 0.0f;
static float g_ppo_last_pt_kl  = 0.0f;

/* Helper: Masked categorical softmax + logprob + entropy */
static void ppo_masked_softmax(const float *scores, uint32_t mask, int n, float temp,
                               float *probs, float *entropy_out) {
  float mx = -1e30f;
  for (int i = 0; i < n; ++i) {
    if (mask & (1u << i)) {
      float z = scores[i] / temp;
      if (z > mx) mx = z;
    }
  }
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    if (mask & (1u << i)) {
      float z = coh2_clampf(scores[i] / temp - mx, -30.0f, 0.0f);
      probs[i] = expf(z);
      sum += probs[i];
    } else {
      probs[i] = 0.0f;
    }
  }
  float inv = (sum > 1e-12f) ? (1.0f / sum) : 0.0f;
  float ent = 0.0f;
  for (int i = 0; i < n; ++i) {
    probs[i] *= inv;
    if (probs[i] > 1e-9f) ent -= probs[i] * logf(probs[i]);
  }
  if (entropy_out) *entropy_out = ent;
}

static int ppo_sample_cat(const float *probs, uint32_t mask, int n, SimRng *rng) {
  float u = srng_f01(rng);
  float acc = 0.0f;
  int last = -1;
  for (int i = 0; i < n; ++i) {
    if (!(mask & (1u << i))) continue;
    last = i;
    acc += probs[i];
    if (u <= acc) return i;
  }
  return last;
}

/* Strictly bounded Ng et al. (1999) potential function Phi(s) for Side 0 (shared between mid-episode and terminal!) */
static float ppo_compute_phi(const SimState *st) {
  const Coh2Map *map = st->map;
  const SimPlayer *p0 = &st->p[0];
  const SimPlayer *p1 = &st->p[1];
  int vp_o = 0, vp_e = 0, fu_o = 0, fu_e = 0;
  for (int p = 0; p < map->n_pts; ++p) {
    if (map->pts[p].kind == PT_VICTORY) {
      if (st->pt_owner[p] == 0) vp_o++; else if (st->pt_owner[p] == 1) vp_e++;
    } else if (map->pts[p].kind == PT_FUEL) {
      if (st->pt_owner[p] == 0 && st->pt_in_supply[0][p]) fu_o++;
      else if (st->pt_owner[p] == 1 && st->pt_in_supply[1][p]) fu_e++;
    }
  }
  /* Bounded Progress Potential Phi(s) in ~[-6, +6]: guides dense step-by-step improvement without infinite farming! */
  float phi_vp = 0.006f * (p0->vp - p1->vp);  /* [-3.0 .. +3.0] */
  float phi_board = 0.30f * (float)(vp_o - vp_e) + 0.22f * (float)(fu_o - fu_e);
  float phi_eco = 0.65f * fminf(1.0f, p0->fuel_earned / 450.0f)
                + 0.20f * p0->tech_reached
                + ((p0->bldg_built[4] && (p0->faction == COH2_FAC_SOVIET || p0->med_tanks_built >= 1)) ? 0.30f : 0.0f)
                + 0.45f * fminf(3.0f, (float)p0->med_tanks_built)
                + 0.12f * fminf(4.0f, (float)p0->cmd_callins_done);
  float k_edge = (float)(p0->squads_killed - p0->squads_lost) + 2.2f * (float)(p0->vehicles_killed - p0->vehicles_lost);
  float phi_combat = 1.20f * coh2_fast_tanhf(k_edge / 10.0f)
                   + 0.60f * coh2_fast_tanhf((p0->dmg_dealt - p0->dmg_taken) / 6000.0f);
  return phi_vp + phi_board + phi_eco + phi_combat;
}

/* ============================================================================
   5. Stochastic PPO Rollout Runner (Dense Step-Level Credit Assignment!)
   ============================================================================ */
static void sim_run_match_ppo(const Coh2Map *map,
                              int fac0, const Coh2LnnMoeModel *m0, const Coh2PpoCritic *cr,
                              int fac1, int ctrl1, int diff1, const Coh2LnnMoeModel *m1,
                              uint64_t seed, bool swap_spawns, float expert_ramp,
                              const PpoHparams *hp, PpoEpisode *ep) {
  SimState st;
  sim_init_match(&st, map, fac0, CTRL_LNN_MOE, 0, m0, fac1, ctrl1, diff1, m1, seed, swap_spawns);
  st.expert_ramp = (expert_ramp > 0.0f && expert_ramp <= 1.0f) ? expert_ramp : 1.0f;
  int mic_p = st.model_micro_period;
  int mac_p = (mic_p > 4) ? mic_p : 4;

  ep->n_mac = 0;
  ep->n_mic = 0;
  ep->n_pts = 0;
  ep->mic_overflow_cnt = 0;
  ep->swap_spawns = swap_spawns ? 1 : 0;
  memset(ep->mac_hits, 0, sizeof(ep->mac_hits));
  memset(ep->mic_hits, 0, sizeof(ep->mic_hits));

  /* Bounded Telescoping Potential Phi(s) (Ng et al. 1999: ZERO stall/farm/suicide exploits!) */
  float prev_phi = 0.0f;
  int prev_su76 = 0;

  int last_mic_idx[SIM_MAX_SQUADS];
  float sq_pt_commit_sec[SIM_MAX_SQUADS];
  int sq_pt_commit_id[SIM_MAX_SQUADS], sq_pt_commit_ord[SIM_MAX_SQUADS];
  float sq_prev_dd[SIM_MAX_SQUADS], sq_prev_dt[SIM_MAX_SQUADS], sq_prev_cap[SIM_MAX_SQUADS];
  bool sq_was_alive[SIM_MAX_SQUADS], sq_was_veh[SIM_MAX_SQUADS];
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    last_mic_idx[i] = -1;
    sq_pt_commit_sec[i] = 0.0f; sq_pt_commit_id[i] = -1; sq_pt_commit_ord[i] = -1;
    sq_prev_dd[i] = sq_prev_dt[i] = sq_prev_cap[i] = 0.0f;
    sq_was_alive[i] = st.p[0].sq[i].alive;
    sq_was_veh[i] = st.p[0].sq[i].alive ? (COH2_UNITS[fac0][st.p[0].sq[i].unit_idx].is_vehicle != 0) : false;
  }
  int cur_mac_idx = -1;

  for (st.tick = 0; st.tick < SIM_MAX_TICKS; ++st.tick) {
    st.sim_sec = (float)st.tick * SIM_DT;
    if ((st.tick & 3) == 0) sim_update_supply(&st);
    sim_refresh_visibility(&st);

    SimPlayer *p0 = &st.p[0];

    /* Check squad deaths & spawns since previous tick (flush final combat/cap credit before marking done!) */
    for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
      if (sq_was_alive[i] && !p0->sq[i].alive) {
        if (last_mic_idx[i] >= 0) {
          float dd = p0->sq[i].sq_dmg_dealt - sq_prev_dd[i];
          float dt_k = p0->sq[i].sq_dmg_taken - sq_prev_dt[i];
          float dc = p0->sq[i].sq_cap_credit - sq_prev_cap[i];
          float r_fin = coh2_clampf((dd / 900.0f) - (dt_k / 2600.0f), -0.8f, 1.8f) + 0.35f * fminf(2.0f, dc);
          ep->mic[last_mic_idx[i]].reward += r_fin + (sq_was_veh[i] ? -1.00f : -0.45f);
          ep->mic[last_mic_idx[i]].done = 1;
        }
        last_mic_idx[i] = -1;
        sq_pt_commit_sec[i] = 0.0f; sq_pt_commit_id[i] = -1; sq_pt_commit_ord[i] = -1;
        sq_was_alive[i] = false;
      } else if (sq_was_alive[i] && p0->sq[i].alive && last_mic_idx[i] >= 0 &&
                 p0->sq[i].brain.h[0] == 0.0f && p0->sq[i].brain.h[1] == 0.0f &&
                 p0->sq[i].sq_dmg_dealt == 0.0f && p0->sq[i].sq_dmg_taken == 0.0f &&
                 (sq_prev_dd[i] > 0.0f || sq_prev_dt[i] > 0.0f || sq_prev_cap[i] > 0.0f)) {
        /* Same-tick death + respawn in the exact same squad slot -> close old chain cleanly! */
        ep->mic[last_mic_idx[i]].reward += (sq_was_veh[i] ? -1.00f : -0.45f);
        ep->mic[last_mic_idx[i]].done = 1;
        last_mic_idx[i] = -1;
        sq_pt_commit_sec[i] = 0.0f; sq_pt_commit_id[i] = -1; sq_pt_commit_ord[i] = -1;
        sq_prev_dd[i] = sq_prev_dt[i] = sq_prev_cap[i] = 0.0f;
        sq_was_veh[i] = (COH2_UNITS[fac0][p0->sq[i].unit_idx].is_vehicle != 0);
      } else if (!sq_was_alive[i] && p0->sq[i].alive) {
        last_mic_idx[i] = -1;
        sq_pt_commit_sec[i] = 0.0f; sq_pt_commit_id[i] = -1; sq_pt_commit_ord[i] = -1;
        sq_prev_dd[i] = p0->sq[i].sq_dmg_dealt;
        sq_prev_dt[i] = p0->sq[i].sq_dmg_taken;
        sq_prev_cap[i] = p0->sq[i].sq_cap_credit;
        sq_was_alive[i] = true;
        sq_was_veh[i] = (COH2_UNITS[fac0][p0->sq[i].unit_idx].is_vehicle != 0);
      }
    }

    /* Exact side-order alternation parity with sim_run_match_ramp (dec_first = st.tick & 1)! */
    int dec_first = (st.tick & 1);
    for (int si_d = 0; si_d < 2; ++si_d) {
      int dec_side = dec_first ^ si_d;
      if (dec_side == 1) {
        /* --- Side 1: Opponent (Built-in AI or Self-Play Model) --- */
        if (st.p[1].ctrl_type == CTRL_LNN_MOE) {
          if ((st.tick % mac_p) == 0) sim_model_macro_step(&st, 1, SIM_DT * (float)mac_p);
          if ((st.tick % mic_p) == 0) sim_model_micro_step(&st, 1, SIM_DT * (float)mic_p);
        } else {
          int exp_period = (st.expert_ramp > 0.0f && st.expert_ramp < 0.50f) ? 4 : 3;
          int period = (st.p[1].ai_diff >= AI_DIFF_ULTRA) ? 2 :
                       ((st.p[1].ai_diff == AI_DIFF_EXPERT) ? exp_period :
                       ((st.p[1].ai_diff == AI_DIFF_HARD) ? 4 :
                       ((st.p[1].ai_diff == AI_DIFF_STANDARD) ? 6 : 14)));
          if ((st.tick % period) == 0) sim_builtin_ai_step(&st, 1);
        }
        continue;
      }

      /* --- Side 0: Stochastic PPO Neural Model --- */
      if ((st.tick % mac_p) == 0) {
        float cur_phi = ppo_compute_phi(&st);
        float r_team = (cur_mac_idx >= 0) ? (0.35f * (cur_phi - prev_phi)) : 0.0f;
        if (p0->su76_built > prev_su76) {
          r_team -= 0.45f * (float)(p0->su76_built - prev_su76);
          prev_su76 = p0->su76_built;
        }
        prev_phi = cur_phi;
        if (cur_mac_idx >= 0) ep->mac[cur_mac_idx].reward += r_team;

        float dt_m = SIM_DT * (float)mac_p;
        float x[MAC_IN];
        SimMacroCtx mc;
        sim_build_macro_obs(&st, 0, x, &mc);

        float h_prev[MAC_H];
        memcpy(h_prev, p0->macro.h, sizeof(h_prev));
        Coh2MacroCache cache;
        float out[MAC_OUT];
        coh2_macro_forward_cache(m0, h_prev, x, dt_m, out, &cache);
        memcpy(p0->macro.h, cache.h_new, sizeof(cache.h_new));
        memcpy(p0->macro.last_out, out, sizeof(out));
        p0->macro.expert_hits[cache.e1]++; p0->macro.expert_hits[cache.e2]++; p0->macro.total_calls++;
        p0->moe_usage.mac_hits[cache.e1]++; p0->moe_usage.mac_hits[cache.e2]++; p0->moe_usage.mac_calls++;
        ep->mac_hits[cache.e1]++; ep->mac_hits[cache.e2]++;
        for (int k = 0; k < MAC_CTX_DIM; ++k) p0->ctx[k] = tanhf(out[25 + k]);

        float cin[PPO_CRITIC_MAC_IN];
        memcpy(cin, x, sizeof(float) * MAC_IN);
        memcpy(cin + MAC_IN, cache.h_new, sizeof(float) * MAC_H);
        float val_m = ppo_critic_eval(cr->w, PPO_CRITIC_MAC_IN, PPO_CRITIC_MAC_HID, cin, NULL, NULL);

        uint8_t g_mask = 0, g_act = 0;
        float logp_pri = 0.0f, logp_gate = 0.0f;
        static const float g_th[4] = { -0.25f, 0.55f, -0.25f, -0.25f };
        bool mac_det = hp->freeze_base || hp->freeze_mac;

        if (sim_macro_can_cmd_abil(&st, 0)) {
          float p = coh2_sigmoidf((out[22] - g_th[3]) / hp->t_gate);
          int a = mac_det ? (out[22] > g_th[3] ? 1 : 0) : ((srng_f01(&st.rng) < p) ? 1 : 0);
          g_mask |= (1u << 3); if (a) g_act |= (1u << 3);
          logp_gate += logf(a ? fmaxf(p, 1e-6f) : fmaxf(1.0f - p, 1e-6f));
          if (a) sim_try_commander_ability(&st, 0);
        }

        if (sim_macro_can_upgrade(&st, 0)) {
          float p = coh2_sigmoidf((out[21] - g_th[2]) / hp->t_gate);
          int a = mac_det ? (out[21] > g_th[2] ? 1 : 0) : ((srng_f01(&st.rng) < p) ? 1 : 0);
          g_mask |= (1u << 2); if (a) g_act |= (1u << 2);
          logp_gate += logf(a ? fmaxf(p, 1e-6f) : fmaxf(1.0f - p, 1e-6f));
          if (a) sim_macro_do_upgrade(&st, 0);
          else if (p0->muni >= 95.0f) sim_macro_do_muni_weapons(&st, 0);
        } else if (p0->muni >= 95.0f) {
          sim_macro_do_muni_weapons(&st, 0);
        }

        bool save_fuel = false;
        if (p0->fuel < 150.0f && p0->mp < 480.0f) {
          float p = coh2_sigmoidf((out[20] - g_th[1]) / hp->t_gate);
          int a = mac_det ? (out[20] > g_th[1] ? 1 : 0) : ((srng_f01(&st.rng) < p) ? 1 : 0);
          g_mask |= (1u << 1); if (a) g_act |= (1u << 1);
          logp_gate += logf(a ? fmaxf(p, 1e-6f) : fmaxf(1.0f - p, 1e-6f));
          save_fuel = (a != 0);
        }

        SimMacroCands cd;
        sim_macro_build_cands(&st, 0, out, &mc, save_fuel, &cd);
        int chosen_a = -1;
        bool train_primary = (!mac_det && cd.n_legal >= 2 && cd.afford_mask != 0);
        if (cd.n_legal == 1) {
          for (int a = 0; a < 19; ++a) if (cd.legal_mask & (1u << a)) { chosen_a = a; break; }
        } else if (train_primary) {
          float probs[19];
          ppo_masked_softmax(cd.scores, cd.legal_mask, 19, hp->t_mac, probs, NULL);
          chosen_a = ppo_sample_cat(probs, cd.legal_mask, 19, &st.rng);
          logp_pri = logf(fmaxf(probs[chosen_a], 1e-7f));
        } else if (cd.n_legal >= 2) {
          float best_sc = -1e9f;
          for (int a = 0; a < 19; ++a) {
            if ((cd.legal_mask & (1u << a)) && cd.scores[a] > best_sc) { best_sc = cd.scores[a]; chosen_a = a; }
          }
        }
        bool best_aff = (chosen_a >= 0) && ((cd.afford_mask & (1u << chosen_a)) != 0);
        if (best_aff) {
          if (chosen_a < 4) sim_try_start_building(&st, 0, chosen_a + 1);
          else sim_try_queue_unit(&st, 0, chosen_a - 4);
        }
        bool saving_big = (!best_aff && chosen_a >= 0 &&
                           (chosen_a < 4 || COH2_UNITS[p0->faction][chosen_a - 4].fuel >= 70.0f ||
                            (chosen_a == 5 && mc.role_cnt[ROLE_INF] < 2)));
        bool saving_heal = (p0->faction == COH2_FAC_GERMAN) && !p0->global_upg_heal &&
                           (st.sim_sec > 150.0f) && (mc.alive_sq >= 4) && (mc.role_cnt[ROLE_INF] >= 2) &&
                           (p0->muni >= 60.0f) && (p0->mp < 150.0f);
        p0->saving_big_mp = saving_big;
        p0->saving_heal_mp = saving_heal;

        p0->reinf_gate_open = (out[19] > -0.25f);
        if (sim_macro_can_reinforce(&st, 0, saving_big, saving_heal)) {
          float p = coh2_sigmoidf((out[19] - g_th[0]) / hp->t_gate);
          int a = mac_det ? (out[19] > g_th[0] ? 1 : 0) : ((srng_f01(&st.rng) < p) ? 1 : 0);
          g_mask |= (1u << 0); if (a) g_act |= (1u << 0);
          logp_gate += logf(a ? fmaxf(p, 1e-6f) : fmaxf(1.0f - p, 1e-6f));
          p0->reinf_gate_open = (a != 0);
          if (a) sim_macro_do_reinforce(&st, 0, saving_big, saving_heal);
        }

        if (ppo_ep_ensure_mac(ep, ep->n_mac + 1)) {
          cur_mac_idx = ep->n_mac++;
          PpoMacStep *ms = &ep->mac[cur_mac_idx];
          memcpy(ms->x, x, sizeof(x));
          memcpy(ms->h_prev, h_prev, sizeof(h_prev));
          ms->dt_sec = dt_m;
          ms->legal_mask = cd.legal_mask;
          ms->anti_armor_mask = cd.anti_armor_mask;
          memcpy(ms->sc_bias, cd.biases, sizeof(cd.biases));
          ms->seen_armor_flag = (mc.seen_armor > 0.1f) ? 1 : 0;
          ms->act_primary = train_primary ? (int8_t)chosen_a : -1;
          ms->gate_mask = mac_det ? 0 : g_mask;
          ms->gate_act = g_act;
          ms->old_logp_pri = logp_pri;
          ms->old_logp = logp_gate;
          ms->old_val = val_m;
          ms->reward = 0.0f;
          ms->adv = ms->ret = 0.0f;
          memset(ms->d_ctx_acc, 0, sizeof(ms->d_ctx_acc));
        }
      }

      if ((st.tick % mic_p) == 0) {
        float dt_i = SIM_DT * (float)mic_p;
        SimMicroFrame mf;
        sim_micro_begin_frame(&st, 0, &mf);
        for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
          SimMicroPrep mp;
          sim_micro_prepare_squad(&st, 0, i, &mf, &mp);
          if (mp.skip) {
            sq_pt_commit_sec[i] = 0.0f; sq_pt_commit_id[i] = -1; sq_pt_commit_ord[i] = -1;
            continue;
          }
          SimSquad *s = &p0->sq[i];
          const Coh2UnitSpec *u = &COH2_UNITS[p0->faction][s->unit_idx];

          float d_dd = s->sq_dmg_dealt - sq_prev_dd[i];
          float d_dt = s->sq_dmg_taken - sq_prev_dt[i];
          float d_cp = s->sq_cap_credit - sq_prev_cap[i];
          sq_prev_dd[i] = s->sq_dmg_dealt;
          sq_prev_dt[i] = s->sq_dmg_taken;
          sq_prev_cap[i] = s->sq_cap_credit;
          float r_loc = (d_dd / 900.0f) - (d_dt / 2600.0f) + 0.35f * d_cp;
          if (last_mic_idx[i] >= 0) ep->mic[last_mic_idx[i]].reward += r_loc;

          float h_prev[MIC_H];
          memcpy(h_prev, s->brain.h, sizeof(h_prev));
          Coh2MicroCache ic;
          float out[MIC_OUT];
          coh2_micro_forward_cache(m0, h_prev, mp.x, dt_i, out, &ic);
          memcpy(s->brain.h, ic.h_new, sizeof(ic.h_new));
          s->brain.last_e1 = ic.e1; s->brain.last_e2 = ic.e2;
          p0->moe_usage.mic_hits[ic.e1]++; p0->moe_usage.mic_hits[ic.e2]++; p0->moe_usage.mic_calls++;
          ep->mic_hits[ic.e1]++; ep->mic_hits[ic.e2]++;

          float cin[PPO_CRITIC_MIC_IN];
          memcpy(cin, mp.x, sizeof(float) * MIC_IN);
          memcpy(cin + MIC_IN, ic.h_new, sizeof(float) * MIC_H);
          float val_i = ppo_critic_eval(cr->w + PPO_CRITIC_MAC_P, PPO_CRITIC_MIC_IN, PPO_CRITIC_MIC_HID, cin, NULL, NULL);

          float logits[12], probs[12];
          for (int k = 0; k < 12; ++k) logits[k] = out[k] + mp.ord_bias[k];
          int ord = ORD_HOLD_COVER;
          float logp_i = 0.0f;
          bool mic_det = hp->freeze_base || hp->freeze_mic;
          if (mic_det) {
            float bl = -1e9f;
            for (int k = 0; k < 12; ++k) if ((mp.ord_mask & (1u << k)) && logits[k] > bl) { bl = logits[k]; ord = k; }
          } else {
            ppo_masked_softmax(logits, mp.ord_mask, 12, hp->t_mic, probs, NULL);
            ord = ppo_sample_cat(probs, mp.ord_mask, 12, &st.rng);
            if (ord < 0) ord = ORD_HOLD_COVER;
            logp_i = logf(fmaxf(probs[ord], 1e-7f));
          }

          uint8_t act_abil = 0;
          if (mp.abil_legal) {
            if (mic_det) {
              act_abil = (out[12] > 0.35f) ? 1 : 0;
            } else {
              float pa = coh2_sigmoidf((out[12] - 0.35f) / hp->t_gate);
              act_abil = (srng_f01(&st.rng) < pa) ? 1 : 0;
              logp_i += logf(act_abil ? fmaxf(pa, 1e-6f) : fmaxf(1.0f - pa, 1e-6f));
            }
          }

          uint8_t cont_act = (!mic_det && (ord == ORD_ATTACK_NEAR || ord == ORD_FLANK_LEFT || ord == ORD_FLANK_RIGHT)) ? 1 : 0;
          float c13 = out[13], c14 = out[14];
          if (cont_act) {
            float e13 = ppo_rand_gauss(&st.rng);
            float e14 = ppo_rand_gauss(&st.rng);
            c13 = out[13] + hp->sigma_c * e13;
            c14 = out[14] + hp->sigma_c * e14;
            logp_i += -0.5f * (e13 * e13 + e14 * e14) - 2.0f * logf(hp->sigma_c * 2.5066283f);
          }

          /* Differentiable PT_SCORER conditional point policy pi_point(p | ord, s) with physical 5.0s sticky commitment
             (invariant across 0.5s/1.0s/1.5s/2.0s micro periods; logs EXACTLY 1 PpoPtStep per stochastic draw, 0 during hold!) */
          int override_pt = -1;
          bool sampled_pt = false;
          SimPointCands pc;
          int chosen_ci = 0;
          float logp_pt = 0.0f;
          bool is_cap_ord = (!u->is_team_weapon && (ord == ORD_CAP_VP || ord == ORD_CAP_FUEL ||
                             ord == ORD_CAP_TERRITORY || ord == ORD_CAP_CUTOFF));
          if (is_cap_ord && hp->t_pt > 0.0f) {
            bool keep_commit = (sq_pt_commit_sec[i] > 1e-4f && sq_pt_commit_ord[i] == ord &&
                                sq_pt_commit_id[i] >= 0 && sq_pt_commit_id[i] < map->n_pts &&
                                st.pt_owner[sq_pt_commit_id[i]] != 0);
            if (keep_commit) {
              override_pt = sq_pt_commit_id[i];
              sq_pt_commit_sec[i] = fmaxf(0.0f, sq_pt_commit_sec[i] - dt_i);
            } else {
              sim_collect_point_cands(&st, 0, i, s->x, s->z, ord, &pc);
              if (pc.n >= 2) {
                uint32_t pm = (pc.n >= 32) ? 0xFFFFFFFFu : ((1u << pc.n) - 1u);
                float p_probs[SIM_MAX_PTS];
                ppo_masked_softmax(pc.total_sc, pm, pc.n, hp->t_pt, p_probs, NULL);
                chosen_ci = ppo_sample_cat(p_probs, pm, pc.n, &st.rng);
                if (chosen_ci < 0 || chosen_ci >= pc.n) chosen_ci = 0;
                override_pt = pc.pt_idx[chosen_ci];
                logp_pt = logf(fmaxf(p_probs[chosen_ci], 1e-7f));
                sampled_pt = true;
                sq_pt_commit_id[i] = override_pt;
                sq_pt_commit_ord[i] = ord;
                sq_pt_commit_sec[i] = fmaxf(0.0f, 5.0f - dt_i);
              } else if (pc.n == 1) {
                override_pt = pc.pt_idx[0];
                sq_pt_commit_id[i] = override_pt; sq_pt_commit_ord[i] = ord;
                sq_pt_commit_sec[i] = fmaxf(0.0f, 3.0f - dt_i);
              } else {
                override_pt = pc.fallback_pt;
                sq_pt_commit_sec[i] = 0.0f; sq_pt_commit_id[i] = -1;
              }
            }
          } else {
            sq_pt_commit_sec[i] = 0.0f; sq_pt_commit_id[i] = -1; sq_pt_commit_ord[i] = -1;
          }

          sim_micro_execute_squad_ex(&st, 0, i, &mf, &mp, ord, act_abil != 0,
                                     coh2_fast_tanhf(c13), coh2_sigmoidf(c14), override_pt);
          if (sampled_pt && s->target_pt != override_pt) {
            sq_pt_commit_sec[i] = 0.0f; sq_pt_commit_id[i] = -1;
          }

          /* Record PT_SCORER decision ONLY when squad actually committed to the chosen point (not combat-halted/HMG-flanked!) */
          int32_t pt_idx = -1;
          if (sampled_pt && s->target_pt == override_pt && ppo_ep_ensure_pts(ep, ep->n_pts + 1)) {
            pt_idx = ep->n_pts++;
            PpoPtStep *ps = &ep->pts[pt_idx];
            ps->n_cands = (uint8_t)pc.n;
            ps->chosen_ci = (uint8_t)chosen_ci;
            ps->old_logp_pt = logp_pt;
            memcpy(ps->base_sc, pc.base_sc, sizeof(float) * (size_t)pc.n);
            memcpy(ps->pf, pc.pf, sizeof(float) * (size_t)pc.n * PT_FEAT);
          }

          if (ppo_ep_ensure_mic(ep, ep->n_mic + 1)) {
            int idx = ep->n_mic++;
            PpoMicStep *is = &ep->mic[idx];
            memcpy(is->x, mp.x, sizeof(mp.x));
            memcpy(is->h_prev, h_prev, sizeof(h_prev));
            is->dt_sec = dt_i;
            is->sq_slot = (int16_t)i;
            is->prev_step_idx = last_mic_idx[i];
            is->macro_step_idx = cur_mac_idx;
            is->pt_step_idx = pt_idx;
            is->ord_mask = mp.ord_mask;
            memcpy(is->ord_bias, mp.ord_bias, sizeof(mp.ord_bias));
            is->act_ord = (int8_t)ord;
            is->abil_legal = mp.abil_legal ? 1 : 0;
            is->act_abil = act_abil;
            is->cont_active = cont_act;
            is->act_c13 = c13; is->act_c14 = c14;
            is->old_logp = logp_i;
            is->old_val = val_i;
            is->reward = 0.0f;
            is->adv = is->ret = 0.0f;
            is->done = 0;
            last_mic_idx[i] = idx;
          } else {
            ep->mic_overflow_cnt++;
          }
        }
      }
    }

    sim_step_combat_and_world(&st);

    if (sim_check_terminal(&st)) break;
  }
  if (st.end_reason == SIM_END_ONGOING) {
    st.end_reason = SIM_END_TRUNCATED;
    st.sim_sec = SIM_MAX_TICKS * SIM_DT;
  }

  /* Refresh supply & visibility BEFORE terminal Phi(s_T) and bootstrap V(s_T) (fixes stale-supply potential!) */
  sim_update_supply(&st);
  sim_refresh_visibility(&st);

  /* Strictly Non-Negative Win-Dominant Terminal Score (ZERO cowardice/stalling incentive under gamma < 1!):
     0-500 stomp loss -> 0.0 | close 0-50 loss -> ~5.4 | close 50-0 win -> ~21.6 | fast 500-0 win -> ~27.0! */
  SimPlayer *p0 = &st.p[0], *p1 = &st.p[1];
  bool truncated = (st.end_reason == SIM_END_TRUNCATED);
  float vp_norm = coh2_clampf((p0->vp - p1->vp) / SIM_START_VP, -1.0f, 1.0f); /* [-1..+1] */
  float vp01 = 0.5f * (vp_norm + 1.0f);                                        /* [0..1]   */
  float term_r = (st.winner < 0)
                 ? (6.0f * vp01)
                 : ((st.winner == 0)
                    ? (18.0f + 6.0f * vp01 + 3.0f * (1.0f - st.sim_sec / ((float)SIM_MAX_TICKS * SIM_DT)))
                    : (6.0f * vp01));
  if (p0->bldg_hp[0] <= 0.0f) term_r = fmaxf(0.0f, term_r - 1.5f);
  float fin_phi = ppo_compute_phi(&st);
  if (cur_mac_idx >= 0) {
    ep->mac[cur_mac_idx].reward += term_r + 0.35f * (fin_phi - prev_phi);
  }

  /* Propagate dense team progress + strictly NON-NEGATIVE match outcome credit ONCE to ALL Micro chains!
     Never penalizes dying early in a losing match (fixes cowardice/retreat bias!), strongly rewards winning & close VP fights! */
  float mic_per_mac = fmaxf(1.0f, (float)mac_p / (float)mic_p);
  float team_blend = 0.40f / mic_per_mac;
  float mic_term_bonus = (st.winner < 0)
                         ? (2.0f * vp01)
                         : ((st.winner == 0) ? (6.5f + 2.0f * vp01) : (2.0f * vp01));
  for (int i = 0; i < ep->n_mic; ++i) {
    int mi = ep->mic[i].macro_step_idx;
    if (mi >= 0 && mi < ep->n_mac - 1) {
      ep->mic[i].reward += team_blend * coh2_clampf(ep->mac[mi].reward, -2.5f, 2.5f);
    }
    if (ep->mic[i].done) {
      ep->mic[i].reward += 0.50f * mic_term_bonus;
    }
  }
  float term_mac_v = 0.0f;
  if (truncated && ep->n_mac > 0) {
    float x_end[MAC_IN];
    SimMacroCtx mc_end;
    sim_build_macro_obs(&st, 0, x_end, &mc_end);
    Coh2MacroCache mc_term;
    float out_end[MAC_OUT];
    coh2_macro_forward_cache(m0, p0->macro.h, x_end, SIM_DT * (float)mac_p, out_end, &mc_term);
    for (int k = 0; k < MAC_CTX_DIM; ++k) p0->ctx[k] = tanhf(out_end[25 + k]);
    float cin_end[PPO_CRITIC_MAC_IN];
    memcpy(cin_end, x_end, sizeof(float) * MAC_IN);
    memcpy(cin_end + MAC_IN, mc_term.h_new, sizeof(float) * MAC_H);
    term_mac_v = ppo_critic_eval(cr->w, PPO_CRITIC_MAC_IN, PPO_CRITIC_MAC_HID, cin_end, NULL, NULL);
  }
  float sq_term_nv[SIM_MAX_SQUADS];
  memset(sq_term_nv, 0, sizeof(sq_term_nv));
  SimMicroFrame mf_end;
  if (truncated) sim_micro_begin_frame(&st, 0, &mf_end);
  for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
    if (last_mic_idx[i] >= 0) {
      float dd = p0->sq[i].sq_dmg_dealt - sq_prev_dd[i];
      float dt_k = p0->sq[i].sq_dmg_taken - sq_prev_dt[i];
      float dc = p0->sq[i].sq_cap_credit - sq_prev_cap[i];
      float r_fin = coh2_clampf((dd / 850.0f) - (dt_k / 3400.0f), -0.8f, 1.8f) + 0.20f * fminf(2.0f, dc);
      /* Apply exact squad death penalty if squad died on the final simulation tick! */
      if (sq_was_alive[i] && !p0->sq[i].alive) {
        r_fin += sq_was_veh[i] ? -0.45f : -0.15f;
      }
      ep->mic[last_mic_idx[i]].reward += r_fin + mic_term_bonus;
      if (truncated && p0->sq[i].alive) {
        SimMicroPrep mp_end;
        sim_micro_prepare_squad_ex(&st, 0, i, &mf_end, &mp_end, false);
        Coh2MicroCache ic_end;
        float out_iend[MIC_OUT];
        coh2_micro_forward_cache(m0, p0->sq[i].brain.h, mp_end.x, SIM_DT * (float)mic_p, out_iend, &ic_end);
        float cin_iend[PPO_CRITIC_MIC_IN];
        memcpy(cin_iend, mp_end.x, sizeof(float) * MIC_IN);
        memcpy(cin_iend + MIC_IN, ic_end.h_new, sizeof(float) * MIC_H);
        ep->mic[last_mic_idx[i]].done = 0;
        sq_term_nv[i] = ppo_critic_eval(cr->w + PPO_CRITIC_MAC_P, PPO_CRITIC_MIC_IN, PPO_CRITIC_MIC_HID, cin_iend, NULL, NULL);
      } else {
        ep->mic[last_mic_idx[i]].done = 1;
      }
    }
  }

  /* Compute exact Macro GAE (bootstraps terminal value V(s_T) on time-limit truncation!) */
  float gae = 0.0f, next_v = truncated ? term_mac_v : 0.0f;
  for (int t = ep->n_mac - 1; t >= 0; --t) {
    float delta = ep->mac[t].reward + hp->gamma_mac * next_v - ep->mac[t].old_val;
    gae = delta + hp->gamma_mac * hp->gae_lam * gae;
    ep->mac[t].adv = gae;
    ep->mac[t].ret = gae + ep->mac[t].old_val;
    next_v = ep->mac[t].old_val;
  }

  /* Compute exact Per-Squad Linked-Chain Micro GAE (bootstraps alive squads on truncation!) */
  float sq_gae[SIM_MAX_SQUADS], sq_nv[SIM_MAX_SQUADS];
  memset(sq_gae, 0, sizeof(sq_gae));
  memcpy(sq_nv, sq_term_nv, sizeof(sq_nv));
  for (int i = ep->n_mic - 1; i >= 0; --i) {
    PpoMicStep *ms = &ep->mic[i];
    int sq = ms->sq_slot;
    float nv = ms->done ? 0.0f : sq_nv[sq];
    float pg = ms->done ? 0.0f : sq_gae[sq];
    float delta = ms->reward + hp->gamma_mic * nv - ms->old_val;
    float g = delta + hp->gamma_mic * hp->gae_lam * pg;
    ms->adv = g;
    ms->ret = g + ms->old_val;
    sq_gae[sq] = g;
    sq_nv[sq] = ms->old_val;
  }

  /* Populate SimResult summary */
  memset(&ep->res, 0, sizeof(ep->res));
  ep->res.winner = st.winner;
  ep->res.end_reason = st.end_reason;
  ep->res.sim_sec = st.sim_sec;
  ep->res.vp[0] = p0->vp; ep->res.vp[1] = p1->vp;
  ep->res.squads_killed[0] = p0->squads_killed;
  ep->res.squads_lost[0] = p0->squads_lost;
  ep->res.vehicles_killed[0] = p0->vehicles_killed;
  ep->res.med_tanks_built[0] = p0->med_tanks_built;
  ep->res.tech_reached[0] = p0->tech_reached;
  ep->res.fuel_earned[0] = p0->fuel_earned;
  ep->res.moe_balance[0] = coh2_moe_balance_score(&p0->moe_usage);
}

/* ============================================================================
   6. Multi-Threaded PPO Rollout + Exact Backprop Epoch Update Engine
   ============================================================================ */
typedef struct {
  const Coh2Map *maps;
  int n_maps;
  int faction;
  int opp_ctrl;
  int opp_diff;
  float opp_hard_mix;      /* fraction of episodes vs diff-1 (or Expert when training ULTRA!) */
  float expert_ramp;
  const Coh2LnnMoeModel *model;
  const Coh2LnnMoeModel *opp_model;
  const Coh2LnnMoeModel *hof_pool;
  int hof_count;
  bool use_expert_anchor;
  const Coh2PpoCritic *critic;
  PpoHparams hp;
  uint64_t iter_seed;
  int batch_eps;
  PpoEpisode *eps;
  volatile LONG next_ep;
} PpoRolloutJob;

static DWORD WINAPI ppo_rollout_worker(LPVOID arg) {
  PpoRolloutJob *j = (PpoRolloutJob *)arg;
  int opp_fac = 1 - j->faction;
  for (;;) {
    LONG ei = InterlockedIncrement(&j->next_ep) - 1;
    if (ei >= j->batch_eps) break;
    int map_idx;
    bool swap;
    int slot10;
    if (j->hp.rhine_weight > 0.001f && j->n_maps >= 2) {
      /* Deterministic stratified Rhine-weighted training allocation with exact 50/50 Spawn0/Spawn1 per map! */
      int k_rh = (int)roundf(coh2_clampf(j->hp.rhine_weight, 0.20f, 0.70f) * 20.0f);
      if (k_rh < 4) k_rh = 4;
      if (k_rh > 14) k_rh = 14;
      int grp = (int)(ei / 20);
      int pos = (int)(ei % 20);
      if (pos < k_rh) {
        map_idx = 0;
        int occ = grp * k_rh + pos;
        swap = ((occ & 1) != 0);
      } else {
        int non_rh_per_grp = 20 - k_rh;
        int global_nr = grp * non_rh_per_grp + (pos - k_rh);
        int nm_other = j->n_maps - 1;
        map_idx = 1 + (global_nr % nm_other);
        int occ = global_nr / nm_other;
        swap = ((occ & 1) != 0);
      }
      slot10 = (int)(ei % 10);
    } else {
      map_idx = (int)((ei + (LONG)(j->iter_seed % (uint64_t)j->n_maps)) % j->n_maps);
      int blk = (int)(ei / j->n_maps);
      int slot20 = blk % 20;
      slot10 = slot20 % 10;
      /* Exact 50/50 Spawn0/Spawn1 orthogonal to BOTH map_idx AND odd-width tier buckets (e.g. 50/30/20 bridge)! */
      swap = (((slot20 / 10) ^ (slot10 & 1)) != 0);
    }
    uint64_t mseed = j->iter_seed ^ ((uint64_t)(ei + 1) * 0x9e3779b97f4a7c15ULL);

    int oc = j->opp_ctrl;
    int od = j->opp_diff;
    float use_ramp = j->expert_ramp;
    int bucket = 2; /* 0=Hard/anchor, 1=Ramped Expert, 2=Full Expert/Main, 3=ULTRA */
    const Coh2LnnMoeModel *om = j->opp_model;
    if (oc == CTRL_LNN_MOE) {
      if (j->use_expert_anchor && (ei % 4 == 3)) { oc = CTRL_BUILTIN_AI; od = AI_DIFF_EXPERT; om = NULL; bucket = 0; }
      else if (j->hof_count > 0 && (ei % 4 == 2)) { om = &j->hof_pool[srng_mix64(mseed) % (uint64_t)j->hof_count]; bucket = 1; }
    } else if (od == AI_DIFF_EXPERT && j->expert_ramp < 0.0f) {
      /* Structured Fixed Expert Mixture (Astra P1-5):
         expert_ramp == -1.0f -> 60% Full 100% Expert + 20% 75%-3tick + 20% Hard!
         expert_ramp <= -2.0f -> bridge_ramp = -(expert_ramp + 2.0f) >= 0.55f (ALWAYS 3-tick!):
                                 50% bridge-3tick + 30% Full 100% Expert + 20% Hard!
         Use slot10 = (ei / n_maps) % 10 with 20-block spawn parity -> exact 50/50 Spawn0/Spawn1 in EVERY bucket! */
      if (j->expert_ramp <= -2.0f) {
        float br = fmaxf(0.55f, fminf(0.95f, -(j->expert_ramp + 2.0f)));
        if (slot10 < 3)      { od = AI_DIFF_EXPERT; use_ramp = 1.00f; bucket = 2; }
        else if (slot10 < 8) { od = AI_DIFF_EXPERT; use_ramp = br;    bucket = 1; }
        else                 { od = AI_DIFF_HARD;   use_ramp = 1.00f; bucket = 0; }
      } else {
        if (slot10 < 6)      { od = AI_DIFF_EXPERT; use_ramp = 1.00f; bucket = 2; }
        else if (slot10 < 8) { od = AI_DIFF_EXPERT; use_ramp = 0.75f; bucket = 1; }
        else                 { od = AI_DIFF_HARD;   use_ramp = 1.00f; bucket = 0; }
      }
    } else if (j->opp_hard_mix > 0.0f && od > 0) {
      int thresh = (int)(j->opp_hard_mix * 100.0f);
      if ((int)((ei * 37) % 100) < thresh) { od = od - 1; bucket = 0; }
      else { bucket = (od >= AI_DIFF_ULTRA) ? 3 : 2; }
    } else {
      bucket = (od >= AI_DIFF_ULTRA) ? 3 : ((od == AI_DIFF_EXPERT && use_ramp < 0.999f) ? 1 : 2);
    }

    j->eps[ei].tier_bucket = bucket;
    j->eps[ei].map_idx = map_idx;
    j->eps[ei].swap_spawns = swap ? 1 : 0;
    sim_run_match_ppo(&j->maps[map_idx], j->faction, j->model, j->critic,
                      opp_fac, oc, od, om, mseed, swap, use_ramp, &j->hp, &j->eps[ei]);
  }
  return 0;
}

typedef struct {
  const Coh2LnnMoeModel *model;
  const Coh2PpoCritic *critic;
  PpoEpisode *eps;
  int batch_eps;
  const int *ep_perm;
  int mb_start;
  int mb_end;
  PpoHparams hp;
  float inv_n_mac;
  float inv_n_pri;
  float inv_n_gate;
  float inv_n_mic;
  float inv_n_pt;
  float f_mac[MAC_EXPERTS];
  float f_mic[MIC_EXPERTS];
  volatile LONG next_ep;
  /* Per-thread accumulated grads (allocated per worker, reduced on main thread) */
  float *t_grad_actor[32];
  float *t_grad_critic[32];
  double t_mac_kl_sum[32];
  double t_mic_kl_sum[32];
  double t_pt_kl_sum[32];
  double t_ent_sum[32];
  double t_vloss_sum[32];
  LONG t_mac_steps[32];
  LONG t_mic_steps[32];
  LONG t_pt_steps[32];
  float t_max_abs_lr[32];
  LONG t_clip_cnt[32];
  volatile LONG next_tid;
} PpoUpdateJob;

static DWORD WINAPI ppo_update_worker(LPVOID arg) {
  PpoUpdateJob *j = (PpoUpdateJob *)arg;
  int tid = (int)(InterlockedIncrement(&j->next_tid) - 1);
  float *ga = j->t_grad_actor[tid];
  float *gc = j->t_grad_critic[tid];
  memset(ga, 0, sizeof(float) * COH2_LNN_MOE_PARAMS);
  memset(gc, 0, sizeof(float) * PPO_CRITIC_TOTAL_P);
  double mac_kl_s = 0.0, mic_kl_s = 0.0, pt_kl_s = 0.0, ent_s = 0.0, vl_s = 0.0;
  LONG mac_step_cnt = 0, mic_step_cnt = 0, pt_step_cnt = 0, clip_cnt = 0;
  float max_abs_lr = 0.0f;

  static const float g_th[4] = { -0.25f, 0.55f, -0.25f, -0.25f };
  const PpoHparams *hp = &j->hp;
  float (*mac_ctx)[MAC_CTX_DIM] = NULL;
  int mac_ctx_cap = 0;

  for (;;) {
    LONG ki = InterlockedIncrement(&j->next_ep) - 1;
    if (j->mb_start + ki >= j->mb_end) break;
    int ei = j->ep_perm ? j->ep_perm[j->mb_start + ki] : (int)(j->mb_start + ki);
    PpoEpisode *ep = &j->eps[ei];
    if (ep->n_mac > mac_ctx_cap) {
      int nc = ep->n_mac + 256;
      float (*nb)[MAC_CTX_DIM] = (float (*)[MAC_CTX_DIM])realloc(mac_ctx, sizeof(float) * MAC_CTX_DIM * (size_t)nc);
      if (!nb) break;
      mac_ctx = nb; mac_ctx_cap = nc;
    }

    /* --- 0. TRUE RECURRENT FORWARD REPLAY (recomputes Macro h_prev, Macro->Micro ctx & Micro h_prev under current weights!) --- */
    float cur_mac_h[MAC_H];
    memset(cur_mac_h, 0, sizeof(cur_mac_h));
    for (int t = 0; t < ep->n_mac; ++t) {
      PpoMacStep *ms = &ep->mac[t];
      memcpy(ms->h_prev, cur_mac_h, sizeof(cur_mac_h));
      Coh2MacroCache mc_fwd;
      float out_fwd[MAC_OUT];
      coh2_macro_forward_cache(j->model, cur_mac_h, ms->x, ms->dt_sec, out_fwd, &mc_fwd);
      memcpy(cur_mac_h, mc_fwd.h_new, sizeof(cur_mac_h));
      for (int k = 0; k < MAC_CTX_DIM; ++k) mac_ctx[t][k] = tanhf(out_fwd[25 + k]);
      memset(ms->d_ctx_acc, 0, sizeof(ms->d_ctx_acc));
    }
    float sq_cur_h[SIM_MAX_SQUADS][MIC_H];
    memset(sq_cur_h, 0, sizeof(sq_cur_h));
    for (int i = 0; i < ep->n_mic; ++i) {
      PpoMicStep *ms = &ep->mic[i];
      int sq = ms->sq_slot;
      if (ms->prev_step_idx < 0) memset(sq_cur_h[sq], 0, sizeof(sq_cur_h[sq]));
      if (ms->macro_step_idx >= 0 && ms->macro_step_idx < ep->n_mac) {
        for (int k = 0; k < MAC_CTX_DIM; ++k) ms->x[31 + k] = mac_ctx[ms->macro_step_idx][k];
      }
      memcpy(ms->h_prev, sq_cur_h[sq], sizeof(sq_cur_h[sq]));
      Coh2MicroCache ic_fwd;
      float out_ifwd[MIC_OUT];
      coh2_micro_forward_cache(j->model, sq_cur_h[sq], ms->x, ms->dt_sec, out_ifwd, &ic_fwd);
      memcpy(sq_cur_h[sq], ic_fwd.h_new, sizeof(sq_cur_h[sq]));
    }

    /* --- 1. MICRO + DIFFERENTIABLE PT_SCORER PASS (Reverse Per-Squad BPTT + Exact PPO-Clip + Switch-MoE + Critic!) --- */
    float sq_dh_next[SIM_MAX_SQUADS][MIC_H];
    memset(sq_dh_next, 0, sizeof(sq_dh_next));
    for (int i = ep->n_mic - 1; i >= 0; --i) {
      const PpoMicStep *ms = &ep->mic[i];
      int sq = ms->sq_slot;
      if (ms->done) memset(sq_dh_next[sq], 0, sizeof(sq_dh_next[sq]));

      Coh2MicroCache ic;
      float out[MIC_OUT];
      coh2_micro_forward_cache(j->model, ms->h_prev, ms->x, ms->dt_sec, out, &ic);

      /* Critic value loss */
      float cin[PPO_CRITIC_MIC_IN], cs1[PPO_CRITIC_MIC_HID], chid[PPO_CRITIC_MIC_HID];
      memcpy(cin, ms->x, sizeof(float) * MIC_IN);
      memcpy(cin + MIC_IN, ic.h_new, sizeof(float) * MIC_H);
      float val = ppo_critic_eval(j->critic->w + PPO_CRITIC_MAC_P, PPO_CRITIC_MIC_IN, PPO_CRITIC_MIC_HID, cin, cs1, chid);
      float verr = val - ms->ret;
      vl_s += (double)(0.5f * verr * verr);
      float dv = hp->vf_coef * j->inv_n_mic * coh2_clampf(verr, -12.0f, 12.0f);
      ppo_critic_backward(j->critic->w + PPO_CRITIC_MAC_P, gc + PPO_CRITIC_MAC_P,
                          PPO_CRITIC_MIC_IN, PPO_CRITIC_MIC_HID, cin, cs1, chid, dv);

      /* 1a. Differentiable PT_SCORER Conditional Target-Point Policy pi_point(p | ord, s) */
      float d_h_pt[MIC_H];
      memset(d_h_pt, 0, sizeof(d_h_pt));
      if (ms->pt_step_idx >= 0 && ms->pt_step_idx < ep->n_pts && hp->t_pt > 0.0f && j->inv_n_pt > 0.0f) {
        const PpoPtStep *ps = &ep->pts[ms->pt_step_idx];
        int nc = (int)ps->n_cands;
        Coh2PtCache ptc[SIM_MAX_PTS];
        float res_pt[SIM_MAX_PTS], tot_sc[SIM_MAX_PTS], probs_pt[SIM_MAX_PTS];
        for (int c = 0; c < nc; ++c) {
          res_pt[c] = coh2_point_score_forward_cache(j->model, ic.h_new, ps->pf[c], &ptc[c]);
          tot_sc[c] = ps->base_sc[c] + res_pt[c];
        }
        uint32_t pm = (nc >= 32) ? 0xFFFFFFFFu : ((1u << nc) - 1u);
        float ent_pt = 0.0f;
        ppo_masked_softmax(tot_sc, pm, nc, hp->t_pt, probs_pt, &ent_pt);
        float new_logp_pt = logf(fmaxf(probs_pt[ps->chosen_ci], 1e-7f));
        float raw_lr_pt = new_logp_pt - ps->old_logp_pt;
        if (fabsf(raw_lr_pt) > max_abs_lr) max_abs_lr = fabsf(raw_lr_pt);
        float log_r_pt = coh2_clampf(raw_lr_pt, -5.0f, 5.0f);
        float ratio_pt = expf(log_r_pt);
        float kl_lr_pt = coh2_clampf(raw_lr_pt, -1.5f, 1.5f);
        pt_kl_s += (double)(0.5f * kl_lr_pt * kl_lr_pt);
        pt_step_cnt++;
        if (hp->freeze_base) ent_s += (double)ent_pt;
        bool clip_pt = false;
        float d_logp_pt = ppo_dual_clip_dlogp(ratio_pt, ms->adv, hp->clip_eps, 3.0f, j->inv_n_pt, &clip_pt);
        if (clip_pt) clip_cnt++;
        float ent_w_pt = hp->ent_coef * j->inv_n_pt / hp->t_pt;
        for (int c = 0; c < nc; ++c) {
          float ind = (c == (int)ps->chosen_ci) ? 1.0f : 0.0f;
          float d_sc = d_logp_pt * (ind - probs_pt[c]) / hp->t_pt
                     + hp->l2_logit * j->inv_n_pt * res_pt[c];
          if (probs_pt[c] > 1e-7f) d_sc += ent_w_pt * probs_pt[c] * (logf(probs_pt[c]) + ent_pt);
          coh2_point_score_backward(j->model, &ptc[c], d_sc, ga, (hp->freeze_base || hp->freeze_mic) ? NULL : d_h_pt);
        }
      }

      if (hp->freeze_base || hp->freeze_mic) continue;

      /* 1b. Micro Tactical Order + Ability + Continuous Focus/Range PPO Surrogate */
      float logits[12], probs[12], ent_ord = 0.0f;
      for (int k = 0; k < 12; ++k) logits[k] = out[k] + ms->ord_bias[k];
      ppo_masked_softmax(logits, ms->ord_mask, 12, hp->t_mic, probs, &ent_ord);
      float new_logp = logf(fmaxf(probs[ms->act_ord], 1e-7f));
      float ent_tot = ent_ord;

      float pa = 0.5f, za = 0.0f;
      if (ms->abil_legal) {
        za = (out[12] - 0.35f) / hp->t_gate;
        pa = coh2_sigmoidf(za);
        new_logp += logf(ms->act_abil ? fmaxf(pa, 1e-6f) : fmaxf(1.0f - pa, 1e-6f));
        if (pa > 1e-6f && pa < 1.0f - 1e-6f) ent_tot += -(pa * logf(pa) + (1.0f - pa) * logf(1.0f - pa));
      }
      if (ms->cont_active) {
        float d13 = (ms->act_c13 - out[13]) / hp->sigma_c;
        float d14 = (ms->act_c14 - out[14]) / hp->sigma_c;
        new_logp += -0.5f * (d13 * d13 + d14 * d14) - 2.0f * logf(hp->sigma_c * 2.5066283f);
      }

      float raw_lr_m = new_logp - ms->old_logp;
      if (fabsf(raw_lr_m) > max_abs_lr) max_abs_lr = fabsf(raw_lr_m);
      float log_r = coh2_clampf(raw_lr_m, -5.0f, 5.0f);
      float ratio = expf(log_r);
      float kl_lr = coh2_clampf(raw_lr_m, -1.5f, 1.5f);
      mic_kl_s += (double)(0.5f * kl_lr * kl_lr);
      ent_s += (double)ent_tot;
      mic_step_cnt++;

      bool clipped = false;
      float d_logp = ppo_dual_clip_dlogp(ratio, ms->adv, hp->clip_eps, 3.0f, j->inv_n_mic, &clipped);
      if (clipped) clip_cnt++;

      float d_out[MIC_OUT];
      for (int k = 0; k < MIC_OUT; ++k) d_out[k] = hp->l2_logit * j->inv_n_mic * out[k];

      float ent_w = hp->ent_coef * j->inv_n_mic / hp->t_mic;
      for (int k = 0; k < 12; ++k) {
        if (!(ms->ord_mask & (1u << k))) continue;
        float ind = (k == ms->act_ord) ? 1.0f : 0.0f;
        d_out[k] += d_logp * (ind - probs[k]) / hp->t_mic;
        if (probs[k] > 1e-7f) d_out[k] += ent_w * probs[k] * (logf(probs[k]) + ent_ord);
      }
      if (ms->abil_legal) {
        float y = ms->act_abil ? 1.0f : 0.0f;
        d_out[12] += d_logp * (y - pa) / hp->t_gate;
        d_out[12] += (hp->ent_coef * j->inv_n_mic / hp->t_gate) * pa * (1.0f - pa) * za;
      }
      if (ms->cont_active) {
        float inv_v = 1.0f / (hp->sigma_c * hp->sigma_c);
        d_out[13] += d_logp * (ms->act_c13 - out[13]) * inv_v;
        d_out[14] += d_logp * (ms->act_c14 - out[14]) * inv_v;
      }

      float aux_g[MIC_EXPERTS];
      float rp[MIC_EXPERTS], rmx = -1e30f, rsum = 0.0f;
      for (int e = 0; e < MIC_EXPERTS; ++e) if (ic.rlog[e] > rmx) rmx = ic.rlog[e];
      for (int e = 0; e < MIC_EXPERTS; ++e) { rp[e] = expf(coh2_clampf(ic.rlog[e] - rmx, -20.0f, 0.0f)); rsum += rp[e]; }
      float rinv = 1.0f / (rsum + 1e-9f), dot_pf = 0.0f;
      for (int e = 0; e < MIC_EXPERTS; ++e) { rp[e] *= rinv; dot_pf += rp[e] * j->f_mic[e]; }
      float asc = hp->aux_coef * (float)MIC_EXPERTS * j->inv_n_mic;
      for (int e = 0; e < MIC_EXPERTS; ++e) aux_g[e] = asc * rp[e] * (j->f_mic[e] - dot_pf);

      /* Combine recurrent BPTT gradient + end-to-end PT_SCORER hidden-state gradient! */
      float dh_in[MIC_H];
      for (int h = 0; h < MIC_H; ++h) dh_in[h] = sq_dh_next[sq][h] + d_h_pt[h];
      float dh_prev[MIC_H], dx_ctx[MAC_CTX_DIM] = {0};
      coh2_micro_backward(j->model, &ic, d_out, dh_in, aux_g, ga, dh_prev,
                          (ms->macro_step_idx >= 0) ? dx_ctx : NULL);

      for (int h = 0; h < MIC_H; ++h) sq_dh_next[sq][h] = coh2_clampf(dh_prev[h] * 0.85f, -2.0f, 2.0f);

      if (ms->macro_step_idx >= 0 && ms->macro_step_idx < ep->n_mac) {
        for (int k = 0; k < MAC_CTX_DIM; ++k) ep->mac[ms->macro_step_idx].d_ctx_acc[k] += dx_ctx[k];
      }
    }

    /* --- 2. MACRO PASS (Reverse BPTT + Exact PPO-Clip + Switch-MoE + Critic + Ctx Backprop!) --- */
    float mac_dh_next[MAC_H];
    memset(mac_dh_next, 0, sizeof(mac_dh_next));
    for (int t = ep->n_mac - 1; t >= 0; --t) {
      const PpoMacStep *ms = &ep->mac[t];
      Coh2MacroCache mc;
      float out[MAC_OUT];
      coh2_macro_forward_cache(j->model, ms->h_prev, ms->x, ms->dt_sec, out, &mc);

      float cin[PPO_CRITIC_MAC_IN], cs1[PPO_CRITIC_MAC_HID], chid[PPO_CRITIC_MAC_HID];
      memcpy(cin, ms->x, sizeof(float) * MAC_IN);
      memcpy(cin + MAC_IN, mc.h_new, sizeof(float) * MAC_H);
      float val = ppo_critic_eval(j->critic->w, PPO_CRITIC_MAC_IN, PPO_CRITIC_MAC_HID, cin, cs1, chid);
      float verr = val - ms->ret;
      vl_s += (double)(0.5f * verr * verr);
      float dv = hp->vf_coef * j->inv_n_mac * coh2_clampf(verr, -12.0f, 12.0f);
      ppo_critic_backward(j->critic->w, gc, PPO_CRITIC_MAC_IN, PPO_CRITIC_MAC_HID, cin, cs1, chid, dv);

      if (hp->freeze_base || hp->freeze_mac) continue;

      float sig_tech = coh2_sigmoidf(out[23]);
      float sig_arm = coh2_sigmoidf(out[24]);
      float tech_shift = 1.5f * sig_tech;
      float armor_shift = ms->seen_armor_flag ? (1.5f * sig_arm) : 0.0f;
      float scores[19], probs[19], ent_pri = 0.0f;
      if (ms->act_primary >= 0) {
        for (int a = 0; a < 19; ++a) {
          if (!(ms->legal_mask & (1u << a))) { scores[a] = 0.0f; continue; }
          float sh = (a < 4) ? tech_shift : ((ms->anti_armor_mask & (1u << a)) ? armor_shift : 0.0f);
          scores[a] = out[a] + ms->sc_bias[a] + sh;
        }
        ppo_masked_softmax(scores, ms->legal_mask, 19, hp->t_mac, probs, &ent_pri);
      }

      float gp[4] = {0}, gz[4] = {0};
      for (int g = 0; g < 4; ++g) {
        if (!(ms->gate_mask & (1u << g))) continue;
        gz[g] = (out[19 + g] - g_th[g]) / hp->t_gate;
        gp[g] = coh2_sigmoidf(gz[g]);
      }

      float d_out[MAC_OUT];
      for (int k = 0; k < MAC_OUT; ++k) d_out[k] = hp->l2_logit * j->inv_n_mac * out[k];

      /* Un-starved Dual-Head Macro PPO: primary build/unit decisions normalized by inv_n_pri,
         binary gates normalized independently by inv_n_gate! */
      if (ms->act_primary >= 0 && j->inv_n_pri > 0.0f) {
        float new_lp_pri = logf(fmaxf(probs[ms->act_primary], 1e-7f));
        float raw_lr_p = new_lp_pri - ms->old_logp_pri;
        if (fabsf(raw_lr_p) > max_abs_lr) max_abs_lr = fabsf(raw_lr_p);
        float log_r = coh2_clampf(raw_lr_p, -5.0f, 5.0f);
        float ratio = expf(log_r);
        float kl_lr = coh2_clampf(raw_lr_p, -1.5f, 1.5f);
        mac_kl_s += (double)(0.5f * kl_lr * kl_lr);
        ent_s += (double)ent_pri;
        mac_step_cnt++;
        bool clipped = false;
        float d_lp = ppo_dual_clip_dlogp(ratio, ms->adv, hp->clip_eps, 3.0f, j->inv_n_pri, &clipped);
        if (clipped) clip_cnt++;
        float ent_w = hp->ent_coef * j->inv_n_pri / hp->t_mac;
        float d_tech = 0.0f, d_armor = 0.0f;
        for (int a = 0; a < 19; ++a) {
          if (!(ms->legal_mask & (1u << a))) continue;
          float ind = (a == ms->act_primary) ? 1.0f : 0.0f;
          float d_sc = d_lp * (ind - probs[a]) / hp->t_mac;
          if (probs[a] > 1e-7f) d_sc += ent_w * probs[a] * (logf(probs[a]) + ent_pri);
          d_out[a] += d_sc;
          if (a < 4) d_tech += d_sc;
          else if (ms->seen_armor_flag && (ms->anti_armor_mask & (1u << a))) d_armor += d_sc;
        }
        d_out[23] += d_tech * 1.5f * sig_tech * (1.0f - sig_tech);
        d_out[24] += d_armor * 1.5f * sig_arm * (1.0f - sig_arm);
      }

      if (ms->gate_mask != 0 && j->inv_n_gate > 0.0f) {
        float new_lp_g = 0.0f, ent_g = 0.0f;
        for (int g = 0; g < 4; ++g) {
          if (!(ms->gate_mask & (1u << g))) continue;
          int y = (ms->gate_act & (1u << g)) ? 1 : 0;
          new_lp_g += logf(y ? fmaxf(gp[g], 1e-6f) : fmaxf(1.0f - gp[g], 1e-6f));
          if (gp[g] > 1e-6f && gp[g] < 1.0f - 1e-6f) ent_g += -(gp[g] * logf(gp[g]) + (1.0f - gp[g]) * logf(1.0f - gp[g]));
        }
        float raw_lr_g = new_lp_g - ms->old_logp;
        if (fabsf(raw_lr_g) > max_abs_lr) max_abs_lr = fabsf(raw_lr_g);
        float log_r = coh2_clampf(raw_lr_g, -5.0f, 5.0f);
        float ratio = expf(log_r);
        float kl_lr = coh2_clampf(raw_lr_g, -1.5f, 1.5f);
        mac_kl_s += (double)(0.5f * kl_lr * kl_lr);
        ent_s += (double)ent_g;
        mac_step_cnt++;
        bool clipped = false;
        float d_lp = ppo_dual_clip_dlogp(ratio, ms->adv, hp->clip_eps, 3.0f, j->inv_n_gate, &clipped);
        if (clipped) clip_cnt++;
        for (int g = 0; g < 4; ++g) {
          if (!(ms->gate_mask & (1u << g))) continue;
          float y = (ms->gate_act & (1u << g)) ? 1.0f : 0.0f;
          d_out[19 + g] += d_lp * (y - gp[g]) / hp->t_gate;
          float g_ent = (g == 0 || g == 2) ? (0.15f * hp->ent_coef) : hp->ent_coef;
          d_out[19 + g] += (g_ent * j->inv_n_gate / hp->t_gate) * gp[g] * (1.0f - gp[g]) * gz[g];
        }
      }

      for (int k = 0; k < MAC_CTX_DIM; ++k) {
        float c_k = tanhf(out[25 + k]);
        d_out[25 + k] += ms->d_ctx_acc[k] * (1.0f - c_k * c_k);
      }

      float aux_g[MAC_EXPERTS];
      float rp[MAC_EXPERTS], rmx = -1e30f, rsum = 0.0f;
      for (int e = 0; e < MAC_EXPERTS; ++e) if (mc.rlog[e] > rmx) rmx = mc.rlog[e];
      for (int e = 0; e < MAC_EXPERTS; ++e) { rp[e] = expf(coh2_clampf(mc.rlog[e] - rmx, -20.0f, 0.0f)); rsum += rp[e]; }
      float rinv = 1.0f / (rsum + 1e-9f), dot_pf = 0.0f;
      for (int e = 0; e < MAC_EXPERTS; ++e) { rp[e] *= rinv; dot_pf += rp[e] * j->f_mac[e]; }
      float asc = hp->aux_coef * (float)MAC_EXPERTS * j->inv_n_mac;
      for (int e = 0; e < MAC_EXPERTS; ++e) aux_g[e] = asc * rp[e] * (j->f_mac[e] - dot_pf);

      float dh_prev[MAC_H];
      coh2_macro_backward(j->model, &mc, d_out, mac_dh_next, aux_g, ga, dh_prev);
      /* Extended Macro CfC BPTT retention (0.95f -> ~27s-80s memory horizon for Ostheer's 219s tech pipeline!) */
      for (int h = 0; h < MAC_H; ++h) mac_dh_next[h] = coh2_clampf(dh_prev[h] * 0.95f, -2.0f, 2.0f);
    }
  }
  free(mac_ctx);

  j->t_mac_kl_sum[tid] = mac_kl_s;
  j->t_mic_kl_sum[tid] = mic_kl_s;
  j->t_pt_kl_sum[tid]  = pt_kl_s;
  j->t_ent_sum[tid] = ent_s;
  j->t_vloss_sum[tid] = vl_s;
  j->t_mac_steps[tid] = mac_step_cnt;
  j->t_mic_steps[tid] = mic_step_cnt;
  j->t_pt_steps[tid]  = pt_step_cnt;
  j->t_max_abs_lr[tid] = max_abs_lr;
  j->t_clip_cnt[tid]   = clip_cnt;
  return 0;
}

typedef struct {
  float m[COH2_LNN_MOE_PARAMS];
  float v[COH2_LNN_MOE_PARAMS];
  int t;
  int t_mac;
  int t_mic;
  int t_pt;
} PpoAdam;

typedef struct {
  PpoEpisode eps[PPO_MAX_BATCH_EPS];
  float *t_ga[32];
  float *t_gc[32];
  float *sum_ga;
  float *sum_gc;
  int max_eps;
  int max_threads;
} PpoWorkspace;

static PpoWorkspace *ppo_workspace_alloc(int max_eps, int max_threads) {
  if (max_eps > PPO_MAX_BATCH_EPS) max_eps = PPO_MAX_BATCH_EPS;
  if (max_threads > 32) max_threads = 32;
  PpoWorkspace *ws = (PpoWorkspace *)calloc(1, sizeof(PpoWorkspace));
  if (!ws) return NULL;
  ws->max_eps = max_eps;
  ws->max_threads = max_threads;
  for (int i = 0; i < max_eps; ++i) {
    ws->eps[i].cap_mac = PPO_INIT_MAC_CAP;
    ws->eps[i].cap_mic = PPO_INIT_MIC_CAP;
    ws->eps[i].cap_pts = PPO_INIT_PTS_CAP;
    ws->eps[i].mac = (PpoMacStep *)malloc(sizeof(PpoMacStep) * PPO_INIT_MAC_CAP);
    ws->eps[i].mic = (PpoMicStep *)malloc(sizeof(PpoMicStep) * PPO_INIT_MIC_CAP);
    ws->eps[i].pts = (PpoPtStep *)malloc(sizeof(PpoPtStep) * PPO_INIT_PTS_CAP);
  }
  for (int t = 0; t < max_threads; ++t) {
    ws->t_ga[t] = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);
    ws->t_gc[t] = (float *)malloc(sizeof(float) * PPO_CRITIC_TOTAL_P);
  }
  ws->sum_ga = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);
  ws->sum_gc = (float *)malloc(sizeof(float) * PPO_CRITIC_TOTAL_P);
  return ws;
}

static void ppo_workspace_free(PpoWorkspace *ws) {
  if (!ws) return;
  for (int i = 0; i < ws->max_eps; ++i) {
    free(ws->eps[i].mac);
    free(ws->eps[i].mic);
    free(ws->eps[i].pts);
  }
  for (int t = 0; t < ws->max_threads; ++t) {
    free(ws->t_ga[t]);
    free(ws->t_gc[t]);
  }
  free(ws->sum_ga);
  free(ws->sum_gc);
  free(ws);
}

static void ppo_iteration_step(PpoWorkspace *ws, const Coh2Map *maps, int n_maps,
                               Coh2LnnMoeModel *model, PpoAdam *adam, Coh2PpoCritic *critic,
                               int n_threads, int batch_eps, int ppo_epochs,
                               int opp_ctrl, int opp_diff, float opp_hard_mix,
                               const Coh2LnnMoeModel *opp_model, const Coh2LnnMoeModel *hof_pool,
                               int hof_count, bool expert_anchor, float expert_ramp,
                               const PpoHparams *hp, float lr_actor, float lr_critic, uint64_t iter_seed,
                               float *out_wr, float *out_moe_bal, float *out_kl, float *out_ent) {
  if (batch_eps > ws->max_eps) batch_eps = ws->max_eps;
  int nt = n_threads < batch_eps ? n_threads : batch_eps;
  if (nt > ws->max_threads) nt = ws->max_threads;
  if (nt < 1) nt = 1;

  PpoRolloutJob rj;
  memset(&rj, 0, sizeof(rj));
  rj.maps = maps; rj.n_maps = n_maps;
  rj.faction = model->faction;
  rj.opp_ctrl = opp_ctrl; rj.opp_diff = opp_diff;
  rj.opp_hard_mix = opp_hard_mix;
  rj.expert_ramp = expert_ramp;
  rj.model = model; rj.opp_model = opp_model;
  rj.hof_pool = hof_pool; rj.hof_count = hof_count;
  rj.use_expert_anchor = expert_anchor;
  rj.critic = critic;
  rj.hp = *hp;
  rj.iter_seed = iter_seed;
  rj.batch_eps = batch_eps;
  rj.eps = ws->eps;

  HANDLE th[32];
  for (int i = 0; i < nt; ++i) {
    th[i] = CreateThread(NULL, 0, ppo_rollout_worker, &rj, 0, NULL);
    if (!th[i]) { fprintf(stderr, "[PPO FATAL] CreateThread failed (rollout %d/%d, err=%lu)\n", i, nt, (unsigned long)GetLastError()); exit(2); }
  }
  if (WaitForMultipleObjects((DWORD)nt, th, TRUE, INFINITE) == WAIT_FAILED) {
    fprintf(stderr, "[PPO FATAL] WaitForMultipleObjects failed (rollout, err=%lu)\n", (unsigned long)GetLastError()); exit(2);
  }
  for (int i = 0; i < nt; ++i) CloseHandle(th[i]);

  /* 2. Stratified Per-(Tier, Map, Spawn) GAE + GRPO Hybrid Advantage Normalization:
        Eliminates Spawn0 >> Spawn1 and easy-map >> hard-map mean advantage bias by centering
        both episodic GRPO and step-level GAE strictly inside each (tier_bucket, map_idx, spawn) cell! */
  long tot_mac = 0, tot_mic = 0;
  int tot_mic_ovf = 0;
  long b_mac_n[4] = {0}, b_mic_n[4] = {0}, b_ep_n[4] = {0};
  double b_mac_sum[4] = {0}, b_mac_sq[4] = {0}, b_mic_sum[4] = {0}, b_mic_sq[4] = {0};
  double b_ep_sum[4] = {0}, b_ep_sq[4] = {0};
  long sp_ep_n[4][2] = {{0}}, sp_mac_n[4][2] = {{0}}, sp_mic_n[4][2] = {{0}};
  double sp_ep_sum[4][2] = {{0}}, sp_ep_sq[4][2] = {{0}};
  double sp_mac_sum[4][2] = {{0}}, sp_mac_sq[4][2] = {{0}};
  double sp_mic_sum[4][2] = {{0}}, sp_mic_sq[4][2] = {{0}};
  long c_ep_n[4][8][2] = {{{0}}}, c_mac_n[4][8][2] = {{{0}}}, c_mic_n[4][8][2] = {{{0}}};
  double c_ep_sum[4][8][2] = {{{0}}}, c_ep_sq[4][8][2] = {{{0}}};
  double c_mac_sum[4][8][2] = {{{0}}}, c_mac_sq[4][8][2] = {{{0}}};
  double c_mic_sum[4][8][2] = {{{0}}}, c_mic_sq[4][8][2] = {{{0}}};
  float ep_sc[PPO_MAX_BATCH_EPS];
  int mac_h[MAC_EXPERTS] = {0}, mic_h[MIC_EXPERTS] = {0};
  float wr_sum = 0.0f, bal_sum = 0.0f;
  int main_eps = 0;
  float main_wr_sum = 0.0f;

  for (int e = 0; e < batch_eps; ++e) {
    const PpoEpisode *ep = &ws->eps[e];
    int b = (ep->tier_bucket >= 0 && ep->tier_bucket < 4) ? ep->tier_bucket : 2;
    int mi = (ep->map_idx >= 0 && ep->map_idx < 8) ? ep->map_idx : 0;
    int sp = ep->swap_spawns ? 1 : 0;
    tot_mic_ovf += ep->mic_overflow_cnt;
    if (ep->res.winner == 0) wr_sum += 1.0f;
    if (b >= 2) { main_eps++; if (ep->res.winner == 0) main_wr_sum += 1.0f; }
    bal_sum += ep->res.moe_balance[0];
    float vp01 = 0.5f * (coh2_clampf((ep->res.vp[0] - ep->res.vp[1]) / SIM_START_VP, -1.0f, 1.0f) + 1.0f);
    float fuel01 = fminf(1.2f, ep->res.fuel_earned[0] / 380.0f);
    float mt01 = fminf(1.5f, (float)ep->res.med_tanks_built[0]);
    float kd01 = coh2_clampf(((float)ep->res.squads_killed[0] - (float)ep->res.squads_lost[0]) / 12.0f, -1.0f, 1.5f);
    ep_sc[e] = (ep->res.winner == 0 ? 16.0f : 0.0f) + 9.0f * vp01 + 0.8f * fuel01 + 0.3f * mt01 + 0.4f * kd01;
    double es = (double)ep_sc[e];
    b_ep_sum[b] += es; b_ep_sq[b] += es * es; b_ep_n[b]++;
    sp_ep_sum[b][sp] += es; sp_ep_sq[b][sp] += es * es; sp_ep_n[b][sp]++;
    c_ep_sum[b][mi][sp] += es; c_ep_sq[b][mi][sp] += es * es; c_ep_n[b][mi][sp]++;
    for (int k = 0; k < MAC_EXPERTS; ++k) mac_h[k] += ep->mac_hits[k];
    for (int k = 0; k < MIC_EXPERTS; ++k) mic_h[k] += ep->mic_hits[k];
    for (int t = 0; t < ep->n_mac; ++t) {
      double a = (double)ep->mac[t].adv;
      b_mac_sum[b] += a; b_mac_sq[b] += a * a; b_mac_n[b]++;
      sp_mac_sum[b][sp] += a; sp_mac_sq[b][sp] += a * a; sp_mac_n[b][sp]++;
      c_mac_sum[b][mi][sp] += a; c_mac_sq[b][mi][sp] += a * a; c_mac_n[b][mi][sp]++;
      tot_mac++;
    }
    for (int i = 0; i < ep->n_mic; ++i) {
      double a = (double)ep->mic[i].adv;
      b_mic_sum[b] += a; b_mic_sq[b] += a * a; b_mic_n[b]++;
      sp_mic_sum[b][sp] += a; sp_mic_sq[b][sp] += a * a; sp_mic_n[b][sp]++;
      c_mic_sum[b][mi][sp] += a; c_mic_sq[b][mi][sp] += a * a; c_mic_n[b][mi][sp]++;
      tot_mic++;
    }
  }
  if (tot_mic_ovf > 0) {
    fprintf(stderr, "[PPO ERR] Unexpected trajectory allocation failure: total_dropped=%d\n", tot_mic_ovf);
  }
  /* Report main-tier (Full Expert / ULTRA) training WR when mixed, so easy buckets never flatter trWR! */
  *out_wr = (main_eps > 0) ? ((main_wr_sum / (float)main_eps) * 100.0f) : ((wr_sum / (float)batch_eps) * 100.0f);
  *out_moe_bal = bal_sum / (float)batch_eps;

  for (int e = 0; e < batch_eps; ++e) {
    PpoEpisode *ep = &ws->eps[e];
    int b = (ep->tier_bucket >= 0 && ep->tier_bucket < 4) ? ep->tier_bucket : 2;
    int mi = (ep->map_idx >= 0 && ep->map_idx < 8) ? ep->map_idx : 0;
    int sp = ep->swap_spawns ? 1 : 0;

    /* Hierarchical stratified centering: (tier, map, spawn) -> (tier, spawn) -> (tier) */
    double em = 0.0, esd = 1.0;
    long en = 0;
    if (c_ep_n[b][mi][sp] >= 2) {
      en = c_ep_n[b][mi][sp];
      em = c_ep_sum[b][mi][sp] / (double)en;
      esd = sqrt(fmax(1e-4, c_ep_sq[b][mi][sp] / (double)en - em * em));
    } else if (sp_ep_n[b][sp] >= 2) {
      en = sp_ep_n[b][sp];
      em = sp_ep_sum[b][sp] / (double)en;
      esd = sqrt(fmax(1e-4, sp_ep_sq[b][sp] / (double)en - em * em));
    } else if (b_ep_n[b] >= 2) {
      en = b_ep_n[b];
      em = b_ep_sum[b] / (double)en;
      esd = sqrt(fmax(1e-4, b_ep_sq[b] / (double)en - em * em));
    }
    float grpo_z = (en >= 2) ? coh2_clampf((float)(((double)ep_sc[e] - em) / esd), -3.0f, 3.0f) : 0.0f;

    double mm = 0.0, msd = 1.0;
    if (c_ep_n[b][mi][sp] >= 2 && c_mac_n[b][mi][sp] > 1) {
      mm = c_mac_sum[b][mi][sp] / (double)c_mac_n[b][mi][sp];
      msd = sqrt(fmax(1e-6, c_mac_sq[b][mi][sp] / (double)c_mac_n[b][mi][sp] - mm * mm));
    } else if (sp_ep_n[b][sp] >= 2 && sp_mac_n[b][sp] > 1) {
      mm = sp_mac_sum[b][sp] / (double)sp_mac_n[b][sp];
      msd = sqrt(fmax(1e-6, sp_mac_sq[b][sp] / (double)sp_mac_n[b][sp] - mm * mm));
    } else if (b_mac_n[b] > 0) {
      mm = b_mac_sum[b] / (double)b_mac_n[b];
      msd = (b_mac_n[b] > 1) ? sqrt(fmax(1e-6, b_mac_sq[b] / (double)b_mac_n[b] - mm * mm)) : 1.0;
    }
    for (int t = 0; t < ep->n_mac; ++t) {
      float gz = coh2_clampf((float)(((double)ep->mac[t].adv - mm) / msd), -5.0f, 5.0f);
      ep->mac[t].adv = coh2_clampf(0.65f * gz + 0.35f * grpo_z, -5.0f, 5.0f);
    }

    double im = 0.0, isd = 1.0;
    if (c_ep_n[b][mi][sp] >= 2 && c_mic_n[b][mi][sp] > 1) {
      im = c_mic_sum[b][mi][sp] / (double)c_mic_n[b][mi][sp];
      isd = sqrt(fmax(1e-6, c_mic_sq[b][mi][sp] / (double)c_mic_n[b][mi][sp] - im * im));
    } else if (sp_ep_n[b][sp] >= 2 && sp_mic_n[b][sp] > 1) {
      im = sp_mic_sum[b][sp] / (double)sp_mic_n[b][sp];
      isd = sqrt(fmax(1e-6, sp_mic_sq[b][sp] / (double)sp_mic_n[b][sp] - im * im));
    } else if (b_mic_n[b] > 0) {
      im = b_mic_sum[b] / (double)b_mic_n[b];
      isd = (b_mic_n[b] > 1) ? sqrt(fmax(1e-6, b_mic_sq[b] / (double)b_mic_n[b] - im * im)) : 1.0;
    }
    for (int i = 0; i < ep->n_mic; ++i) {
      float gz = coh2_clampf((float)(((double)ep->mic[i].adv - im) / isd), -5.0f, 5.0f);
      ep->mic[i].adv = coh2_clampf(0.65f * gz + 0.35f * grpo_z, -5.0f, 5.0f);
    }
  }

  float f_mac[MAC_EXPERTS], f_mic[MIC_EXPERTS];
  float inv_mh = (tot_mac > 0) ? (1.0f / (float)(2 * tot_mac)) : 0.125f;
  float inv_ih = (tot_mic > 0) ? (1.0f / (float)(2 * tot_mic)) : 0.125f;
  for (int k = 0; k < MAC_EXPERTS; ++k) f_mac[k] = (float)mac_h[k] * inv_mh;
  for (int k = 0; k < MIC_EXPERTS; ++k) f_mic[k] = (float)mic_h[k] * inv_ih;

  /* 3. Shuffled Mini-Batch PPO Clipped Surrogate Epochs (24-Thread Exact Analytical Backprop + 3-Block AdamW!) */
  int ep_perm[PPO_MAX_BATCH_EPS];
  for (int e = 0; e < batch_eps; ++e) ep_perm[e] = e;
  int n_mb = (batch_eps >= 160) ? 4 : ((batch_eps >= 96) ? 2 : 1);
  uint64_t shuf_s = srng_mix64(iter_seed ^ 0xA5A5F0F012345678ULL);
  float last_kl = 0.0f, last_ent = 0.0f;
  int upd_idx = 0;
  bool early_stop_all = false;
  for (int ep_i = 0; ep_i < ppo_epochs && !early_stop_all; ++ep_i) {
    for (int e = batch_eps - 1; e > 0; --e) {
      shuf_s = srng_mix64(shuf_s);
      int j_sw = (int)(shuf_s % (uint64_t)(e + 1));
      int tmp = ep_perm[e]; ep_perm[e] = ep_perm[j_sw]; ep_perm[j_sw] = tmp;
    }
    for (int mb = 0; mb < n_mb; ++mb) {
      int mb_s = (mb * batch_eps) / n_mb;
      int mb_e = ((mb + 1) * batch_eps) / n_mb;
      if (mb_e <= mb_s) continue;
      long mb_mac = 0, mb_pri = 0, mb_gate = 0, mb_mic = 0, mb_pts = 0;
      for (int k = mb_s; k < mb_e; ++k) {
        const PpoEpisode *pe = &ws->eps[ep_perm[k]];
        mb_mac += pe->n_mac; mb_mic += pe->n_mic; mb_pts += pe->n_pts;
        for (int t = 0; t < pe->n_mac; ++t) {
          if (pe->mac[t].act_primary >= 0) mb_pri++;
          if (pe->mac[t].gate_mask != 0) mb_gate++;
        }
      }
      int mb_nt = (nt < (mb_e - mb_s)) ? nt : (mb_e - mb_s);
      if (mb_nt < 1) mb_nt = 1;

      PpoUpdateJob uj;
      memset(&uj, 0, sizeof(uj));
      uj.model = model; uj.critic = critic;
      uj.eps = ws->eps; uj.batch_eps = batch_eps;
      uj.ep_perm = ep_perm; uj.mb_start = mb_s; uj.mb_end = mb_e;
      uj.hp = *hp;
      uj.inv_n_mac  = (mb_mac  > 0) ? (1.0f / (float)mb_mac)  : 0.0f;
      uj.inv_n_pri  = (mb_pri  > 0) ? (1.0f / (float)mb_pri)  : 0.0f;
      uj.inv_n_gate = (mb_gate > 0) ? (1.0f / (float)mb_gate) : 0.0f;
      uj.inv_n_mic  = (mb_mic  > 0) ? (1.0f / (float)mb_mic)  : 0.0f;
      uj.inv_n_pt   = (mb_pts  > 0) ? (1.0f / (float)mb_pts)  : 0.0f;
      memcpy(uj.f_mac, f_mac, sizeof(f_mac));
      memcpy(uj.f_mic, f_mic, sizeof(f_mic));
      for (int i = 0; i < mb_nt; ++i) { uj.t_grad_actor[i] = ws->t_ga[i]; uj.t_grad_critic[i] = ws->t_gc[i]; }

      for (int i = 0; i < mb_nt; ++i) {
        th[i] = CreateThread(NULL, 0, ppo_update_worker, &uj, 0, NULL);
        if (!th[i]) { fprintf(stderr, "[PPO FATAL] CreateThread failed (update %d/%d, err=%lu)\n", i, mb_nt, (unsigned long)GetLastError()); exit(2); }
      }
      if (WaitForMultipleObjects((DWORD)mb_nt, th, TRUE, INFINITE) == WAIT_FAILED) {
        fprintf(stderr, "[PPO FATAL] WaitForMultipleObjects failed (update, err=%lu)\n", (unsigned long)GetLastError()); exit(2);
      }
      for (int i = 0; i < mb_nt; ++i) CloseHandle(th[i]);

      memset(ws->sum_ga, 0, sizeof(float) * COH2_LNN_MOE_PARAMS);
      memset(ws->sum_gc, 0, sizeof(float) * PPO_CRITIC_TOTAL_P);
      double mac_kl_tot = 0.0, mic_kl_tot = 0.0, pt_kl_tot = 0.0, ent_tot = 0.0;
      long mac_st_tot = 0, mic_st_tot = 0, pt_st_tot = 0;
      for (int i = 0; i < mb_nt; ++i) {
        for (int p = 0; p < COH2_LNN_MOE_PARAMS; ++p) ws->sum_ga[p] += ws->t_ga[i][p];
        for (int p = 0; p < PPO_CRITIC_TOTAL_P; ++p) ws->sum_gc[p] += ws->t_gc[i][p];
        mac_kl_tot += uj.t_mac_kl_sum[i];
        mic_kl_tot += uj.t_mic_kl_sum[i];
        pt_kl_tot  += uj.t_pt_kl_sum[i];
        ent_tot += uj.t_ent_sum[i];
        mac_st_tot += uj.t_mac_steps[i];
        mic_st_tot += uj.t_mic_steps[i];
        pt_st_tot  += uj.t_pt_steps[i];
      }
      float mac_kl = (mac_st_tot > 0) ? (float)(mac_kl_tot / (double)mac_st_tot) : 0.0f;
      float mic_kl = (mic_st_tot > 0) ? (float)(mic_kl_tot / (double)mic_st_tot) : 0.0f;
      float pt_kl  = (pt_st_tot  > 0) ? (float)(pt_kl_tot  / (double)pt_st_tot)  : 0.0f;
      long st_tot = mac_st_tot + mic_st_tot;
      last_kl = fmaxf(fmaxf(mac_kl, mic_kl), pt_kl);
      g_ppo_last_mac_kl = mac_kl;
      g_ppo_last_mic_kl = mic_kl;
      g_ppo_last_pt_kl  = pt_kl;
      last_ent = (st_tot > 0) ? (float)(ent_tot / (double)st_tot) : ((pt_st_tot > 0) ? (float)(ent_tot / (double)pt_st_tot) : 0.0f);

      /* Separate 3-Block KL Trust Regions: Macro (0.015), Micro (0.015), PT_SCORER (0.025)! */
      bool stop_mac = hp->freeze_base || hp->freeze_mac || (upd_idx > 0 && mac_kl > 0.015f);
      bool stop_mic = hp->freeze_base || hp->freeze_mic || (upd_idx > 0 && mic_kl > 0.015f);
      bool stop_pt  = (mb_pts == 0)   || (upd_idx > 0 && pt_kl  > 0.025f);
      upd_idx++;
      if (stop_mac && stop_mic && stop_pt && lr_actor > 0.0f) { early_stop_all = true; break; }

      const int mac_r_s = MAC_WF + MAC_BF + MAC_WG + MAC_BG;
      const int mac_r_e = mac_r_s + MAC_RW + MAC_RB;
      const int mic_r_s = MAC_PARAMS + MIC_WF + MIC_BF + MIC_WG + MIC_BG;
      const int mic_r_e = mic_r_s + MIC_RW + MIC_RB;

      /* Strict Freeze Contract (Astra E08): zero frozen MAC_CFC/Router grads BEFORE computing n_mac L2 norm! */
      if (hp->freeze_mac_cfc) {
        for (int p = 0; p < mac_r_e; ++p) ws->sum_ga[p] = 0.0f;
      }

      /* Strict Freeze Contract (Astra E08): zero frozen MIC_CFC/Router grads BEFORE computing n_mic L2 norm! */
      if (hp->freeze_mic_cfc) {
        for (int p = MAC_PARAMS; p < mic_r_e; ++p) ws->sum_ga[p] = 0.0f;
      }

      double n_mac = 0.0, n_mic = 0.0, n_pt = 0.0, n_cr = 0.0;
      for (int p = 0; p < MAC_PARAMS; ++p) n_mac += (double)ws->sum_ga[p] * (double)ws->sum_ga[p];
      for (int p = MAC_PARAMS; p < COH2_BASE_PARAMS; ++p) n_mic += (double)ws->sum_ga[p] * (double)ws->sum_ga[p];
      for (int p = COH2_BASE_PARAMS; p < COH2_LNN_MOE_PARAMS; ++p) n_pt += (double)ws->sum_ga[p] * (double)ws->sum_ga[p];
      for (int p = 0; p < PPO_CRITIC_TOTAL_P; ++p) n_cr += (double)ws->sum_gc[p] * (double)ws->sum_gc[p];
      float sc_mac = stop_mac ? 0.0f : ((sqrt(n_mac) > 1.0) ? (float)(1.0 / sqrt(n_mac)) : 1.0f);
      float sc_mic = stop_mic ? 0.0f : ((sqrt(n_mic) > 1.0) ? (float)(1.0 / sqrt(n_mic)) : 1.0f);
      float sc_pt  = stop_pt  ? 0.0f : ((sqrt(n_pt)  > 1.0) ? (float)(1.0 / sqrt(n_pt))  : 1.0f);
      float sc_cr  = (sqrt(n_cr)  > 2.0) ? (float)(2.0 / sqrt(n_cr))  : 1.0f;

      const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 1e-4f;
      const float *ref_w = (hp->sp_lambda > 0.0f) ? hp->ref_w : NULL;
      float sp_lam = hp->sp_lambda;
      /* Damp CfC & Top-2 MoE routers when fine-tuning pretrained models to eliminate Top-2 swap KL spikes
         while letting all 16 Expert MLPs (MAC_E0..7, MIC_E0..7) & PT_SCORER adapt at full speed! */
      float r_damp = (model->generation > 50) ? 0.10f : 1.0f;
      float mac_cfc_d = hp->freeze_mac_cfc ? 0.0f : ((model->generation > 50) ? 0.50f : 1.0f);
      float mac_r_d   = hp->freeze_mac_cfc ? 0.0f : r_damp;
      float mic_cfc_d = hp->freeze_mic_cfc ? 0.0f : ((model->generation > 50) ? 0.35f : 1.0f);
      float mic_r_d   = hp->freeze_mic_cfc ? 0.0f : r_damp;
      if (lr_actor > 0.0f) {
        adam->t++;
        if (!stop_mac) {
          adam->t_mac++;
          float bc1 = 1.0f - powf(b1, (float)adam->t_mac);
          float bc2 = 1.0f - powf(b2, (float)adam->t_mac);
          float lr_mac = lr_actor * ((hp->lr_mac_mult > 0.0f) ? hp->lr_mac_mult : 1.0f);
          for (int p = 0; p < MAC_PARAMS; ++p) {
            if (hp->freeze_mac_cfc && p < mac_r_e) continue; /* Bit-exact weight + Adam m/v freeze! */
            float g = ws->sum_ga[p] * sc_mac;
            if (!isfinite(g)) g = 0.0f;
            adam->m[p] = b1 * adam->m[p] + (1.0f - b1) * g;
            adam->v[p] = b2 * adam->v[p] + (1.0f - b2) * g * g;
            float upd = (adam->m[p] / bc1) / (sqrtf(adam->v[p] / bc2) + eps);
            float anchor = ref_w ? (sp_lam * (model->w[p] - ref_w[p])) : (wd * model->w[p]);
            float pl = (p < mac_r_s) ? (lr_mac * mac_cfc_d) : ((p < mac_r_e) ? (lr_mac * mac_r_d) : lr_mac);
            model->w[p] = coh2_clampf(model->w[p] - pl * (upd + anchor), -4.0f, 4.0f);
          }
        }
        if (!stop_mic) {
          adam->t_mic++;
          float bc1 = 1.0f - powf(b1, (float)adam->t_mic);
          float bc2 = 1.0f - powf(b2, (float)adam->t_mic);
          for (int p = MAC_PARAMS; p < COH2_BASE_PARAMS; ++p) {
            if (hp->freeze_mic_cfc && p < mic_r_e) continue; /* Bit-exact weight + Adam m/v freeze! */
            float g = ws->sum_ga[p] * sc_mic;
            if (!isfinite(g)) g = 0.0f;
            adam->m[p] = b1 * adam->m[p] + (1.0f - b1) * g;
            adam->v[p] = b2 * adam->v[p] + (1.0f - b2) * g * g;
            float upd = (adam->m[p] / bc1) / (sqrtf(adam->v[p] / bc2) + eps);
            float anchor = ref_w ? (sp_lam * (model->w[p] - ref_w[p])) : (wd * model->w[p]);
            float pl = (p < mic_r_s) ? (lr_actor * mic_cfc_d) : ((p < mic_r_e) ? (lr_actor * mic_r_d) : lr_actor);
            model->w[p] = coh2_clampf(model->w[p] - pl * (upd + anchor), -4.0f, 4.0f);
          }
        }
        if (!stop_pt) {
          adam->t_pt++;
          float bc1 = 1.0f - powf(b1, (float)adam->t_pt);
          float bc2 = 1.0f - powf(b2, (float)adam->t_pt);
          float lr_pt = hp->freeze_base ? lr_actor : (lr_actor * 6.0f);
          for (int p = COH2_BASE_PARAMS; p < COH2_LNN_MOE_PARAMS; ++p) {
            float g = ws->sum_ga[p] * sc_pt;
            if (!isfinite(g)) g = 0.0f;
            adam->m[p] = b1 * adam->m[p] + (1.0f - b1) * g;
            adam->v[p] = b2 * adam->v[p] + (1.0f - b2) * g * g;
            float upd = (adam->m[p] / bc1) / (sqrtf(adam->v[p] / bc2) + eps);
            model->w[p] = coh2_clampf(model->w[p] * (1.0f - lr_pt * wd) - lr_pt * upd, -4.0f, 4.0f);
          }
        }
      }

      critic->t++;
      float cbc1 = 1.0f - powf(b1, (float)critic->t);
      float cbc2 = 1.0f - powf(b2, (float)critic->t);
      for (int p = 0; p < PPO_CRITIC_TOTAL_P; ++p) {
        float g = ws->sum_gc[p] * sc_cr;
        if (!isfinite(g)) g = 0.0f;
        critic->m[p] = b1 * critic->m[p] + (1.0f - b1) * g;
        critic->v[p] = b2 * critic->v[p] + (1.0f - b2) * g * g;
        float upd = (critic->m[p] / cbc1) / (sqrtf(critic->v[p] / cbc2) + eps);
        critic->w[p] = coh2_clampf(critic->w[p] * (1.0f - lr_critic * wd) - lr_critic * upd, -6.0f, 6.0f);
      }
    }
  }
  model->generation++;
  *out_kl = last_kl;
  *out_ent = last_ent;
}

/* Astra Critique #11 Mandatory Regression Test: unchanged-policy replay with decoupled 4-head temperatures!
   Verifies rollout old_logp and update-pass recomputed logp match identically before any optimizer step. */
static bool ppo_verify_unchanged_replay(const Coh2Map *maps, int n_maps) {
  printf("[PPO-REPLAY-TEST] Verifying unchanged-policy log-ratio & recurrent replay across 4 decoupled heads...\n");
  Coh2LnnMoeModel *m = (Coh2LnnMoeModel *)calloc(1, sizeof(Coh2LnnMoeModel));
  Coh2PpoCritic *cr = (Coh2PpoCritic *)calloc(1, sizeof(Coh2PpoCritic));
  PpoWorkspace *ws = ppo_workspace_alloc(4, 4);
  if (!m || !cr || !ws) { free(m); free(cr); ppo_workspace_free(ws); return false; }
  coh2_model_init(m, COH2_FAC_SOVIET, 0x11223344ULL);
  ppo_critic_init(cr, 0x55667788ULL);

  PpoHparams hp;
  memset(&hp, 0, sizeof(hp));
  hp.t_mac = 0.80f; hp.t_mic = 0.35f; hp.t_pt = 0.40f; hp.t_gate = 0.30f;
  hp.sigma_c = 0.35f; hp.clip_eps = 0.20f; hp.ent_coef = 0.0001f;
  hp.vf_coef = 0.50f; hp.aux_coef = 0.012f; hp.l2_logit = 0.00002f;
  hp.gamma_mac = 0.9998f; hp.gamma_mic = 0.9994f; hp.gae_lam = 0.997f;
  hp.lr_mac_mult = 1.0f;

  PpoRolloutJob rj;
  memset(&rj, 0, sizeof(rj));
  rj.maps = maps; rj.n_maps = n_maps; rj.faction = COH2_FAC_SOVIET;
  rj.opp_ctrl = CTRL_BUILTIN_AI; rj.opp_diff = AI_DIFF_HARD; rj.expert_ramp = 1.0f;
  rj.model = m; rj.critic = cr; rj.hp = hp; rj.iter_seed = 0xDEADBEEF01ULL;
  rj.batch_eps = 4; rj.eps = ws->eps;
  HANDLE th[4];
  for (int i = 0; i < 4; ++i) th[i] = CreateThread(NULL, 0, ppo_rollout_worker, &rj, 0, NULL);
  WaitForMultipleObjects(4, th, TRUE, INFINITE);
  for (int i = 0; i < 4; ++i) CloseHandle(th[i]);

  long mb_mac = 0, mb_pri = 0, mb_gate = 0, mb_mic = 0, mb_pts = 0;
  for (int e = 0; e < 4; ++e) {
    mb_mac += ws->eps[e].n_mac; mb_mic += ws->eps[e].n_mic; mb_pts += ws->eps[e].n_pts;
    for (int t = 0; t < ws->eps[e].n_mac; ++t) {
      if (ws->eps[e].mac[t].act_primary >= 0) mb_pri++;
      if (ws->eps[e].mac[t].gate_mask != 0) mb_gate++;
    }
  }
  PpoUpdateJob uj;
  memset(&uj, 0, sizeof(uj));
  uj.model = m; uj.critic = cr; uj.eps = ws->eps; uj.batch_eps = 4;
  uj.mb_start = 0; uj.mb_end = 4; uj.hp = hp;
  uj.inv_n_mac  = (mb_mac  > 0) ? (1.0f / (float)mb_mac)  : 0.0f;
  uj.inv_n_pri  = (mb_pri  > 0) ? (1.0f / (float)mb_pri)  : 0.0f;
  uj.inv_n_gate = (mb_gate > 0) ? (1.0f / (float)mb_gate) : 0.0f;
  uj.inv_n_mic  = (mb_mic  > 0) ? (1.0f / (float)mb_mic)  : 0.0f;
  uj.inv_n_pt   = (mb_pts  > 0) ? (1.0f / (float)mb_pts)  : 0.0f;
  for (int e = 0; e < MAC_EXPERTS; ++e) uj.f_mac[e] = 0.125f;
  for (int e = 0; e < MIC_EXPERTS; ++e) uj.f_mic[e] = 0.125f;
  for (int i = 0; i < 4; ++i) { uj.t_grad_actor[i] = ws->t_ga[i]; uj.t_grad_critic[i] = ws->t_gc[i]; }
  for (int i = 0; i < 4; ++i) th[i] = CreateThread(NULL, 0, ppo_update_worker, &uj, 0, NULL);
  WaitForMultipleObjects(4, th, TRUE, INFINITE);
  for (int i = 0; i < 4; ++i) CloseHandle(th[i]);

  double mac_kl_tot = 0, mic_kl_tot = 0, pt_kl_tot = 0;
  long mac_st = 0, mic_st = 0, pt_st = 0, clips = 0;
  float max_lr = 0.0f;
  for (int i = 0; i < 4; ++i) {
    mac_kl_tot += uj.t_mac_kl_sum[i]; mic_kl_tot += uj.t_mic_kl_sum[i]; pt_kl_tot += uj.t_pt_kl_sum[i];
    mac_st += uj.t_mac_steps[i]; mic_st += uj.t_mic_steps[i]; pt_st += uj.t_pt_steps[i];
    clips += uj.t_clip_cnt[i];
    if (uj.t_max_abs_lr[i] > max_lr) max_lr = uj.t_max_abs_lr[i];
  }
  double mac_kl = mac_st > 0 ? mac_kl_tot / (double)mac_st : 0.0;
  double mic_kl = mic_st > 0 ? mic_kl_tot / (double)mic_st : 0.0;
  double pt_kl  = pt_st  > 0 ? pt_kl_tot  / (double)pt_st  : 0.0;
  bool ok = (mac_st > 0 && mic_st > 0 && pt_st > 0 && clips == 0 && max_lr < 1e-3f &&
             mac_kl < 1e-8 && mic_kl < 1e-8 && pt_kl < 1e-8);
  printf("[PPO-REPLAY-TEST] %s | steps(mac=%ld mic=%ld pt=%ld) | max|log_r|=%.2e | clips=%ld | KL(mac=%.2e mic=%.2e pt=%.2e)\n",
         ok ? "PASS" : "FAIL", mac_st, mic_st, pt_st, max_lr, clips, mac_kl, mic_kl, pt_kl);
  ppo_workspace_free(ws); free(cr); free(m);
  return ok;
}

/* ============================================================================
   7. AlphaStar-Style FOW-Clean Scripted Teacher BC Warmstart (Stage A, ~20s!)
      Bootstraps full T1->T2->T3->T4 combined-arms (T-34/76, T-34/85, P4,
      Panther, Tiger) + all 8 Macro & Micro MoE experts BEFORE pure RL!
   ============================================================================ */
static int sim_teacher_pick_macro(const SimState *st, int side, const SimMacroCtx *mc, const SimMacroCands *cd) {
  const SimPlayer *pl = &st->p[side];
  uint32_t lm = cd->legal_mask;
  if (!lm) return -1;
  #define T_OK(a) ((lm & (1u << (a))) != 0)

  /* NEVER allow Zero-Engineer tech & repair lockout! */
  if (mc->role_cnt[ROLE_ENG] == 0 && T_OK(4)) return 4;

  if (pl->faction == COH2_FAC_SOVIET) {
    /* Authentic Pro Soviet Combined-Arms Doctrine:
       2 Conscripts -> T2 -> 3rd Conscript -> 1st Maxim -> 2nd Eng -> 1st Mortar -> ZiS-3 / Guards -> T3 -> T4 (T-34/85 & T-34/76)! */
    if (mc->role_cnt[ROLE_INF] < 2 && T_OK(5)) return 5;                  /* 1st & 2nd Conscript FIRST (map control + fuel!) */
    if (T_OK(1) && mc->alive_sq >= 3) return 1;                           /* T2 Support Weapon Kampaneya */
    if (mc->role_cnt[ROLE_INF] < 3 && T_OK(5)) return 5;                  /* 3rd Conscript (NEVER open with 1 Cons + 2 Mortar!) */
    if (T_OK(9) && mc->role_cnt[ROLE_HMG] < 1) return 9;                  /* 1st Maxim */
    if (mc->role_cnt[ROLE_ENG] < 2 && T_OK(4) && mc->alive_sq >= 4) return 4; /* 2nd Engineer */
    /* Guards Rifle (PTRS + DP-28!) as soon as 2CP unlocks */
    if (T_OK(16) && mc->role_cnt[ROLE_INF] < 6) return 16;                /* Guards Rifle (PTRS!) */
    /* Early Anti-Armor ZiS-3 BEFORE Ostheer 222 / StuG / P4 timing! */
    if (T_OK(11) && (mc->seen_armor > 0.10f || st->sim_sec > 240.0f) && mc->role_cnt[ROLE_AT_GUN] < 1) return 11;
    /* Tech T3 / T4 once >= 3 mainline infantry hold map so Fuel turns into T-34/76 & T-34/85 rapidly! */
    if (T_OK(3) && mc->role_cnt[ROLE_INF] >= 3) return 3;                 /* T4 Tank Depot! */
    if (T_OK(2) && mc->role_cnt[ROLE_INF] >= 3 && mc->alive_sq >= 5) return 2; /* T3 Mechanized */
    /* T4 Armor Priority: T-34/85 > T-34/76 > SU-85 (vs heavy armor) — ZERO SU-76, NO T-70 Fuel waste! */
    if (T_OK(18)) return 18;                                              /* T-34/85! */
    if (T_OK(14) && (mc->role_cnt[ROLE_MED_TANK] < 2 || mc->seen_armor < 1.5f)) return 14; /* T-34/76! */
    if (T_OK(15) && mc->seen_armor >= 1.2f) return 15;                    /* SU-85 vs Panther/Tiger */
    if (T_OK(14)) return 14;                                              /* More T-34/76! */
    /* 1 Mortar (HM-120 or 82mm) to counter German MG42s & garrisons! */
    if (T_OK(17) && mc->role_cnt[ROLE_MORTAR] < 1) return 17;             /* HM-120 Heavy Mortar */
    if (T_OK(10) && mc->role_cnt[ROLE_MORTAR] < 1) return 10;             /* 1st 82mm Mortar */
    /* 2nd ZiS-3 vs Heavy Armor Waves */
    if (T_OK(11) && (mc->seen_armor > 0.50f || st->sim_sec > 360.0f) && mc->role_cnt[ROLE_AT_GUN] < 2) return 11;
    if (T_OK(9) && mc->role_cnt[ROLE_HMG] < 2) return 9;                  /* 2nd Maxim */
    if (T_OK(5) && mc->role_cnt[ROLE_INF] < 5) return 5;                  /* 4th & 5th Conscript */
  } else {
    /* Authentic Pro Ostheer Combined-Arms Doctrine:
       T1 -> 2 Grens -> 1st MG42 -> 3rd Gren -> 2nd Pio -> T2 (PaK40/PGren) -> T3 (Panzer IV/StuG) -> T4 (Panther) + Tiger! */
    if (T_OK(0)) return 0;                                                /* T1 Infanterie Kompanie */
    if (mc->role_cnt[ROLE_INF] < 2 && T_OK(5)) return 5;                  /* 1st & 2nd Grenadier FIRST! */
    if (T_OK(6) && mc->role_cnt[ROLE_HMG] < 1) return 6;                  /* 1st MG42 */
    if (mc->role_cnt[ROLE_INF] < 3 && T_OK(5)) return 5;                  /* 3rd Grenadier */
    if (mc->role_cnt[ROLE_ENG] < 2 && T_OK(4) && mc->alive_sq >= 4) return 4; /* 2nd Pioneer */
    if (T_OK(18)) return 18;                                              /* Tiger I! */
    /* 1st PaK 40 BEFORE Soviet T-70 / T-34 rush! */
    if (T_OK(10) && (mc->seen_armor > 0.10f || st->sim_sec > 240.0f) && mc->role_cnt[ROLE_AT_GUN] < 1) return 10;
    if (T_OK(2) && mc->role_cnt[ROLE_INF] >= 3) return 2;                 /* T3 Panzer HQ BEFORE CmdP4! */
    if (T_OK(3) && mc->role_cnt[ROLE_INF] >= 3 && (mc->role_cnt[ROLE_MED_TANK] >= 1 || pl->fuel >= 175.0f)) return 3; /* T4 Heavy Panzer */
    if (T_OK(1) && mc->role_cnt[ROLE_INF] >= 2 && mc->alive_sq >= 4) return 1; /* T2 Leichte Mech */
    if (T_OK(15)) return 15;                                              /* Panther! */
    if (T_OK(13) && (mc->role_cnt[ROLE_MED_TANK] < 2 || mc->seen_armor < 1.5f)) return 13; /* Panzer IV! */
    if (T_OK(12) && mc->seen_armor >= 1.2f) return 12;                    /* StuG III vs T-34s */
    if (T_OK(17) && pl->bldg_built[3]) return 17;                         /* Command Panzer IV AFTER T3! */
    if (T_OK(13)) return 13;                                              /* More Panzer IV! */
    if (T_OK(10) && (mc->seen_armor > 0.50f || st->sim_sec > 350.0f) && mc->role_cnt[ROLE_AT_GUN] < 2) return 10; /* 2nd PaK 40 */
    if (T_OK(16) && mc->role_cnt[ROLE_INF] < 6) return 16;                /* Stormtroopers */
    if (T_OK(6) && mc->role_cnt[ROLE_HMG] < 2) return 6;                  /* 2nd MG42 */
    if (T_OK(7) && mc->role_cnt[ROLE_MORTAR] < 1) return 7;               /* GrW 34 Mortar */
    if (T_OK(9) && mc->role_cnt[ROLE_INF] < 5) return 9;                  /* Panzergrenadiers */
    if (T_OK(5) && mc->role_cnt[ROLE_INF] < 5) return 5;                  /* More Grenadiers */
  }
  #undef T_OK
  for (int a = 0; a < 19; ++a) if (lm & (1u << a)) return a;
  return -1;
}

static int sim_teacher_pick_micro(const SimState *st, int side, int sq_idx,
                                  const SimMicroFrame *mf, const SimMicroPrep *mp) {
  const SimPlayer *pl = &st->p[side];
  const SimPlayer *en = &st->p[1 - side];
  const SimSquad *s = &pl->sq[sq_idx];
  const Coh2UnitSpec *u = &COH2_UNITS[pl->faction][s->unit_idx];
  uint16_t om = mp->ord_mask;
  #define M_OK(k) ((om & (1u << (k))) != 0)

  float sq_hp = u->is_vehicle
                ? (s->cur_model_hp / u->hp_model)
                : (((float)s->n_models * s->cur_model_hp) / ((float)u->n_models * u->hp_model));
  float d_hq = sim_dist(s->x, s->z, mf->hqx, mf->hqz);

  /* 1. Survival Retreat / Vehicle Reverse-Repair FIRST */
  if (M_OK(ORD_RETREAT_HQ) && d_hq > 36.0f && mp->near_e >= 0) {
    if (!u->is_vehicle && (((float)s->n_models / (float)u->n_models <= 0.42f) || (s->suppression >= 0.70f && s->n_models <= 3)))
      return ORD_RETREAT_HQ;
    if (u->is_vehicle && sq_hp < 0.42f) return ORD_RETREAT_HQ;
  }

  /* 2. Field Repair & Abandoned Weapon Recrew */
  if (M_OK(ORD_SUPPORT_REP)) {
    if (u->role == ROLE_ENG && mp->near_dmg_veh >= 0) return ORD_SUPPORT_REP;
    if (mp->near_drop >= 0 && mp->near_ed > 22.0f) return ORD_SUPPORT_REP;
  }

  /* Count active ally cappers for balanced VP / Fuel / Cutoff distribution */
  int allies_vp = 0, allies_fuel = 0, allies_cut = 0;
  for (int j = 0; j < SIM_MAX_SQUADS; ++j) {
    if (j == sq_idx || !pl->sq[j].alive || pl->sq[j].retreating || pl->sq[j].build_task_tier > 0) continue;
    const Coh2UnitSpec *ju = &COH2_UNITS[pl->faction][pl->sq[j].unit_idx];
    if (ju->cap_rate <= 0.01f || ju->is_team_weapon) continue;
    int o = pl->sq[j].order_mode;
    if (o == ORD_CAP_VP) allies_vp++;
    else if (o == ORD_CAP_FUEL || o == ORD_CAP_TERRITORY) allies_fuel++;
    else if (o == ORD_CAP_CUTOFF) allies_cut++;
  }

  /* 3. Active Combat Engagement (incl. authentic HMG / Infantry Building Garrisoning!) */
  if (mp->near_e >= 0 && mp->near_ed <= fmaxf(44.0f, u->range_max * 1.15f)) {
    const SimSquad *es = &en->sq[mp->near_e];
    const Coh2UnitSpec *eu = &COH2_UNITS[en->faction][es->unit_idx];
    if (M_OK(ORD_GARRISON_SET) && (!u->is_team_weapon || u->role == ROLE_HMG) &&
        !eu->is_vehicle && eu->role != ROLE_MORTAR && !(eu->role == ROLE_ENG && es->has_upgrade)) {
      if (s->garrison_id >= 0) return ORD_GARRISON_SET;
      for (int g = 0; g < st->map->n_gars; ++g) {
        if (!st->gar_destroyed[g] && st->gar_owner[g] == -1 &&
            sim_dist(s->x, s->z, st->map->gar_x[g], st->map->gar_z[g]) < (u->role == ROLE_HMG ? 20.0f : 14.0f) &&
            sim_dist(st->map->gar_x[g], st->map->gar_z[g], es->x, es->z) <= u->range_max * 0.96f) {
          return ORD_GARRISON_SET;
        }
      }
    }
    if (u->is_team_weapon) {
      if (M_OK(ORD_ATTACK_NEAR)) return ORD_ATTACK_NEAR;
    } else if (u->is_vehicle) {
      if ((u->role == ROLE_TD || u->role == ROLE_LIGHT_VEH) && mp->near_ed < 26.0f && M_OK(ORD_KITE_REVERSE))
        return ORD_KITE_REVERSE;
      if (eu->role == ROLE_AT_GUN && u->role == ROLE_MED_TANK && mp->near_ed < 45.0f) {
        int fk = (sq_idx & 1) ? ORD_FLANK_LEFT : ORD_FLANK_RIGHT;
        if (M_OK(fk)) return fk;
      }
      if (M_OK(ORD_ATTACK_NEAR)) return ORD_ATTACK_NEAR;
    } else {
      /* Infantry: flank HMGs wide; otherwise fight from cover/garrison or push VP/Fuel if far */
      if (eu->role == ROLE_HMG) {
        int fk = (sq_idx & 1) ? ORD_FLANK_LEFT : ORD_FLANK_RIGHT;
        if (M_OK(fk)) return fk;
      }
      if (mp->near_ed <= 38.0f && M_OK(ORD_ATTACK_NEAR)) return ORD_ATTACK_NEAR;
    }
  }

  /* 4. Relentless Multi-Front Fuel + VP + Supply-Cutoff Control (ALWAYS connect home Fuel + contest 2 VPs!) */
  if (!u->is_team_weapon && u->cap_rate > 0.01f) {
    if (pl->fuel_income < 11.0f && allies_fuel == 0 && mf->non_vp_unowned_m > 0 && M_OK(ORD_CAP_FUEL)) return ORD_CAP_FUEL;
    if (mf->vp_own_m < 2 && allies_vp < 2 && mf->vp_unowned_m > 0 && M_OK(ORD_CAP_VP)) return ORD_CAP_VP;
    if (pl->fuel_income < 18.0f && allies_fuel < 2 && mf->non_vp_unowned_m > 0 && M_OK(ORD_CAP_FUEL)) return ORD_CAP_FUEL;
    if (mf->vp_unowned_m > 0 && allies_vp < 2 && M_OK(ORD_CAP_VP)) return ORD_CAP_VP;
    if (allies_fuel < 2 && mf->non_vp_unowned_m > 0 && M_OK(ORD_CAP_FUEL)) return ORD_CAP_FUEL;
    if (allies_cut < 1 && mf->non_vp_unowned_m > 0 && M_OK(ORD_CAP_CUTOFF)) return ORD_CAP_CUTOFF;
    if (mf->non_vp_unowned_m > 0 && M_OK(ORD_CAP_TERRITORY)) return ORD_CAP_TERRITORY;
    if (M_OK(ORD_CAP_VP)) return ORD_CAP_VP;
  }

  /* 5. Vehicles & Team Weapons push visible enemies or escort VPs */
  if (mp->near_e >= 0 && M_OK(ORD_ATTACK_NEAR)) return ORD_ATTACK_NEAR;
  if (M_OK(ORD_CAP_VP)) return ORD_CAP_VP;
  #undef M_OK
  for (int k = 0; k < 12; ++k) if (om & (1u << k)) return k;
  return ORD_HOLD_COVER;
}

typedef struct {
  const Coh2Map *maps;
  int n_maps;
  int faction;
  int opp_diff;
  const Coh2LnnMoeModel *model;
  const Coh2LnnMoeModel *ctx_ref; /* non-NULL in macro_only mode: freeze Micro & distill opening/ctx! */
  bool macro_only;
  bool preserve_opening;          /* true = fine-tune existing Macro: keep winning early opening, unlock Medics/Upgrades/T3/T4/Tanks/Cmd! */
  int batch_eps;
  float dagger_beta; /* prob of executing teacher vs model (1.0 -> 0.5 DAgger!) */
  uint64_t seed;
  float *t_ga[32];
  double t_mac_loss[32];
  double t_mic_loss[32];
  LONG t_mac_n[32];
  LONG t_mic_n[32];
  LONG t_wins[32];
  volatile LONG next_ep;
  volatile LONG next_tid;
} BcJob;

static DWORD WINAPI ppo_bc_worker(LPVOID arg) {
  BcJob *j = (BcJob *)arg;
  int tid = (int)(InterlockedIncrement(&j->next_tid) - 1);
  float *ga = j->t_ga[tid];
  memset(ga, 0, sizeof(float) * COH2_LNN_MOE_PARAMS);
  double ml = 0.0, il = 0.0;
  LONG mn = 0, in = 0, wins = 0;
  static const float g_th[4] = { -0.25f, 0.55f, -0.25f, -0.25f };

  for (;;) {
    LONG ei = InterlockedIncrement(&j->next_ep) - 1;
    if (ei >= j->batch_eps) break;
    int map_idx = (int)(ei % j->n_maps);
    bool swap = (((ei / j->n_maps) & 1) != 0);
    uint64_t mseed = j->seed ^ ((uint64_t)(ei + 1) * 0x9e3779b97f4a7c15ULL);

    SimState st;
    sim_init_match(&st, &j->maps[map_idx], j->faction, CTRL_LNN_MOE, 0, j->model,
                   1 - j->faction, CTRL_BUILTIN_AI, j->opp_diff, NULL, mseed, swap);
    Coh2MacroState ref_mac;
    memset(&ref_mac, 0, sizeof(ref_mac));
    int mic_p = st.model_micro_period;
    int mac_p = (mic_p > 4) ? mic_p : 4;

    for (st.tick = 0; st.tick < SIM_MAX_TICKS; ++st.tick) {
      st.sim_sec = (float)st.tick * SIM_DT;
      if ((st.tick & 3) == 0) sim_update_supply(&st);
      sim_refresh_visibility(&st);

      SimPlayer *p0 = &st.p[0];
      if ((st.tick % mac_p) == 0) {
        float dt_m = SIM_DT * (float)mac_p;
        float x[MAC_IN];
        SimMacroCtx mc;
        sim_build_macro_obs(&st, 0, x, &mc);
        float h_prev[MAC_H];
        memcpy(h_prev, p0->macro.h, sizeof(h_prev));
        Coh2MacroCache cache;
        float out[MAC_OUT];
        coh2_macro_forward_cache(j->model, h_prev, x, dt_m, out, &cache);
        memcpy(p0->macro.h, cache.h_new, sizeof(cache.h_new));
        float ref_out[MAC_OUT];
        if (j->macro_only && j->ctx_ref) {
          coh2_macro_step(j->ctx_ref, &ref_mac, x, dt_m, ref_out, NULL);
        }
        bool use_t = (srng_f01(&st.rng) < j->dagger_beta);
        for (int k = 0; k < MAC_CTX_DIM; ++k) {
          float cv = (j->macro_only && j->ctx_ref && use_t) ? ref_out[25 + k] : out[25 + k];
          p0->ctx[k] = tanhf(cv);
        }

        /* Teacher labels for gates & primary build/unit */
        bool t_cmd = sim_macro_can_cmd_abil(&st, 0);
        bool t_upg_legal = sim_macro_can_upgrade(&st, 0);
        /* In preserve_opening mode: NEVER steal opening MP before 5+ squads & t>280s, then ALWAYS unlock Medics/Upgrades! */
        bool t_upg_want = j->preserve_opening
                          ? (t_upg_legal && ((st.sim_sec > 280.0f && (mc.alive_sq >= 5 || p0->mp >= 340.0f)) || p0->muni >= 60.0f))
                          : (t_upg_legal && (mc.alive_sq >= 5 || p0->mp >= 360.0f || p0->muni >= 60.0f));
        bool save_f_rel = (p0->fuel < 150.0f && p0->mp < 480.0f);
        bool t_savef = save_f_rel && (!p0->bldg_built[4] && p0->fuel >= 45.0f && p0->fuel < 100.0f);

        SimMacroCands cd;
        sim_macro_build_cands(&st, 0, out, &mc, t_savef, &cd);
        int t_act = -1;
        if (j->preserve_opening && j->ctx_ref) {
          /* Preserve our RL-discovered 72-80% opening (0..6 min infantry+AT land-grab),
             then cleanly unlock T3 -> T4 -> T-34/85, T-34/76 / Panzer IV, CmdP4, Panther, Tiger once army & fuel are ready! */
          SimMacroCands ref_cd;
          sim_macro_build_cands(&st, 0, ref_out, &mc, save_f_rel && (ref_out[20] > 0.55f), &ref_cd);
          int ref_a = -1;
          float ref_best = -1e9f;
          for (int a = 0; a < 19; ++a) {
            if ((ref_cd.legal_mask & (1u << a)) && ref_cd.scores[a] > ref_best) { ref_best = ref_cd.scores[a]; ref_a = a; }
          }
          #define PO_OK(a) ((cd.legal_mask & (1u << (a))) != 0)
          bool army_ready = (mc.role_cnt[ROLE_INF] >= 4 && mc.alive_sq >= 6) || (st.sim_sec > 420.0f && mc.alive_sq >= 5);
          if (mc.role_cnt[ROLE_ENG] == 0 && PO_OK(4)) t_act = 4;
          else if (p0->faction == COH2_FAC_SOVIET) {
            if (army_ready && PO_OK(18)) t_act = 18;                                      /* T-34/85! */
            else if (army_ready && PO_OK(14)) t_act = 14;                                 /* T-34/76! */
            else if (army_ready && PO_OK(15) && mc.seen_armor >= 1.5f && mc.role_cnt[ROLE_MED_TANK] >= 1) t_act = 15; /* SU-85 */
            else if (army_ready && PO_OK(3)) t_act = 3;                                   /* T4 Tank Depot! */
            else if (army_ready && PO_OK(2) && p0->fuel >= 75.0f) t_act = 2;              /* T3 Mechanized! */
            else if (PO_OK(16) && mc.role_cnt[ROLE_INF] < 6 && st.sim_sec > 200.0f) t_act = 16; /* Guards Rifle! */
            else if (PO_OK(9) && mc.role_cnt[ROLE_HMG] == 0 && mc.role_cnt[ROLE_INF] >= 4 && st.sim_sec > 240.0f) t_act = 9; /* 1st Maxim! */
            else if (ref_a >= 0 && PO_OK(ref_a)) t_act = ref_a;
          } else {
            if (army_ready && PO_OK(18)) t_act = 18;                                      /* Tiger I! */
            else if (army_ready && PO_OK(15)) t_act = 15;                                 /* Panther! */
            else if (army_ready && PO_OK(13)) t_act = 13;                                 /* Panzer IV! */
            else if (army_ready && PO_OK(17)) t_act = 17;                                 /* Command Panzer IV! */
            else if (army_ready && PO_OK(3) && (mc.role_cnt[ROLE_MED_TANK] >= 1 || p0->fuel >= 175.0f)) t_act = 3; /* T4! */
            else if (army_ready && PO_OK(2) && p0->fuel >= 85.0f) t_act = 2;              /* T3 Panzer HQ! */
            else if (PO_OK(6) && mc.role_cnt[ROLE_HMG] == 0 && mc.role_cnt[ROLE_INF] >= 4 && st.sim_sec > 210.0f) t_act = 6; /* 1st MG42! */
            else if (PO_OK(16) && mc.role_cnt[ROLE_INF] < 6 && st.sim_sec > 200.0f) t_act = 16; /* Stormtroopers! */
            else if (ref_a >= 0 && PO_OK(ref_a)) t_act = ref_a;
          }
          #undef PO_OK
          if (t_act < 0) t_act = sim_teacher_pick_macro(&st, 0, &mc, &cd);
        } else {
          t_act = sim_teacher_pick_macro(&st, 0, &mc, &cd);
        }

        float d_out[MAC_OUT];
        memset(d_out, 0, sizeof(d_out));
        bool any_loss = false;

        if (j->macro_only && j->ctx_ref) {
          for (int k = 0; k < MAC_CTX_DIM; ++k) {
            d_out[25 + k] += 1.5f * (out[25 + k] - ref_out[25 + k]);
          }
          any_loss = true;
        }

        if (cd.n_legal >= 2 && cd.afford_mask != 0 && t_act >= 0) {
          float probs[19];
          ppo_masked_softmax(cd.scores, cd.legal_mask, 19, 1.0f, probs, NULL);
          ml += -log((double)fmaxf(probs[t_act], 1e-6f));
          float d_tech = 0.0f, d_arm = 0.0f;
          for (int a = 0; a < 19; ++a) {
            if (!(cd.legal_mask & (1u << a))) continue;
            float dsc = probs[a] - ((a == t_act) ? 1.0f : 0.0f);
            d_out[a] += dsc;
            if (a < 4) d_tech += dsc;
            else if (mc.seen_armor > 0.1f && (cd.anti_armor_mask & (1u << a))) d_arm += dsc;
          }
          float sig_t = coh2_sigmoidf(out[23]);
          float sig_a = coh2_sigmoidf(out[24]);
          d_out[23] += d_tech * 1.5f * sig_t * (1.0f - sig_t);
          d_out[24] += d_arm * 1.5f * sig_a * (1.0f - sig_a);
          any_loss = true;
        }

        /* Execute teacher (or DAgger model) action */
        int exec_a = t_act;
        if (!use_t && cd.n_legal > 0) {
          float bsc = -1e9f;
          for (int a = 0; a < 19; ++a) if ((cd.legal_mask & (1u << a)) && cd.scores[a] > bsc) { bsc = cd.scores[a]; exec_a = a; }
        }
        bool exec_aff = (exec_a >= 0) && ((cd.afford_mask & (1u << exec_a)) != 0);
        if (t_cmd) {
          float p = coh2_sigmoidf(out[22] - g_th[3]);
          d_out[22] += (p - 1.0f); any_loss = true;
          if (use_t || out[22] > g_th[3]) sim_try_commander_ability(&st, 0);
        }
        if (t_upg_legal) {
          float p = coh2_sigmoidf(out[21] - g_th[2]);
          d_out[21] += (p - (t_upg_want ? 1.0f : 0.0f)); any_loss = true;
          if (use_t ? t_upg_want : (out[21] > g_th[2])) sim_macro_do_upgrade(&st, 0);
        }
        if (save_f_rel) {
          float p = coh2_sigmoidf(out[20] - g_th[1]);
          d_out[20] += (p - (t_savef ? 1.0f : 0.0f)) * 0.4f; any_loss = true;
        }
        if (exec_aff) {
          if (exec_a < 4) sim_try_start_building(&st, 0, exec_a + 1);
          else sim_try_queue_unit(&st, 0, exec_a - 4);
        }
        bool saving_big = (!exec_aff && exec_a >= 0 &&
                           (exec_a < 4 || COH2_UNITS[p0->faction][exec_a - 4].fuel >= 70.0f ||
                            (exec_a == 5 && mc.role_cnt[ROLE_INF] < 2)));
        bool saving_heal = (p0->faction == COH2_FAC_GERMAN) && !p0->global_upg_heal &&
                           (st.sim_sec > 150.0f) && (mc.alive_sq >= 4) && (mc.role_cnt[ROLE_INF] >= 2) &&
                           (p0->muni >= 60.0f) && (p0->mp < 150.0f);
        p0->saving_big_mp = saving_big;
        p0->saving_heal_mp = saving_heal;
        p0->reinf_gate_open = (use_t || out[19] > g_th[0]);
        if (sim_macro_can_reinforce(&st, 0, saving_big, saving_heal)) {
          float p = coh2_sigmoidf(out[19] - g_th[0]);
          d_out[19] += (p - 1.0f); any_loss = true;
          if (use_t || out[19] > g_th[0]) sim_macro_do_reinforce(&st, 0, saving_big, saving_heal);
        }

        if (any_loss) {
          for (int k = 0; k < MAC_OUT; ++k) d_out[k] += 0.002f * out[k];
          /* Gentle uniform router entropy regularizer to activate all 8 Macro experts! */
          float aux_g[MAC_EXPERTS], rp[MAC_EXPERTS], rmx = -1e30f, rsum = 0.0f;
          for (int e = 0; e < MAC_EXPERTS; ++e) if (cache.rlog[e] > rmx) rmx = cache.rlog[e];
          for (int e = 0; e < MAC_EXPERTS; ++e) { rp[e] = expf(coh2_clampf(cache.rlog[e] - rmx, -20.0f, 0.0f)); rsum += rp[e]; }
          for (int e = 0; e < MAC_EXPERTS; ++e) { rp[e] /= (rsum + 1e-9f); aux_g[e] = 0.02f * (rp[e] - 0.125f); }
          float dhp[MAC_H];
          coh2_macro_backward(j->model, &cache, d_out, NULL, aux_g, ga, dhp);
          mn++;
        }
      }

      if ((st.tick % mic_p) == 0) {
        float dt_i = SIM_DT * (float)mic_p;
        if (j->macro_only) {
          /* Frozen Superhuman Micro Brain executes all squad orders untouched! */
          sim_model_micro_step(&st, 0, dt_i);
        } else {
        SimMicroFrame mf;
        sim_micro_begin_frame(&st, 0, &mf);
        for (int i = 0; i < SIM_MAX_SQUADS; ++i) {
          SimMicroPrep mp;
          sim_micro_prepare_squad(&st, 0, i, &mf, &mp);
          if (mp.skip) continue;
          SimSquad *s = &p0->sq[i];
          float h_prev[MIC_H];
          memcpy(h_prev, s->brain.h, sizeof(h_prev));
          Coh2MicroCache ic;
          float out[MIC_OUT];
          coh2_micro_forward_cache(j->model, h_prev, mp.x, dt_i, out, &ic);
          memcpy(s->brain.h, ic.h_new, sizeof(ic.h_new));

          int t_ord = sim_teacher_pick_micro(&st, 0, i, &mf, &mp);
          float logits[12], probs[12];
          for (int k = 0; k < 12; ++k) logits[k] = out[k] + mp.ord_bias[k];
          ppo_masked_softmax(logits, mp.ord_mask, 12, 1.0f, probs, NULL);
          il += -log((double)fmaxf(probs[t_ord], 1e-6f));

          float d_out[MIC_OUT];
          for (int k = 0; k < MIC_OUT; ++k) d_out[k] = 0.002f * out[k];
          for (int k = 0; k < 12; ++k) {
            if (!(mp.ord_mask & (1u << k))) continue;
            d_out[k] += probs[k] - ((k == t_ord) ? 1.0f : 0.0f);
          }
          bool t_abil = mp.abil_legal;
          if (mp.abil_legal) {
            float pa = coh2_sigmoidf(out[12] - 0.35f);
            d_out[12] += (pa - 1.0f);
          }
          float aux_g[MIC_EXPERTS], rp[MIC_EXPERTS], rmx = -1e30f, rsum = 0.0f;
          for (int e = 0; e < MIC_EXPERTS; ++e) if (ic.rlog[e] > rmx) rmx = ic.rlog[e];
          for (int e = 0; e < MIC_EXPERTS; ++e) { rp[e] = expf(coh2_clampf(ic.rlog[e] - rmx, -20.0f, 0.0f)); rsum += rp[e]; }
          for (int e = 0; e < MIC_EXPERTS; ++e) { rp[e] /= (rsum + 1e-9f); aux_g[e] = 0.02f * (rp[e] - 0.125f); }
          float dhp[MIC_H];
          coh2_micro_backward(j->model, &ic, d_out, NULL, aux_g, ga, dhp, NULL);
          in++;

          bool use_t = (srng_f01(&st.rng) < j->dagger_beta);
          int exec_o = t_ord;
          if (!use_t) {
            float bl = -1e9f;
            for (int k = 0; k < 12; ++k) if ((mp.ord_mask & (1u << k)) && logits[k] > bl) { bl = logits[k]; exec_o = k; }
          }
          sim_micro_execute_squad(&st, 0, i, &mf, &mp, exec_o, use_t ? t_abil : (out[12] > 0.35f),
                                  coh2_fast_tanhf(out[13]), coh2_sigmoidf(out[14]));
        }
        }
      }

      int period = (st.p[1].ai_diff >= AI_DIFF_ULTRA) ? 2 :
                   ((st.p[1].ai_diff == AI_DIFF_EXPERT) ? 3 :
                   ((st.p[1].ai_diff == AI_DIFF_HARD) ? 4 : 6));
      if ((st.tick % period) == 0) sim_builtin_ai_step(&st, 1);
      sim_step_combat_and_world(&st);
      if (sim_check_terminal(&st)) break;
    }
    if (st.winner == 0) wins++;
  }
  j->t_mac_loss[tid] = ml; j->t_mic_loss[tid] = il;
  j->t_mac_n[tid] = mn; j->t_mic_n[tid] = in; j->t_wins[tid] = wins;
  return 0;
}

static void ppo_bc_warmstart_ex(const Coh2Map *maps, int n_maps, Coh2LnnMoeModel *model,
                                int n_threads, int epochs, int batch_eps, int opp_diff, float lr,
                                bool macro_only, bool preserve_opening) {
  int nt = n_threads < batch_eps ? n_threads : batch_eps;
  if (nt > 32) nt = 32;
  if (nt < 1) nt = 1;
  Coh2LnnMoeModel *ctx_ref = NULL;
  if (macro_only) {
    ctx_ref = (Coh2LnnMoeModel *)malloc(sizeof(Coh2LnnMoeModel));
    *ctx_ref = *model;
    if (!preserve_opening) {
      /* Freshly re-init ONLY Macro weights (0..MAC_PARAMS-1); Micro stays 100% frozen! */
      Coh2LnnMoeModel fresh;
      coh2_model_init(&fresh, model->faction, 0xA11CE001ULL ^ ((uint64_t)model->faction << 32) ^ (uint64_t)model->generation);
      memcpy(model->w, fresh.w, sizeof(float) * MAC_PARAMS);
    }
  }
  PpoAdam *adam = (PpoAdam *)calloc(1, sizeof(PpoAdam));
  float *t_ga[32], *sum_ga = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);
  for (int i = 0; i < nt; ++i) t_ga[i] = (float *)malloc(sizeof(float) * COH2_LNN_MOE_PARAMS);

  const char *fn = (model->faction == COH2_FAC_SOVIET) ? "SOVIET" : "OSTHEER";
  printf("\n================================================================================\n");
  printf("[%s] %s DAgger Imitation (%s)\n",
         preserve_opening ? "MACRO-UNLOCK" : (macro_only ? "MACRO-SURGERY" : "BC-WARMSTART"),
         fn, preserve_opening ? "Preserve RL Opening + Unlock Medics/T3/T4/Tanks/Cmd" : "Combined-Arms Teacher");
  printf("               Epochs=%d | Batch=%d eps vs %s | LR=%.4f | Threads=%d\n",
         epochs, batch_eps, COH2_AI_DIFFS[opp_diff].name, lr, nt);
  printf("================================================================================\n");
  fflush(stdout);

  for (int ep = 1; ep <= epochs; ++ep) {
    BcJob bj;
    memset(&bj, 0, sizeof(bj));
    bj.maps = maps; bj.n_maps = n_maps;
    bj.faction = model->faction;
    bj.opp_diff = opp_diff;
    bj.model = model;
    bj.ctx_ref = ctx_ref;
    bj.macro_only = macro_only;
    bj.preserve_opening = preserve_opening;
    bj.batch_eps = batch_eps;
    /* Smooth DAgger annealing: 100% teacher early -> 35% teacher late so model handles its own visited states! */
    bj.dagger_beta = fmaxf(0.35f, 1.0f - 0.65f * ((float)(ep - 1) / (float)(epochs > 1 ? epochs - 1 : 1)));
    bj.seed = 0xBC000001ULL * (uint64_t)(ep + 1) ^ ((uint64_t)model->faction << 40);
    for (int i = 0; i < nt; ++i) bj.t_ga[i] = t_ga[i];

    HANDLE th[32];
    for (int i = 0; i < nt; ++i) th[i] = CreateThread(NULL, 0, ppo_bc_worker, &bj, 0, NULL);
    WaitForMultipleObjects((DWORD)nt, th, TRUE, INFINITE);
    for (int i = 0; i < nt; ++i) CloseHandle(th[i]);

    memset(sum_ga, 0, sizeof(float) * COH2_LNN_MOE_PARAMS);
    double ml = 0.0, il = 0.0;
    long mn = 0, in = 0, wins = 0;
    int upd_end = macro_only ? MAC_PARAMS : COH2_BASE_PARAMS;
    for (int i = 0; i < nt; ++i) {
      for (int p = 0; p < upd_end; ++p) sum_ga[p] += t_ga[i][p];
      ml += bj.t_mac_loss[i]; il += bj.t_mic_loss[i];
      mn += bj.t_mac_n[i]; in += bj.t_mic_n[i]; wins += bj.t_wins[i];
    }
    float inv_m = (mn > 0) ? (1.0f / (float)mn) : 0.0f;
    float inv_i = (in > 0) ? (1.0f / (float)in) : 0.0f;
    double nm = 0.0, ni = 0.0;
    for (int p = 0; p < MAC_PARAMS; ++p) { sum_ga[p] *= inv_m; nm += (double)sum_ga[p] * (double)sum_ga[p]; }
    if (!macro_only) {
      for (int p = MAC_PARAMS; p < COH2_BASE_PARAMS; ++p) { sum_ga[p] *= inv_i; ni += (double)sum_ga[p] * (double)sum_ga[p]; }
    }
    float scm = (sqrt(nm) > 2.0) ? (float)(2.0 / sqrt(nm)) : 1.0f;
    float sci = (sqrt(ni) > 2.0) ? (float)(2.0 / sqrt(ni)) : 1.0f;

    adam->t++;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 1e-4f;
    float bc1 = 1.0f - powf(b1, (float)adam->t);
    float bc2 = 1.0f - powf(b2, (float)adam->t);
    float cur_lr = lr * (0.25f + 0.75f * 0.5f * (1.0f + cosf(3.14159265f * (float)(ep - 1) / (float)(epochs > 1 ? epochs - 1 : 1))));
    for (int p = 0; p < upd_end; ++p) {
      float g = sum_ga[p] * ((p < MAC_PARAMS) ? scm : sci);
      if (!isfinite(g)) g = 0.0f;
      adam->m[p] = b1 * adam->m[p] + (1.0f - b1) * g;
      adam->v[p] = b2 * adam->v[p] + (1.0f - b2) * g * g;
      float upd = (adam->m[p] / bc1) / (sqrtf(adam->v[p] / bc2) + eps);
      model->w[p] = coh2_clampf(model->w[p] * (1.0f - cur_lr * wd) - cur_lr * upd, -4.0f, 4.0f);
    }
    model->generation++;
    if (ep % 5 == 0 || ep == 1 || ep == epochs) {
      printf("[%s %s ep=%02d/%02d] beta=%.2f macLoss=%.3f micLoss=%.3f | rolloutWR=%.1f%%\n",
             fn, macro_only ? "MAC-BC" : "BC", ep, epochs, bj.dagger_beta,
             mn > 0 ? ml / (double)mn : 0.0, in > 0 ? il / (double)in : 0.0,
             100.0 * (double)wins / (double)batch_eps);
      fflush(stdout);
    }
  }

  for (int i = 0; i < nt; ++i) free(t_ga[i]);
  free(sum_ga);
  free(adam);
  free(ctx_ref);
}

#endif /* COH2_PPO_H */
