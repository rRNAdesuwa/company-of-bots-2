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
