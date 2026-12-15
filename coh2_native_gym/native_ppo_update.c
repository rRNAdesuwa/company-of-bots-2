/*
   Direct On-Engine Exact-Gradient C11 PPO+GAE+SwitchMoE Updater for coh2_native_gym
   ---------------------------------------------------------------------------------
   Consumes compact binary `.traj` rollouts produced directly inside pruned RelicCoH2.exe
   workers (`coh2_fastsim_bridge.dll` + `gym_engine.h`), runs exact-gradient PPO backprop
   reusing `coh2_sim_lab/coh2_ppo.h`, atomically updates the `.bin` checkpoint + persistent
   Adam/Critic state, and deletes consumed `.traj` files immediately (zero disk growth).
*/
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "../coh2_sim_lab/coh2_sim_core.h"
#include "../coh2_sim_lab/coh2_ppo.h"
#include "hook/src/gym_traj.h"

typedef struct {
    GymTrajHeader hdr;
    GymMacStep   *mac;
    GymMicStep   *mic;
    GymPtStep    *pt;
    float        *mac_adv;
    float        *mac_ret;
    float        *mic_adv;
    float        *pt_adv;
    char          path[MAX_PATH];
} LoadedTraj;

enum ActorGroup { ACT_MACRO, ACT_MICRO, ACT_POINT, ACT_GATE, ACT_SHARED, ACT_GROUPS, ACT_UNUSED };

/* Only W2/B2 rows 19..21 belong to the Bernoulli head. W1, the recurrent
   features and the Switch router affect both distributions. Keeping these
   separate lets either output layer continue with fixed features. */
static enum ActorGroup actor_group(int i) {
    if (i >= COH2_BASE_PARAMS) return ACT_POINT;
    if (i >= MAC_PARAMS) return ACT_MICRO;
    const int start = MAC_PARAMS - MAC_EXPERTS * MAC_E_STRIDE;
    if (i < start) return ACT_SHARED;
    int off = (i - start) % MAC_E_STRIDE - MAC_E_W1 - MAC_E_B1;
    if (off < 0) return ACT_SHARED;
    int row = off < MAC_E_W2 ? off / MAC_EXP_HID : off - MAC_E_W2;
    return row < 19 ? ACT_MACRO : row < 22 ? ACT_GATE : ACT_UNUSED;
}

typedef struct {
    uint32_t magic;
    int32_t  step[ACT_GROUPS];
    float    m[COH2_LNN_MOE_PARAMS];
    float    v[COH2_LNN_MOE_PARAMS];
    Coh2PpoCritic critic;
} NativeOptState;

#define NATIVE_OPT_MAGIC 0x4E4F5033u

static bool load_opt_state(const char *path, NativeOptState *st, uint64_t seed) {
    FILE *f = fopen(path, "rb");
    if (f) {
        uint32_t magic=0;
        if (fread(&magic,sizeof(magic),1,f)!=1) { fclose(f); return false; }
        /* V2 had three clocks. V1 shared one clock across all heads. */
        size_t n = magic==NATIVE_OPT_MAGIC ? ACT_GROUPS : magic==0x4E4F5032u ? 3 :
                   magic==0x4E4F5031u ? 1 : 0;
        bool ok = n && fread(st->step,sizeof(int32_t),n,f)==n &&
                  fread(st->m,sizeof(st->m),1,f)==1 && fread(st->v,sizeof(st->v),1,f)==1 &&
                  fread(&st->critic,sizeof(st->critic),1,f)==1 && fgetc(f)==EOF && !ferror(f);
        fclose(f);
        if (!ok) return false;
        for (size_t h=n; h<ACT_GROUPS; ++h) st->step[h]=st->step[ACT_MACRO];
        st->magic=NATIVE_OPT_MAGIC;
        return true;
    }
    memset(st, 0, sizeof(*st));
    st->magic = NATIVE_OPT_MAGIC;
    ppo_critic_init(&st->critic, seed);
    return true;
}

static bool save_opt_state(const char *path, const NativeOptState *st) {
    char tmp[MAX_PATH + 8];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return false;
    bool ok = fwrite(st, sizeof(*st), 1, f) == 1;
    if (fclose(f) != 0) ok = false;
    if (ok && MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
    DeleteFileA(tmp);
    return false;
}

static bool load_traj(const char *path, LoadedTraj *t) {
    memset(t, 0, sizeof(*t));
    snprintf(t->path, sizeof(t->path), "%s", path);
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fread(&t->hdr, sizeof(t->hdr), 1, f) != 1 ||
        (t->hdr.magic != GYM_TRAJ_MAGIC && t->hdr.magic != GYM_TRAJ_MAGIC_V3 && t->hdr.magic != GYM_TRAJ_MAGIC_V2)) {
        fclose(f);
        return false;
    }
    if (t->hdr.n_mac < 0 || t->hdr.n_mac > 20000 ||
        t->hdr.n_mic < 0 || t->hdr.n_mic > 100000 ||
        t->hdr.n_pt  < 0 || t->hdr.n_pt  > 40000) {
        fclose(f);
        return false;
    }
    if (t->hdr.n_mac > 0) {
        t->mac = (GymMacStep *)malloc((size_t)t->hdr.n_mac * sizeof(GymMacStep));
        t->mac_adv = (float *)calloc((size_t)t->hdr.n_mac, sizeof(float));
        t->mac_ret = (float *)calloc((size_t)t->hdr.n_mac, sizeof(float));
        if (fread(t->mac, sizeof(GymMacStep), (size_t)t->hdr.n_mac, f) != (size_t)t->hdr.n_mac) {
            fclose(f); return false;
        }
    }
    if (t->hdr.n_mic > 0) {
        t->mic = (GymMicStep *)malloc((size_t)t->hdr.n_mic * sizeof(GymMicStep));
        t->mic_adv = (float *)calloc((size_t)t->hdr.n_mic, sizeof(float));
        if (fread(t->mic, sizeof(GymMicStep), (size_t)t->hdr.n_mic, f) != (size_t)t->hdr.n_mic) {
            fclose(f); return false;
        }
    }
    if (t->hdr.n_pt > 0) {
        t->pt = (GymPtStep *)malloc((size_t)t->hdr.n_pt * sizeof(GymPtStep));
        t->pt_adv = (float *)calloc((size_t)t->hdr.n_pt, sizeof(float));
        if (fread(t->pt, sizeof(GymPtStep), (size_t)t->hdr.n_pt, f) != (size_t)t->hdr.n_pt) {
            fclose(f); return false;
        }
    }
    fclose(f);
    for (int i = 0; i < t->hdr.n_mac; ++i) {
        GymMacStep *s = t->mac+i;
        if (s->n_cands < 0 || s->n_cands > GYM_MAX_MAC_CANDS ||
            (s->n_cands && (s->chosen_ci<0 || s->chosen_ci>=s->n_cands)) ||
            (s->gate_mask & ~7u) || (s->gate_taken & ~s->gate_mask) ||
            !isfinite(s->reward) || !isfinite(s->logp_cand) || !isfinite(s->logp_gates)) return false;
        for (int c = 0; c < s->n_cands; ++c)
            if (s->cand_idx[c] < 0 || s->cand_idx[c] > 18) return false;
    }
    for (int i = 0; i < t->hdr.n_mic; ++i) {
        const GymMicStep *s = t->mic+i;
        if ((s->ord_mask & ~0xfffu) || s->chosen_ord < 0 || s->chosen_ord >= 12 ||
            !(s->ord_mask & (1u << s->chosen_ord)) || !isfinite(s->logp_ord) || !isfinite(s->reward))
            return false;
    }
    for (int i = 0; i < t->hdr.n_pt; ++i)
        if (t->pt[i].n_cands < 0 || t->pt[i].n_cands > GYM_MAX_PT_CANDS) return false;
    return true;
}

static void free_traj(LoadedTraj *t) {
    free(t->mac); free(t->mac_adv); free(t->mac_ret);
    free(t->mic); free(t->mic_adv);
    free(t->pt);  free(t->pt_adv);
}

static void compute_softmax_probs(const float *logits, int n, float temp, float *probs) {
    float invT = 1.0f / (temp > 0.05f ? temp : 0.05f);
    float mx = -1e30f;
    for (int i = 0; i < n; ++i) if (logits[i] > mx) mx = logits[i];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = expf(fmaxf(-40.0f, (logits[i] - mx) * invT));
        probs[i] = e;
        sum += e;
    }
    float invS = (sum > 0.0f) ? (1.0f / sum) : (1.0f / (float)n);
    for (int i = 0; i < n; ++i) probs[i] *= invS;
}

/* Keep PPO ratios and KL at the recorded rollout temperature. Entropy alone
   may use a warmer distribution on the same legal actions. This preserves
   gradients for the runner-up even when the rollout was close to greedy. */
static void entropy_gradient(const float *logits, int n, float temp, float *grad) {
    float p[GYM_MAX_PT_CANDS], h=0;
    compute_softmax_probs(logits,n,temp,p);
    for (int i=0;i<n;i++) h -= p[i]*logf(fmaxf(1e-20f,p[i]));
    for (int i=0;i<n;i++) grad[i] = p[i]*(logf(fmaxf(1e-20f,p[i]))+h)/temp;
}

static float top_at(const float *logits, int n, float temp) {
    float p[GYM_MAX_PT_CANDS], top=0;
    compute_softmax_probs(logits,n,temp,p);
    for (int i=0;i<n;i++) top=fmaxf(top,p[i]);
    return top;
}

typedef struct { double sum, sq; int n; float mean, scale; } Moments;

static void observe(Moments *m, float x) {
    m->sum += x;
    m->sq += (double)x*x;
    ++m->n;
}

static void finish_moments(Moments *m) {
    if (!m->n) return;
    m->mean = (float)(m->sum/m->n);
    m->scale = 1.0f / sqrtf(fmaxf(1e-6f, (float)(m->sq/m->n) - m->mean*m->mean));
}

static float norm_adv(const Moments *m, float x) {
    return coh2_clampf((x - m->mean)*m->scale, -4.0f, 4.0f);
}

// k3 sample estimate. Avoid cancellation near the behaviour policy.
static double sampled_kl(float log_ratio) {
    return expm1((double)log_ratio) - (double)log_ratio;
}

static bool micro_choice(const GymMicStep *s) {
    return (s->ord_mask & (s->ord_mask-1u)) != 0;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *opt_path = NULL;
    const char *traj_dir = NULL;
    int epochs = 3;
    float lr = 0.00025f;
    float lr_mult[ACT_GROUPS] = {0.5f, 1.5f, 5.0f, 0.5f, 0};
    float clip_eps = 0.18f;
    float ent_coef = 0.003f;
    float aux_coef = 0.012f;
    float l2_decay = 0.000015f;
    const float max_kl = 0.025f;
    float target_kl = 0.0f, entropy_temp = 0.0f;
    bool delete_after = false;
    bool strict_gen = false;
    int mixed_expert_eps = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--opt") && i + 1 < argc) opt_path = argv[++i];
        else if (!strcmp(argv[i], "--traj-dir") && i + 1 < argc) traj_dir = argv[++i];
        else if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lr-mac-mult") && i + 1 < argc) lr_mult[0] = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lr-mic-mult") && i + 1 < argc) lr_mult[1] = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lr-pt-mult") && i + 1 < argc) lr_mult[2] = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lr-gate-mult") && i+1 < argc) lr_mult[ACT_GATE]=(float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--ent") && i + 1 < argc) ent_coef = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--target-kl") && i+1 < argc) target_kl = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--entropy-temp") && i+1 < argc) entropy_temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--aux") && i + 1 < argc) aux_coef = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--l2") && i + 1 < argc) l2_decay = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--delete")) delete_after = true;
        else if (!strcmp(argv[i], "--strict-gen")) strict_gen = true;
        else if (!strcmp(argv[i], "--mixed-expert-eps") && i+1 < argc) {
            mixed_expert_eps = atoi(argv[++i]);
            if (mixed_expert_eps <= 0) return 2;
        }
        else { fprintf(stderr, "Invalid argument: %s\n", argv[i]); return 2; }
    }
    if ((mixed_expert_eps && !strict_gen) || !model_path || !traj_dir || epochs < 1 || !(lr > 0) || !isfinite(lr) ||
        !isfinite(entropy_temp) || entropy_temp < 0 || !isfinite(target_kl) || target_kl < 0 || target_kl >= max_kl ||
        !isfinite(ent_coef) || ent_coef < 0 || !isfinite(aux_coef) || !isfinite(l2_decay) ||
        !isfinite(lr_mult[0]+lr_mult[1]+lr_mult[2]+lr_mult[ACT_GATE]) || lr_mult[0]<0 || lr_mult[1]<0 || lr_mult[2]<0 || lr_mult[ACT_GATE]<0) {
        fprintf(stderr, "Usage: native_ppo_update --model <bin> --traj-dir <dir> [--opt <opt.bin>] [--epochs 3] [--lr 2.5e-4] [--delete]\n");
        return 2;
    }

    Coh2LnnMoeModel *model = (Coh2LnnMoeModel *)calloc(1, sizeof(Coh2LnnMoeModel));
    if (!coh2_model_load(model_path, model)) {
        fprintf(stderr, "Failed to load model: %s\n", model_path);
        free(model);
        return 3;
    }

    char opt_buf[MAX_PATH];
    if (!opt_path) {
        snprintf(opt_buf, sizeof(opt_buf), "%s.opt", model_path);
        opt_path = opt_buf;
    }
    NativeOptState *opt = (NativeOptState *)calloc(1, sizeof(NativeOptState));
    if (!load_opt_state(opt_path, opt, 0xCAFEBABEULL ^ (uint64_t)model->faction)) {
        fprintf(stderr, "Invalid optimizer file, refusing to reset Adam state.\n");
        return 3;
    }

    // Discover all *.traj files in traj_dir
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*.traj", traj_dir);
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(pattern, &fd);
    int cap = 64, n_eps = 0;
    LoadedTraj *eps = (LoadedTraj *)calloc((size_t)cap, sizeof(LoadedTraj));
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            char full[MAX_PATH];
            if (snprintf(full, sizeof(full), "%s\\%s", traj_dir, fd.cFileName) >= (int)sizeof(full)) {
                fprintf(stderr, "Trajectory path too long\n");
                return 5;
            }
            if (n_eps >= cap) {
                cap *= 2;
                eps = (LoadedTraj *)realloc(eps, (size_t)cap * sizeof(LoadedTraj));
            }
            if (load_traj(full, &eps[n_eps])) {
                if (eps[n_eps].hdr.faction == model->faction && eps[n_eps].hdr.n_mac > 0) {
                    n_eps++;
                } else {
                    free_traj(&eps[n_eps]);
                }
            } else {
                fprintf(stderr, "Invalid trajectory: %s\n", full);
                free_traj(&eps[n_eps]);
                return 5;
            }
        } while (FindNextFileA(hFind, &fd));
        FindClose(hFind);
    }

    if (n_eps == 0) {
        fprintf(stderr, "No valid .traj files found in %s for faction %d\n", traj_dir, model->faction);
        free(eps); free(opt); free(model);
        return 4;
    }

    // A mixed update is opt-in. Never relabel the V4 source or weaken the
    // generation/likelihood checks. GAE still terminates at each episode.
    if (mixed_expert_eps) {
        int expert = 0, pairs = 0;
        for (int e = 0; e < n_eps; ++e) {
            expert += eps[e].hdr.diff == 3;
            pairs += eps[e].hdr.diff == GYM_SELFPLAY_DIFF;
        }
        if (expert != mixed_expert_eps || !pairs || expert+pairs != n_eps) {
            fprintf(stderr, "Invalid mixed rollouts: expert=%d selfplay=%d total=%d\n", expert, pairs, n_eps);
            return 5;
        }
        printf("[MIXED_ROLLOUT] expert=%d selfplay=%d\n", expert, pairs);
    }
    // Aggregate telemetry + compute GAE advantages on Macro, map by t_sec to Micro/PT!
    int wins = 0, losses = 0, draws = 0;
    double sum_vp = 0, sum_sec = 0, sum_k = 0, sum_l = 0, sum_vk = 0;
    double sum_bldg = 0, sum_units = 0, sum_mt = 0, sum_rew = 0;
    int t3_cnt = 0, t4_cnt = 0;
    long long tot_cok = 0, tot_cfl = 0;
    int tot_mac = 0, tot_mic = 0;

    Moments adv_stats[4] = {0};
    int min_gen = model->generation, max_gen = -1, lagged = 0;
    int local_i = 0, local_p = 0;

    for (int e = 0; e < n_eps; ++e) {
        LoadedTraj *tr = &eps[e];
        if (tr->hdr.model_gen < min_gen) min_gen = tr->hdr.model_gen;
        if (tr->hdr.model_gen > max_gen) max_gen = tr->hdr.model_gen;
        lagged += (tr->hdr.model_gen != model->generation);
        if (strict_gen && tr->hdr.model_gen != model->generation) {
            fprintf(stderr, "Expected generation %d, got %d in %s\n", model->generation, tr->hdr.model_gen, tr->path);
            return 5;
        }
        if (strict_gen && (tr->hdr.magic != GYM_TRAJ_MAGIC || (!mixed_expert_eps && tr->hdr.diff != eps[0].hdr.diff))) {
            fprintf(stderr,"Synchronous PPO requires V4 and a single difficulty unless explicitly mixed: %s\n",tr->path);
            return 5;
        }
        // V4 carries complete, outcome-dominated team returns. Check
        // the consumed steps, not just a formatted log or the batch average.
        if (tr->hdr.magic == GYM_TRAJ_MAGIC) {
            double team = 0.0;
            for (int t = 0; t < tr->hdr.n_mac; ++t) team += tr->mac[t].reward;
            if (!isfinite(team) || !isfinite(tr->hdr.total_reward) ||
                fabs(team - tr->hdr.total_reward) > 0.001 ||
                tr->hdr.winner < -1 || tr->hdr.winner > 1 ||
                (tr->hdr.winner != 0 && (team * tr->hdr.winner <= 0 || tr->hdr.total_reward * tr->hdr.winner <= 0))) {
                fprintf(stderr, "Invalid V4 return: winner=%d sum=%.6f header=%.6f in %s\n",
                        tr->hdr.winner, team, tr->hdr.total_reward, tr->path);
                return 7;
            }
            printf("[V4_RETURN] worker=%d winner=%d sum=%.6f header=%.6f\n",
                   tr->hdr.worker_id, tr->hdr.winner, team, tr->hdr.total_reward);
        }
        if (tr->hdr.winner > 0) wins++;
        else if (tr->hdr.winner < 0) losses++;
        else draws++;
        sum_vp += (double)(tr->hdr.own_vp - tr->hdr.opp_vp);
        sum_sec += (double)tr->hdr.game_sec;
        sum_k += (double)tr->hdr.k_sq;
        sum_l += (double)tr->hdr.l_sq;
        sum_vk += (double)tr->hdr.k_veh;
        sum_bldg += (double)tr->hdr.bldg_done;
        sum_units += (double)tr->hdr.units_done;
        sum_mt += (double)tr->hdr.mt_done;
        sum_rew += (double)tr->hdr.total_reward;
        t3_cnt += tr->hdr.t3_done ? 1 : 0;
        t4_cnt += tr->hdr.t4_done ? 1 : 0;
        tot_cok += tr->hdr.cmds_ok;
        tot_cfl += tr->hdr.cmds_fail;
        tot_mac += tr->hdr.n_mac;
        tot_mic += tr->hdr.n_mic;

        int T = tr->hdr.n_mac;
        float *vals = (float *)calloc((size_t)(T + 1), sizeof(float));
        for (int t = 0; t < T; ++t) {
            float cinp[PPO_CRITIC_MAC_IN];
            memcpy(cinp, tr->mac[t].x, sizeof(float) * MAC_IN);
            memcpy(cinp + MAC_IN, tr->mac[t].h_in, sizeof(float) * MAC_H);
            vals[t] = ppo_critic_eval(opt->critic.w, PPO_CRITIC_MAC_IN, PPO_CRITIC_MAC_HID, cinp, NULL, NULL);
        }
        const bool vp_returns = tr->hdr.magic == GYM_TRAJ_MAGIC;
        const float gamma = vp_returns ? 0.999f : 0.996f;
        const float gae_lam = vp_returns ? 0.994f : 0.975f;
        float gae = 0.0f, full_return = 0.0f;
        for (int t = T - 1; t >= 0; --t) {
            float v_next = (t + 1 < T) ? vals[t + 1] : 0.0f;
            float delta = tr->mac[t].reward + gamma * v_next - vals[t];
            gae = delta + gamma * gae_lam * gae;
            // Blend the Monte Carlo return on complete games into GAE so
            // early decisions receive a result signal even before the critic fits.
            full_return += tr->mac[t].reward;
            tr->mac_adv[t] = vp_returns ? 0.80f * gae + 0.20f * (full_return - vals[t]) : gae;
            tr->mac_ret[t] = tr->mac_adv[t] + vals[t];
            if (tr->mac[t].n_cands>1) observe(&adv_stats[ACT_MACRO], tr->mac_adv[t]);
            if (tr->mac[t].gate_mask) observe(&adv_stats[ACT_GATE], tr->mac_adv[t]);
        }
        free(vals);

        // Map macro step advantage to micro & pt steps by matching t_sec
        int mi = 0;
        for (int i = 0; i < tr->hdr.n_mic; ++i) {
            while (mi + 1 < T && tr->mac[mi + 1].t_sec <= tr->mic[i].t_sec + 0.05f) mi++;
            float bonus = tr->hdr.magic != GYM_TRAJ_MAGIC_V2 ? tr->mic[i].reward : 0;
            tr->mic_adv[i] = tr->mac_adv[mi] + bonus;
            local_i += bonus != 0;
            // Forced emergency actions have zero policy gradient. Use the
            // same population for normalization, router balance and KL.
            if (micro_choice(tr->mic+i)) observe(&adv_stats[1], tr->mic_adv[i]);
        }
        mi = 0;
        for (int i = 0; i < tr->hdr.n_pt; ++i) {
            while (mi + 1 < T && tr->mac[mi + 1].t_sec <= tr->pt[i].t_sec + 0.05f) mi++;
            float bonus = tr->hdr.magic != GYM_TRAJ_MAGIC_V2 ? tr->pt[i].reward : 0;
            tr->pt_adv[i] = tr->mac_adv[mi] + bonus;
            local_p += bonus != 0;
            if (tr->pt[i].n_cands > 1) observe(&adv_stats[2], tr->pt_adv[i]);
        }
    }

    for (int h = 0; h < 4; ++h) finish_moments(&adv_stats[h]);
    printf("[ROLLOUT] behavior_gen=%d..%d lagged=%d/%d samples=%d/%d/%d local=%d/%d\n",
           min_gen, max_gen, lagged, n_eps, tot_mac, tot_mic, adv_stats[2].n, local_i, local_p);

    float *grad_w = (float *)calloc(COH2_LNN_MOE_PARAMS, sizeof(float));
    float *grad_c = (float *)calloc(PPO_CRITIC_MAC_P, sizeof(float));

    float last_mac_kl = 0.0f, last_mic_kl = 0.0f, last_pt_kl = 0.0f;
    int ep_done = 0;
    /* The shared block can move only while both heads have budget. */
    lr_mult[ACT_SHARED] = .1f*fminf(lr_mult[ACT_MACRO],lr_mult[ACT_GATE]);
    int applied[ACT_GROUPS] = {0};
    bool frozen[ACT_GROUPS] = {false};
    float last_gate_kl = 0;
    bool shared_pending = false;
    const float inv_action = 1.f/fmaxf(1.f,(float)adv_stats[ACT_MACRO].n);
    const float inv_gate = 1.f/fmaxf(1.f,(float)adv_stats[ACT_GATE].n);
    float *previous = malloc(sizeof(model->w));
    NativeOptState *prior = malloc(sizeof(*opt));
    if (!previous || !prior) return 6;
    // Final pass measures the policy that will actually be published.
    for (int epoch = 0; epoch <= epochs; ++epoch) {
        bool measure = epoch == epochs;
        memset(grad_w, 0, sizeof(float) * COH2_LNN_MOE_PARAMS);
        memset(grad_c, 0, sizeof(float) * PPO_CRITIC_MAC_P);

        double kl_m_sum = 0.0, kl_i_sum = 0.0, kl_p_sum = 0.0;
        int kl_m_n = 0, kl_i_n = 0, kl_p_n = 0, kl_g_n = 0;
        double kl_g_sum = 0, mac_top = 0;
        double pt_entropy = 0, pt_top = 0;
        double mic_entropy = 0, mic_top = 0, mic_cold = 0, pt_cold = 0;
        int mic_peaked = 0, mic_sampled = 0;
        int pt_peaked = 0, pt_saturated = 0, pt_logits = 0, pt_vp = 0;
        float inv_m = 1.0f / (float)(tot_mac > 0 ? tot_mac : 1);
        float inv_i = 1.0f / (float)(adv_stats[1].n > 0 ? adv_stats[1].n : 1);
        float inv_p = 1.0f / (float)(adv_stats[2].n > 0 ? adv_stats[2].n : 1);

        // Expert load-balance tracking (SwitchMoE aux loss: minimize +aux_coef * E * sum(f_e * P_e))
        float mac_ecnt[MAC_EXPERTS] = {0};
        float mic_ecnt[MIC_EXPERTS] = {0};
        for (int e = 0; !measure && e < n_eps; ++e) {
            LoadedTraj *tr = &eps[e];
            for (int t = 0; t < tr->hdr.n_mac; ++t) {
                Coh2MacroCache mc;
                float out[MAC_OUT];
                coh2_macro_forward_cache(model, tr->mac[t].h_in, tr->mac[t].x, tr->mac[t].dt, out, &mc);
                mac_ecnt[mc.e1] += 0.5f; mac_ecnt[mc.e2] += 0.5f;
            }
            for (int i = 0; i < tr->hdr.n_mic; ++i) {
                if (!micro_choice(tr->mic+i)) continue;
                Coh2MicroCache sc;
                float out[MIC_OUT];
                coh2_micro_forward_cache(model, tr->mic[i].h_in, tr->mic[i].x, tr->mic[i].dt, out, &sc);
                mic_ecnt[sc.e1] += 0.5f; mic_ecnt[sc.e2] += 0.5f;
            }
        }
        float mac_aux_g[MAC_EXPERTS] = {0}, mic_aux_g[MIC_EXPERTS] = {0};
        for (int ex = 0; ex < MAC_EXPERTS; ++ex) {
            float f = mac_ecnt[ex] * inv_m;
            mac_aux_g[ex] = aux_coef * (float)MAC_EXPERTS * f * inv_m;
        }
        for (int ex = 0; ex < MIC_EXPERTS; ++ex) {
            float f = mic_ecnt[ex] * inv_i;
            mic_aux_g[ex] = aux_coef * (float)MIC_EXPERTS * f * inv_i;
        }

        // Exact PPO backward pass (MINIMIZING L = -L_dual - ent_coef * H + aux_coef * L_aux)
        for (int e = 0; e < n_eps; ++e) {
            LoadedTraj *tr = &eps[e];
            float tMac  = fmaxf(0.05f, tr->hdr.temp_mac);
            float tMic  = fmaxf(0.05f, tr->hdr.temp_mic);
            float tPt   = fmaxf(0.05f, tr->hdr.temp_pt);
            float tGate = fmaxf(0.05f, tr->hdr.temp_gate);
            const float pt_scale = tr->hdr.magic == GYM_TRAJ_MAGIC && tr->hdr.faction == COH2_FAC_SOVIET ? GYM_SOV_PT_SCALE : 1.0f;

            // 1. Macro steps + Critic update
            for (int t = 0; t < tr->hdr.n_mac; ++t) {
                const GymMacStep *st = &tr->mac[t];
                float adv = norm_adv(&adv_stats[0], tr->mac_adv[t]);

                // Critic MSE loss gradient: d(0.5*(v-ret)^2)/dv = (v - ret) * inv_m
                float cinp[PPO_CRITIC_MAC_IN], cs1[PPO_CRITIC_MAC_HID], chid[PPO_CRITIC_MAC_HID];
                memcpy(cinp, st->x, sizeof(float) * MAC_IN);
                memcpy(cinp + MAC_IN, st->h_in, sizeof(float) * MAC_H);
                float vpred = ppo_critic_eval(opt->critic.w, PPO_CRITIC_MAC_IN, PPO_CRITIC_MAC_HID, cinp, cs1, chid);
                float dv = coh2_clampf(vpred - tr->mac_ret[t], -3.0f, 3.0f) * inv_m;
                ppo_critic_backward(opt->critic.w, grad_c, PPO_CRITIC_MAC_IN, PPO_CRITIC_MAC_HID, cinp, cs1, chid, dv);

                Coh2MacroCache mc;
                float out[MAC_OUT];
                coh2_macro_forward_cache(model, st->h_in, st->x, st->dt, out, &mc);
                float d_out[MAC_OUT] = {0};

                if (st->n_cands > 1 && st->chosen_ci >= 0 && st->chosen_ci < st->n_cands) {
                    float logits[GYM_MAX_MAC_CANDS], probs[GYM_MAX_MAC_CANDS];
                    for (int c = 0; c < st->n_cands; ++c) logits[c] = out[st->cand_idx[c]] + st->cand_bias[c];
                    compute_softmax_probs(logits, st->n_cands, tMac, probs);
                    float lp_new = logf(fmaxf(1e-7f, probs[st->chosen_ci]));
                    float log_r = coh2_clampf(lp_new - st->logp_cand, -4.0f, 4.0f);
                    float ratio = expf(log_r);
                    kl_m_sum += sampled_kl(log_r);
                    kl_m_n++;
                    float dlp = ppo_dual_clip_dlogp(ratio, adv, clip_eps, 3.0f, inv_action, NULL);
                    float dnegH[GYM_MAX_MAC_CANDS], top=0;
                    entropy_gradient(logits,st->n_cands,fmaxf(tMac,entropy_temp),dnegH);
                    for (int c=0;c<st->n_cands;++c) {
                        top=fmaxf(top,probs[c]);
                        d_out[st->cand_idx[c]] += dlp*((c==st->chosen_ci)-probs[c])/tMac
                                               + ent_coef*inv_action*dnegH[c];
                    }
                    mac_top+=top;
                }
                if (st->gate_mask) {
                    static const int gidx[3] = {19, 20, 21};
                    static const float gbias[3] = {0.0f, -0.6f, 0.25f};
                    float lp_g = 0.0f;
                    float p_g[3] = {0};
                    for (int b = 0; b < 3; ++b) {
                        if (!(st->gate_mask & (1u << b))) continue;
                        float z = coh2_clampf((out[gidx[b]] + gbias[b]) / tGate, -20.0f, 20.0f);
                        p_g[b] = 1.0f / (1.0f + expf(-z));
                        bool tk = (st->gate_taken & (1u << b)) != 0;
                        lp_g += logf(fmaxf(1e-7f, tk ? p_g[b] : (1.0f - p_g[b])));
                    }
                    float log_r = coh2_clampf(lp_g - st->logp_gates, -4.0f, 4.0f);
                    float ratio = expf(log_r);
                    kl_g_sum += sampled_kl(log_r);
                    ++kl_g_n;
                    float gate_adv = norm_adv(&adv_stats[ACT_GATE], tr->mac_adv[t]);
                    float dlp = ppo_dual_clip_dlogp(ratio, gate_adv, clip_eps, 3.0f, inv_gate, NULL);
                    float invT = 1.0f / tGate;
                    for (int b = 0; b < 3; ++b) {
                        if (!(st->gate_mask & (1u << b))) continue;
                        float y = (st->gate_taken & (1u << b)) ? 1.0f : 0.0f;
                        float p = p_g[b];
                        float neg_dH = p * (1.f - p) * logf(fmaxf(p,1e-7f)/fmaxf(1.f-p,1e-7f));
                        d_out[gidx[b]] += (dlp * (y - p) + ent_coef*inv_gate*neg_dH)*invT;
                    }
                }
                if (measure || (frozen[ACT_MACRO] && frozen[ACT_GATE])) continue;
                float rprobs[MAC_EXPERTS];
                compute_softmax_probs(mc.rlog, MAC_EXPERTS, 1.0f, rprobs);
                float aux_r[MAC_EXPERTS];
                for (int ex = 0; ex < MAC_EXPERTS; ++ex) {
                    float s = 0.0f;
                    for (int ex2 = 0; ex2 < MAC_EXPERTS; ++ex2)
                        s += mac_aux_g[ex2] * rprobs[ex2] * (((ex == ex2) ? 1.0f : 0.0f) - rprobs[ex]);
                    aux_r[ex] = s;
                }
                float dh_prev[MAC_H];
                coh2_macro_backward(model, &mc, d_out, NULL, aux_r, grad_w, dh_prev);
            }

            // 2. Micro steps
            for (int i = 0; i < tr->hdr.n_mic; ++i) {
                const GymMicStep *st = &tr->mic[i];
                int leg[12], nL = 0, chosen_ci = -1;
                for (int k = 0; k < 12; ++k) {
                    if (st->ord_mask & (1u << k)) {
                        if (k == st->chosen_ord) chosen_ci = nL;
                        leg[nL++] = k;
                    }
                }
                if (nL <= 1 || chosen_ci < 0) continue;
                float adv = norm_adv(&adv_stats[1], tr->mic_adv[i]);

                Coh2MicroCache sc;
                float out[MIC_OUT];
                coh2_micro_forward_cache(model, st->h_in, st->x, st->dt, out, &sc);
                float logits[12], probs[12];
                for (int c = 0; c < nL; ++c) logits[c] = out[leg[c]] + st->ord_bias[leg[c]];
                compute_softmax_probs(logits, nL, tMic, probs);
                if (!epoch) {
                    float top=0;
                    for (int c=0; c<nL; ++c) {
                        top=fmaxf(top,probs[c]);
                        mic_entropy-=probs[c]*logf(fmaxf(1e-7f,probs[c]));
                    }
                    mic_top+=top;
                    mic_cold+=top_at(logits,nL,.16f);
                    mic_peaked+=top>0.98f;
                    mic_sampled+=probs[chosen_ci]<top;
                }
                float lp_new = logf(fmaxf(1e-7f, probs[chosen_ci]));
                float log_r = coh2_clampf(lp_new - st->logp_ord, -4.0f, 4.0f);
                float ratio = expf(log_r);
                kl_i_sum += sampled_kl(log_r);
                kl_i_n++;
                if (measure || frozen[1]) continue;
                float dlp = ppo_dual_clip_dlogp(ratio, adv, clip_eps, 3.0f, inv_i, NULL);
                float invT = 1.0f / tMic;
                float dnegH[12];
                entropy_gradient(logits,nL,fmaxf(tMic,entropy_temp),dnegH);
                float d_out[MIC_OUT] = {0};
                for (int c = 0; c < nL; ++c) {
                    float g = dlp * (((c == chosen_ci) ? 1.0f : 0.0f) - probs[c]) * invT;
                    g += ent_coef * inv_i * dnegH[c];
                    d_out[leg[c]] += g;
                }
                float rprobs[MIC_EXPERTS];
                compute_softmax_probs(sc.rlog, MIC_EXPERTS, 1.0f, rprobs);
                float aux_r[MIC_EXPERTS];
                for (int ex = 0; ex < MIC_EXPERTS; ++ex) {
                    float s = 0.0f;
                    for (int ex2 = 0; ex2 < MIC_EXPERTS; ++ex2)
                        s += mic_aux_g[ex2] * rprobs[ex2] * (((ex == ex2) ? 1.0f : 0.0f) - rprobs[ex]);
                    aux_r[ex] = s;
                }
                float dh_prev[MIC_H];
                coh2_micro_backward(model, &sc, d_out, NULL, aux_r, grad_w, dh_prev, NULL);
            }

            // 3. PT_SCORER steps
            for (int i = 0; i < tr->hdr.n_pt; ++i) {
                const GymPtStep *st = &tr->pt[i];
                if (st->n_cands <= 1 || st->chosen_ci < 0 || st->chosen_ci >= st->n_cands) continue;
                float adv = norm_adv(&adv_stats[2], tr->pt_adv[i]);
                Coh2PtCache pcs[GYM_MAX_PT_CANDS];
                float logits[GYM_MAX_PT_CANDS], probs[GYM_MAX_PT_CANDS];
                for (int c = 0; c < st->n_cands; ++c) {
                    float res = coh2_point_score_forward_cache(model, st->sq_h, st->pf[c], &pcs[c]);
                    logits[c] = st->base_sc[c] + pt_scale * res;
                    if (!epoch) { ++pt_logits; pt_saturated += fabsf(res) > 5.7f; }
                }
                compute_softmax_probs(logits, st->n_cands, tPt, probs);
                if (!epoch) {
                    float top = 0;
                    for (int c = 0; c < st->n_cands; ++c) {
                        top = fmaxf(top, probs[c]);
                        pt_entropy -= probs[c]*logf(fmaxf(1e-7f,probs[c]));
                    }
                    pt_top += top;
                    pt_cold+=top_at(logits,st->n_cands,.16f);
                    pt_peaked += top > 0.98f;
                    pt_vp += st->pf[st->chosen_ci][0] > 0.5f;
                }
                float lp_new = logf(fmaxf(1e-7f, probs[st->chosen_ci]));
                float log_r = coh2_clampf(lp_new - st->logp_pt, -4.0f, 4.0f);
                float ratio = expf(log_r);
                kl_p_sum += sampled_kl(log_r);
                kl_p_n++;
                if (measure || frozen[2]) continue;
                float dlp = ppo_dual_clip_dlogp(ratio, adv, clip_eps, 3.0f, inv_p, NULL);
                float invT = 1.0f / tPt;
                float dnegH[GYM_MAX_PT_CANDS];
                entropy_gradient(logits,st->n_cands,fmaxf(tPt,entropy_temp),dnegH);
                for (int c = 0; c < st->n_cands; ++c) {
                    float dres = dlp * (((c == st->chosen_ci) ? 1.0f : 0.0f) - probs[c]) * invT;
                    dres += ent_coef * inv_p * dnegH[c];
                    coh2_point_score_backward(model, &pcs[c], pt_scale*dres, grad_w, NULL);
                }
            }
        }

        if (!epoch) printf("[MAC] choices=%d/%d top=%.6f gates=%d lrMult=%.3f/%.3f shared=%.3f\n",
            kl_m_n,tot_mac,kl_m_n?mac_top/kl_m_n:0.,kl_g_n,lr_mult[ACT_MACRO],lr_mult[ACT_GATE],lr_mult[ACT_SHARED]);
        if (!epoch && kl_i_n && kl_p_n)
            printf("[SAME_STATES] temp=0.16 mic_top=%.6f pt_top=%.6f target_kl=%.6f entropy_temp=%.3f\n",
                   mic_cold/kl_i_n,pt_cold/kl_p_n,target_kl,entropy_temp);
        if (!epoch && kl_i_n) printf("[MIC] choices=%d/%d entropy=%.6f top=%.6f peaked=%d nonmax=%d\n",
            kl_i_n,tot_mic,mic_entropy/kl_i_n,mic_top/kl_i_n,mic_peaked,mic_sampled);
        if (!epoch && kl_p_n) printf("[PT] vp=%d/%d entropy=%.5f top=%.5f peaked=%d/%d saturated=%d/%d\n",
            pt_vp,kl_p_n,pt_entropy/kl_p_n,pt_top/kl_p_n,pt_peaked,kl_p_n,pt_saturated,pt_logits);
        last_mac_kl = kl_m_n > 0 ? (float)(kl_m_sum / (double)kl_m_n) : 0.0f;
        last_mic_kl = kl_i_n > 0 ? (float)(kl_i_sum / (double)kl_i_n) : 0.0f;
        last_pt_kl  = kl_p_n > 0 ? (float)(kl_p_sum / (double)kl_p_n) : 0.0f;
        const float gate_kl = kl_g_n ? (float)(kl_g_sum / kl_g_n) : 0;
        float kl[4] = {last_mac_kl,last_mic_kl,last_pt_kl,gate_kl};
        const int counts[4] = {kl_m_n,kl_i_n,kl_p_n,kl_g_n};
        last_gate_kl=gate_kl;
        for (int h=0;h<4;++h) {
            if (!isfinite(kl[h])) return 7;
            if (!epoch && strict_gen && kl[h]>1e-5f) {
                fprintf(stderr,"Rollout likelihood mismatch before synchronous update\n");
                return 7;
            }
        }
        /* A change in shared features can affect both heads. Undo that step
           first, then recompute likelihoods before assigning any blame to an
           output layer. Remeasurements never take a critic or Adam step. */
        bool retry=false;
        bool undo[ACT_GROUPS]={false};
        if (shared_pending && (kl[ACT_MACRO]>max_kl || kl[ACT_GATE]>max_kl)) {
            undo[ACT_SHARED]=true;
            printf("[KL_SHARED] epoch=%d m=%.8f g=%.8f rollback=1\n",epoch,kl[ACT_MACRO],kl[ACT_GATE]);
        } else {
            for (int h=0;h<4;++h) {
                if (frozen[h]) continue;
                if (!counts[h] || !lr_mult[h]) frozen[h]=true;
                else if (kl[h]>max_kl) {
                    printf("[KL_STOP] group=%d epoch=%d kl=%.8f gate=%.8f rollback=%d\n",
                           h,epoch,kl[h],gate_kl,applied[h]>0);
                    undo[h]=applied[h]>0;
                    frozen[h]=true;
                } else if (target_kl>0 && applied[h] && kl[h]>=target_kl) {
                    printf("[KL_TARGET] group=%d epoch=%d kl=%.8f gate=%.8f\n",h,epoch,kl[h],gate_kl);
                    frozen[h]=true;
                }
            }
        }
        shared_pending=false;
        for (int h=0;h<ACT_GROUPS;++h) if (undo[h]) {
            for (int j=0;j<COH2_LNN_MOE_PARAMS;++j) if ((int)actor_group(j)==h) {
                model->w[j]=previous[j];
                opt->m[j]=prior->m[j];
                opt->v[j]=prior->v[j];
            }
            --opt->step[h]; --applied[h];
            frozen[h]=retry=true;
        }
        if (retry) { --epoch; continue; }
        if (measure) break;
        frozen[ACT_SHARED] |= frozen[ACT_MACRO] || frozen[ACT_GATE];
        double gn2[ACT_GROUPS]={0};
        float norm[ACT_GROUPS]={0},scale[ACT_GROUPS],bc1[ACT_GROUPS],bc2[ACT_GROUPS];
        const float b1=.9f,b2=.999f;
        for (int j=0;j<COH2_LNN_MOE_PARAMS;++j) {
            int h=actor_group(j);
            if (h!=ACT_UNUSED) gn2[h]+=(double)grad_w[j]*grad_w[j];
        }
        for (int h=0;h<ACT_GROUPS;++h) {
            if (frozen[h]) continue;
            norm[h]=(float)sqrt(gn2[h]);
            if (!isfinite(norm[h])) { fprintf(stderr,"Nonfinite gradient in group %d\n",h); return 7; }
            if (!norm[h] || (h==ACT_SHARED && (frozen[ACT_MACRO] || frozen[ACT_GATE]))) {
                frozen[h]=true;
                continue;
            }
            scale[h]=norm[h]>1.5f ? 1.5f/norm[h] : 1.f;
            int step=++opt->step[h];
            ++applied[h];
            bc1[h]=1.f-powf(b1,(float)step);
            bc2[h]=1.f-powf(b2,(float)step);
        }
        shared_pending=!frozen[ACT_SHARED];
        for (int j=0;j<COH2_LNN_MOE_PARAMS;++j) {
            int h=actor_group(j);
            if (h==ACT_UNUSED || frozen[h]) continue;
            previous[j]=model->w[j];
            prior->m[j]=opt->m[j];
            prior->v[j]=opt->v[j];
            float g=grad_w[j]*scale[h];
            opt->m[j]=b1*opt->m[j]+(1.f-b1)*g;
            opt->v[j]=b2*opt->v[j]+(1.f-b2)*g*g;
            float mh=opt->m[j]/bc1[h], vh=opt->v[j]/bc2[h];
            model->w[j]-=lr*lr_mult[h]*(mh/(sqrtf(vh)+1e-8f)+l2_decay*model->w[j]);
            if (!isfinite(model->w[j])) return 7;
            model->w[j]=coh2_clampf(model->w[j],-12.f,12.f);
        }
        printf("[GRAD epoch=%d] norm(m=%.8g,i=%.8g,p=%.8g,g=%.8g,shared=%.8g) preKL(m=%.8f,i=%.8f,p=%.8f,g=%.8f)\n",
               epoch+1,norm[0],norm[1],norm[2],norm[3],norm[4],kl[0],kl[1],kl[2],kl[3]);
        // Adam DESCENT on Macro Critic MSE loss
        opt->critic.t++;
        float cbc1 = 1.0f - powf(b1, (float)opt->critic.t);
        float cbc2 = 1.0f - powf(b2, (float)opt->critic.t);
        float clr = lr * 3.0f;
        for (int i = 0; i < PPO_CRITIC_MAC_P; ++i) {
            float cg = coh2_clampf(grad_c[i], -2.0f, 2.0f);
            if (!isfinite(grad_c[i])) return 7;
            opt->critic.m[i] = b1 * opt->critic.m[i] + (1.0f - b1) * cg;
            opt->critic.v[i] = b2 * opt->critic.v[i] + (1.0f - b2) * cg * cg;
            opt->critic.w[i] -= clr * ((opt->critic.m[i] / cbc1) / (sqrtf(opt->critic.v[i] / cbc2) + 1e-8f));
            if (!isfinite(opt->critic.w[i])) return 7;
        }
        ep_done++;
    }

    free(previous);
    free(prior);
    printf("[ACTOR] applied(m=%d,i=%d,p=%d,g=%d) shared=%d\n",
           applied[0],applied[1],applied[2],applied[3],applied[4]);
    if (!applied[0] && !applied[1] && !applied[2] && !applied[3]) {
        fprintf(stderr, "No safe actor step, refusing to publish.\n");
        return 8;
    }
    model->generation++;
    if (!coh2_model_save(model_path, model) || !save_opt_state(opt_path, opt)) {
        fprintf(stderr, "Checkpoint write failed, keeping trajectories.\n");
        return 9;
    }

    if (delete_after) {
        for (int e = 0; e < n_eps; ++e) DeleteFileA(eps[e].path);
    }

    float wr = 100.0f * (float)wins / (float)n_eps;
    printf("[NATIVE-PPO gen=%d fac=%s eps=%d] WR=%5.1f%% (%dW/%dL/%dD) dVP=%+6.1f sec=%.0f K/L=%.1f/%.1f VK=%.1f B=%.1f U=%.1f T3=%.0f%% T4=%.0f%% MT=%.2f cmd=%lld/%lld rew=%+.3f | ep=%d KL(m=%.8f,i=%.8f,p=%.8f,g=%.8f)\n",
           model->generation, model->faction == 0 ? "SOV" : "GER", n_eps,
           wr, wins, losses, draws, sum_vp / n_eps, sum_sec / n_eps,
           sum_k / n_eps, sum_l / n_eps, sum_vk / n_eps,
           sum_bldg / n_eps, sum_units / n_eps,
           100.0 * t3_cnt / n_eps, 100.0 * t4_cnt / n_eps, sum_mt / n_eps,
           tot_cok, tot_cfl, sum_rew / n_eps,
           ep_done, last_mac_kl, last_mic_kl, last_pt_kl, last_gate_kl);

    for (int e = 0; e < n_eps; ++e) free_traj(&eps[e]);
    free(eps); free(grad_w); free(grad_c); free(opt); free(model);
    return 0;
}
