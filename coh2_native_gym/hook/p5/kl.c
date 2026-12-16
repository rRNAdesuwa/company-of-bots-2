/* Read-only, action-mask conditional KL. Share only the forward functions and
   temperature definition. Neither Adam nor the PPO entry point is called. */
#define main p5_unused_updater
#include "../../native_ppo_update.c"
#undef main

static Coh2LnnMoeModel parent, candidate;
static double sums[4];
static int counts[4];

static void categorical(int h, float a[], float b[], int n, float t) {
    if (n<2) return;
    float p[20],q[20];
    for (int i=0;i<n;i++) if (!isfinite(a[i]) || !isfinite(b[i])) exit(5);
    compute_softmax_probs(a,n,t,p);
    compute_softmax_probs(b,n,t,q);
    double s=0, ps=0, qs=0;
    for(int i=0;i<n;i++){ ps+=p[i]; qs+=q[i]; }
    for(int i=0;i<n;i++) s+=(p[i]/ps)*log((p[i]/ps)/(q[i]/qs));
    if(!isfinite(s)) exit(6);
    sums[h]+=fmax(s,0.);
    counts[h]++;
}
static double gate(double x) {
    if(!isfinite(x)) exit(5);
    return 1./(1.+exp(-fmax(-20.,fmin(20.,x))));
}
static void evaluate(const LoadedTraj* t){
    float x[MAC_OUT],y[MAC_OUT],a[20],b[20];
    for(int i=0;i<t->hdr.n_mac;i++){
        const GymMacStep* r=t->mac+i;
        Coh2MacroCache c;
        coh2_macro_forward_cache(&parent,r->h_in,r->x,r->dt,x,&c);
        coh2_macro_forward_cache(&candidate,r->h_in,r->x,r->dt,y,&c);
        for(int j=0;j<r->n_cands;j++){
            a[j]=x[r->cand_idx[j]]+r->cand_bias[j];
            b[j]=y[r->cand_idx[j]]+r->cand_bias[j];
        }
        categorical(0,a,b,r->n_cands,t->hdr.temp_mac);
        if(r->gate_mask){
            static const float bias[]={0,-.6f,.25f};
            for(int j=0;j<3;j++) if(r->gate_mask&(1u<<j)){
                double p=gate((x[19+j]+bias[j])/t->hdr.temp_gate);
                double q=gate((y[19+j]+bias[j])/t->hdr.temp_gate);
                sums[3]+=fmax(0.,p*log(p/q)+(1-p)*log((1-p)/(1-q)));
            }
            counts[3]++;
        }
    }
    for(int i=0;i<t->hdr.n_mic;i++){
        const GymMicStep* r=t->mic+i;
        if(!micro_choice(r)) continue;
        Coh2MicroCache c;
        coh2_micro_forward_cache(&parent,r->h_in,r->x,r->dt,x,&c);
        coh2_micro_forward_cache(&candidate,r->h_in,r->x,r->dt,y,&c);
        int n=0;
        for(int j=0;j<12;j++) if(r->ord_mask&(1u<<j)){
            a[n]=x[j]+r->ord_bias[j]; b[n++]=y[j]+r->ord_bias[j];
        }
        categorical(1,a,b,n,t->hdr.temp_mic);
    }
    for(int i=0;i<t->hdr.n_pt;i++){
        const GymPtStep* r=t->pt+i;
        float scale=t->hdr.faction==0?GYM_SOV_PT_SCALE:1;
        Coh2PtCache c;
        for(int j=0;j<r->n_cands;j++){
            a[j]=r->base_sc[j]+scale*coh2_point_score_forward_cache(&parent,r->sq_h,r->pf[j],&c);
            b[j]=r->base_sc[j]+scale*coh2_point_score_forward_cache(&candidate,r->sq_h,r->pf[j],&c);
        }
        categorical(2,a,b,r->n_cands,t->hdr.temp_pt);
    }
}
int main(int argc,char**argv){
    if(argc<4 || !coh2_model_load(argv[1],&parent) || !coh2_model_load(argv[2],&candidate) ||
        parent.faction!=candidate.faction) return 2;
    for(int i=3;i<argc;i++){
        LoadedTraj t={0};
        if(!load_traj(argv[i],&t) || t.hdr.faction!=parent.faction || t.hdr.magic!=GYM_TRAJ_MAGIC) return 3;
        evaluate(&t);
        free_traj(&t);
    }
    for(int h=0;h<4;h++) printf("%d %.12g\n",counts[h],sums[h]/(counts[h]?counts[h]:1));
    return 0;
}
