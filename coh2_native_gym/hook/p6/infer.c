/* Reentrant C ABI. One immutable model per handle. Caller owns recurrent state. */
#ifdef REFERENCE
#include "reference.h"
#define VALUE_OFFSET (24+8*97961)
#else
#include "team_v2.h"
#define VALUE_OFFSET (36+8*304641)
_Static_assert(COH2_LNN_MOE_PARAMS==304641 && sizeof(TeamHeader)==48,"actor layout");
#endif
#include "kernels.h"
#define API __declspec(dllexport)
typedef struct { Coh2LnnMoeModel model; float value[PPO_CRITIC_TOTAL_P]; } Policy;

API Policy *policy_open(const char *file, const char *opt) {
    Policy *p=calloc(1,sizeof *p);
    if (!p || !coh2_model_load(file,&p->model)) { free(p); return NULL; }
    FILE *f=fopen(opt,"rb");
    if (!f) { free(p); return NULL; }
    int32_t h[4];
    bool ok=fread(h,sizeof h,1,f)==1;
#ifdef REFERENCE
    ok=ok && h[0]==0x4e4f5033;
#else
    ok=ok && h[0]==0x36504f54 && h[1]==p->model.faction && h[2]==p->model.team_size && h[3]==p->model.generation;
#endif
    ok=ok && fseek(f,VALUE_OFFSET,SEEK_SET)==0 && fread(p->value,sizeof p->value,1,f)==1
        && !fseek(f,0,SEEK_END) && ftell(f)==VALUE_OFFSET+3*sizeof p->value+4;
    fclose(f);
    for (int i=0;i<PPO_CRITIC_TOTAL_P;i++) if(!isfinite(p->value[i])) ok=false;
    if(!ok) { free(p); return NULL; }
    return p;
}
API void policy_close(Policy *p) { free(p); }

/* Returns all logits (including gates 19..21), both pre-step critics, and
   residuals for n points evaluated against the post-step squad state. */
API int policy_step(const Policy *p, float dt, const float *mx, const float *sx, const float *pf,
                    int n, float *mh, float *sh, float *out) {
    if (!p || n<0 || n>20 || !isfinite(dt)) return 0;
    Coh2MacroState m={0};
    Coh2MicroState s={0};
    float mac[MAC_CAT], mic[MIC_CAT];
    memcpy(m.h,mh,sizeof m.h); memcpy(s.h,sh,sizeof s.h);
    memcpy(mac,mx,MAC_IN*sizeof(float)); memcpy(mac+MAC_IN,mh,sizeof m.h);
    memcpy(mic,sx,MIC_IN*sizeof(float)); memcpy(mic+MIC_IN,sh,sizeof s.h);
    coh2_macro_step(&p->model,&m,mx,dt,out,NULL);
    coh2_micro_step(&p->model,&s,sx,dt,out+30,NULL);
    out[46]=ppo_critic_eval(p->value,MAC_CAT,64,mac,NULL,NULL);
    out[47]=ppo_critic_eval(p->value+PPO_CRITIC_MAC_P,MIC_CAT,48,mic,NULL,NULL);
    for(int i=0;i<n;i++) out[48+i]=coh2_point_score_residual(&p->model,s.h,pf+i*PT_FEAT);
    memcpy(mh,m.h,sizeof m.h); memcpy(sh,s.h,sizeof s.h);
    return 1;
}
