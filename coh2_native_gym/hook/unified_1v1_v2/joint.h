#pragma once
// Fixed-width U1V2 policy and episode suffix, shared by both bridges and PPO.
#include "coh2_lnn_moe.h"
#include "gym_traj.h"
enum { J_DIM=184, J_HEADS=24, J_EXTRA=J_HEADS*J_DIM, J_COUNT=COH2_LNN_MOE_PARAMS+J_EXTRA,
       J_MAGIC=0x32563155, J_TRAJ=0x32544a55 };
typedef struct { int32_t magic,side,gen,count; } JHeader;
typedef struct { float w[J_HEADS][J_DIM]; } JActions;
typedef struct { int32_t magic,pid,sample,count; } JSuffix;
typedef struct {
    int32_t frame,sid,mask,action,status,target,point,alive;
    float sec,logp,margin,hold,readSec,endSec,hp0,hp1,progress,x[J_DIM];
} JDecision;

static inline int j_family(int mask) {
    for(int k=1;k<=J_HEADS;k++) if(mask==(1|(1<<k))) return k;
    return 0;
}
static inline bool j_allowed(int k,int side) {
    if(k<1 || k>J_HEADS) return false;
    if(k>=7 && k<=12 || k==18 || k==19) return !side;
    if(k>=13 && k<=17 || k>=20 && k<=22) return !!side;
    return true;
}
static inline float j_reward(int sign,float own,float enemy) {
    return 2.5f*sign+1.4f*(own-enemy)/500.f;
}
static inline double j_score(const JActions *a,int k,const float *x) {
    double s=0;
    for(int i=0;i<J_DIM;i++) s+=(double)a->w[k-1][i]*x[i];
    return s;
}
// Same behavior distribution for sampling, replay, gradient and KL.
static inline double j_logit(const JActions *a,int k,const float *x,bool explore) {
    return j_score(a,k,x)-(explore && (k==1 || k==5 || k==7) ? 1. : 0.);
}
static inline int j_greedy(int k,double score) {
    return score>0 ? k : 0;
}
static inline bool j_load(const char *path,Coh2LnnMoeModel *base,JActions *head) {
    FILE *f=fopen(path,"rb");
    if(!f) return false;
    JHeader h;
    bool ok=fread(&h,sizeof(h),1,f)==1 && h.magic==J_MAGIC && h.count==J_COUNT &&
        (h.side==0 || h.side==1) && h.gen>0 && fread(base->w,sizeof(base->w),1,f)==1 &&
        fread(head,sizeof(*head),1,f)==1 && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if(!ok) return false;
    for(int i=0;i<COH2_LNN_MOE_PARAMS;i++) if(!isfinite(base->w[i])) return false;
    for(int k=0;k<J_HEADS;k++) for(int i=0;i<J_DIM;i++) if(!isfinite(head->w[k][i])) return false;
    base->faction=h.side; base->generation=h.gen; base->stage=3; base->loaded=true;
    return true;
}
