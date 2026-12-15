/* MJA3, float32 LE, single squad. No allocation, search, string matching or text assets. */
#ifndef COH2_MJ3_H
#define COH2_MJ3_H
#include "mj.h"

typedef struct {
    float center[208], scale[208], field[256*209], loop[256*128];
    float route[6*129], experts[384*129], project[64*129];
    float action[48*50], trunk1[192*241], trunk2[128*193], motor[53*129];
    float value1[96*65], value2[97], pred1[192*113], pred2[64*193];
    float sensory[192*129], hear[256*193], write[256*48], focus[256*64];
    float anchor[128*193], read1[224*265], read2[160*225], read3[16*161];
} M3Weights;
typedef struct { Coh2LnnMoeModel base; M3Weights w; } M3Net;
typedef struct { float h[128], slow[64], prev[50]; } M3Memory;
typedef struct { float h[128], z[64], drive[256]; } M3State;
typedef struct {
    float mac[19], mic[12], gate[3], query[16], point_keep, value;
} M3Policy;
typedef struct {
    float mx[52],sx[48],hm[64],hs[44],dt;
    float mbias[19],sbias[12],mmask[19],smask[12],gmask[3];
    float pf[20][16],pbias[20],pmask[20],point_order;
} M3Input;
typedef struct {
    M3State before, after;
    M3Policy p;
    float score[20], hs[44];
    int macro, micro, point;
} M3Result;

static inline int m3_load(const char *path,M3Net *dst) {
    FILE *fp=fopen(path,"rb");
    if(!fp) return 0;
    uint32_t h[5];
    memset(dst,0,sizeof(*dst));
    int ok=fread(h,sizeof(h),1,fp)==1 && h[0]==0x33414a4du && h[1]==0 &&
        h[2]==COH2_LNN_MOE_PARAMS && h[3]==sizeof(dst->w)/4 &&
        fread(dst->base.w,sizeof(dst->base.w),1,fp)==1 &&
        fread(&dst->w,sizeof(dst->w),1,fp)==1 && fgetc(fp)==EOF && !ferror(fp);
    fclose(fp);
    if(!ok) return 0;
    uint32_t fnv=mj_checksum(2166136261u,h,16);
    fnv=mj_checksum(fnv,dst->base.w,sizeof(dst->base.w));
    if(mj_checksum(fnv,&dst->w,sizeof(dst->w))!=h[4]) return 0;
    for(size_t j=0;j<h[2];j++) if(!isfinite(dst->base.w[j])) return 0;
    for(size_t j=0;j<h[3];j++) {
        float x;
        memcpy(&x,(const unsigned char *)&dst->w+4*j,4);
        if(!isfinite(x)) return 0;
    }
    dst->base.faction=0;
    dst->base.loaded=true;
    return 1;
}

static inline void m3_project(const M3Weights *w,M3State *s) {
    float r[6];
    mj_affine(r,w->route,s->h,128,6,1);
    int a=0,b=1;
    if(r[1]>r[0]) { a=1;b=0; }
    for(int j=2;j<6;j++) {
        if(r[j]>r[a]) { b=a;a=j; }
        else if(r[j]>r[b]) b=j;
    }
    float p=expf(fmaxf(-16.f,r[b]-r[a])),den=1+p+1e-6f;
    mj_affine(s->z,w->project,s->h,128,64,1);
    for(int j=0;j<64;j++) {
        int ja=64*a+j,jb=64*b+j;
        float va=tanhf(mj_dot(w->experts+128*ja,s->h,128)+w->experts[384*128+ja]);
        float vb=tanhf(mj_dot(w->experts+128*jb,s->h,128)+w->experts[384*128+jb]);
        s->z[j]+=(va+p*vb)/den;
    }
}

static inline void m3_step(const M3Weights *w,M3State *s,const float *old,float dt) {
    float u[256];
    mj_affine(u,w->loop,old,128,256,0);
    for(int j=0;j<256;j++) u[j]+=s->drive[j];
    for(int j=0;j<128;j++) {
        float a=expf(-dt*(.08f+1.92f/(1.f+expf(-u[j]))));
        s->h[j]=a*old[j]+(1-a)*tanhf(u[j+128]);
    }
}
static inline void m3_encode(const M3Weights *w,M3State *s,const float *old,float dt) {
    m3_step(w,s,old,dt);
    m3_project(w,s);
}

static inline void m3_signal(float *x,int payload) {
    for(int j=0;j<16;j++) x[j]=(payload>>j)&1?1.f:-1.f;
    for(int j=0;j<16;j++) {
        x[16+j]=x[j]*x[(j+15)%16];
        x[32+j]=x[j]*x[(j+12)%16];
        x[48+j]=x[j]*x[(j+9)%16];
    }
}

/* Update a slow trace once on receipt. No input means exponential decay in game seconds. */
static inline int m3_intent(const M3Weights *w,const M3State *s,float *slow,float dt,
                            const uint8_t *bytes,size_t n) {
    if(n==0) {
        float keep=expf(-dt/24.f);
        for(int j=0;j<64;j++) slow[j]*=keep;
        return 1;
    }
    if(!bytes || n%3 || n>65535) return 0;
    float x[128]={0},y[192],peak[192],sum[192]={0},h0[128];
    for(int j=0;j<192;j++) peak[j]=-1;
    for(size_t i=0;i<n;i+=3) {
        int a=bytes[i],b=bytes[i+1],c=bytes[i+2];
        if(a<224||a>239||b<128||b>=192||c<128||c>=192||
           (a==224&&b<160)||(a==237&&b>=160)) return 0;
        m3_signal(x,((a&15)<<12)|((b&63)<<6)|(c&63));
        mj_affine(y,w->sensory,x,128,192,1);
        mj_silu(y,192);
        for(int j=0;j<192;j++) { sum[j]+=y[j]; peak[j]=fmaxf(peak[j],y[j]); }
        memcpy(x+64,x,64*4);
    }
    for(int j=0;j<192;j++) peak[j]+=.35f*(sum[j]/(float)(n/3));
    M3State heard;
    mj_affine(heard.drive,w->hear,peak,192,256,1);
    for(int j=0;j<256;j++) heard.drive[j]+=.05f*s->drive[j];
    for(int j=0;j<128;j++) h0[j]=.1f*s->h[j];
    m3_encode(w,&heard,h0,1.6f);
    for(int j=0;j<64;j++) slow[j]=3.5f*tanhf(heard.z[j]);
    return 1;
}

static inline void m3_act(const M3Weights *w,const float *z,const float *delta,
                         const float *prev,const float *mac,const float *mic,
                         const M3Input *in,M3Policy *p) {
    float x[240],a[192],b[128],v[96],r[53];
    for(int j=0;j<64;j++) {x[j]=z[j];x[64+j]=delta[j];x[128+j]=z[j]*delta[j];}
    mj_affine(x+192,w->action,prev,50,48,0);
    mj_affine(a,w->trunk1,x,240,192,1); mj_silu(a,192);
    mj_affine(b,w->trunk2,a,192,128,1); mj_silu(b,128);
    mj_affine(r,w->motor,b,128,53,1);
    float energy=mj_dot(delta,delta,64)/64.f;
    float amp=.08f+energy*energy/(1+energy);
    for(int j=0;j<53;j++) r[j]*=amp;
    float ma=1/(1+r[50]*r[50]),mi=1/(1+r[51]*r[51]);
    p->point_keep=1/(1+r[52]*r[52]);
    for(int j=0;j<19;j++) p->mac[j]=(mac[j]+in->mbias[j])*ma+r[j];
    for(int j=0;j<12;j++) p->mic[j]=(mic[j]+in->sbias[j])*mi+r[19+j];
    for(int j=0;j<3;j++) p->gate[j]=mac[19+j]+r[47+j];
    p->gate[1]-=.6f;p->gate[2]+=.25f;
    memcpy(p->query,r+31,16*4);
    mj_affine(v,w->value1,z,64,96,1); mj_silu(v,96);
    mj_affine(&p->value,w->value2,v,96,1,1);
}

static inline void m3_predict(const M3Weights *w,const float *z,const float *act,float *out) {
    float x[112],a[192];
    memcpy(x,z,64*4);
    mj_affine(x+64,w->action,act,50,48,0);
    mj_affine(a,w->pred1,x,112,192,1);
    mj_silu(a,192);
    mj_affine(out,w->pred2,a,192,64,1);
    for(int j=0;j<64;j++) out[j]+=x[j];
}

static inline int m3_best(const float *scores,const float *mask,int n) {
    int k=-1;
    for(int j=0;j<n;j++) if(mask[j]>0 && (k<0 || scores[j]>scores[k])) k=j;
    return k;
}

static inline void m3_commit(const M3Weights *w,const M3State *s,M3Memory *mem,M3State *post,const float *mx) {
    float a[48],u[256],v[256];
    mj_affine(a,w->action,mem->prev,50,48,0);
    mj_affine(u,w->write,a,48,256,0);
    mj_affine(v,w->focus,mem->slow,64,256,0);
    for(int j=0;j<256;j++) post->drive[j]=.22f*s->drive[j]+5*u[j]+.035f*v[j];
    m3_step(w,post,s->h,1.45f);
    for(int j=0;j<48;j++) post->h[j]=4*a[j]+.05f*post->h[j];
    post->h[48]=3*mx[9]+.05f*post->h[48];
    post->h[49]=3*mx[43]+.05f*post->h[49];
    m3_project(w,post);
    memcpy(mem->h,post->h,sizeof(mem->h));
}


/* Choose the order before touching point features. dt is positive game time. */
static inline int m3_begin(const M3Net *net,const M3Input *in,M3Memory *mem,
                           const uint8_t *bytes,size_t n,const float *goal,M3Result *r) {
    if(!net->base.loaded || !(in->dt>0) || !isfinite(in->dt) || (n && goal)) return 0;
    float x[208],mac[30],mic[16],delta[64];
    Coh2MacroState ma;
    Coh2MicroState mi;
    memset(&ma,0,sizeof(ma));memset(&mi,0,sizeof(mi));
    memcpy(ma.h,in->hm,64*4);memcpy(mi.h,in->hs,44*4);
    coh2_macro_step(&net->base,&ma,in->mx,in->dt,mac,NULL);
    coh2_micro_step(&net->base,&mi,in->sx,in->dt,mic,NULL);
    memcpy(r->hs,mi.h,sizeof(r->hs));
    memcpy(x,in->mx,52*4); memcpy(x+52,in->sx,48*4);
    memcpy(x+100,ma.h,64*4);memcpy(x+164,mi.h,44*4);
    const M3Weights *w=&net->w;
    for(int j=0;j<208;j++) x[j]=coh2_clampf((x[j]-w->center[j])*w->scale[j],-3,3);
    mj_affine(r->before.drive,w->field,x,208,256,1);
    m3_encode(w,&r->before,mem->h,coh2_clampf(in->dt,.25f,8));
    if(!m3_intent(w,&r->before,mem->slow,in->dt,bytes,n)) return 0;
    for(int j=0;j<64;j++) delta[j]=goal?goal[j]-r->before.z[j]:mem->slow[j];
    m3_act(w,r->before.z,delta,mem->prev,mac,mic,in,&r->p);
    r->macro=m3_best(r->p.mac,in->mmask,19);
    r->micro=m3_best(r->p.mic,in->smask,12);
    return 1;
}

static inline float m3_point(const M3Net *net,const M3Result *r,const float *pf,float bias) {
    float q=0;
    for(int j=0;j<16;j++) q+=coh2_clampf(pf[j],-3,3)*r->p.query[j];
    return q+r->p.point_keep*(bias+coh2_point_score_residual(&net->base,r->hs,pf));
}

/* Caller may populate a fresh candidate set after m3_begin. No stale-order fallback. */
static inline void m3_finish(const M3Net *net,const M3Input *in,M3Memory *mem,M3Result *r) {
    r->point=-1;
    memset(r->score,0,sizeof(r->score));
    if(r->micro>=0 && r->micro<=3 && in->point_order==(float)r->micro) {
        for(int j=0;j<20;j++) if(in->pmask[j]>0)
            r->score[j]=m3_point(net,r,in->pf[j],in->pbias[j]);
        r->point=m3_best(r->score,in->pmask,20);
    }
    memset(mem->prev,0,sizeof(mem->prev));
    if(r->macro>=0) mem->prev[r->macro]=1;
    if(r->micro>=0) mem->prev[19+r->micro]=1;
    if(r->point>=0) memcpy(mem->prev+31,in->pf[r->point],16*4);
    for(int j=0;j<3;j++) mem->prev[47+j]=(r->p.gate[j]>=0?1.f:-1.f)*in->gmask[j];
    m3_commit(&net->w,&r->before,mem,&r->after,in->mx);
}

/* Bounded UTF-8, no NUL terminator. Does not alter the action or advance game time. */
static inline size_t m3_say(const M3Weights *w,const M3State *post,uint8_t *out,size_t cap,
                             float *first_logits,float *margin) {
    float context[192],x[264]={0},a[224],b[160],y[16];
    const float freq[]={.31f,.71f,1.43f,2.39f};
    memcpy(context,post->h,128*4);
    memcpy(context+128,post->z,64*4);
    for(int j=50;j<192;j++) context[j]*=.12f;
    mj_affine(x,w->anchor,context,192,128,1);
    for(int j=0;j<128;j++) x[j]=tanhf(x[j]);
    float confidence=1e20f;
    if(margin) *margin=0;
    size_t i=0;
    for(;i<20 && 3*i+3<=cap;i++) {
        for(int j=0;j<4;j++) {
            float phase=(float)i*freq[j];
            x[256+j]=sinf(phase);x[260+j]=cosf(phase);
        }
        mj_affine(a,w->read1,x,264,224,1);mj_silu(a,224);
        mj_affine(b,w->read2,a,224,160,1);mj_silu(b,160);
        mj_affine(y,w->read3,b,160,16,1);
        if(!i && first_logits) memcpy(first_logits,y,sizeof(y));
        confidence=fminf(confidence,fabsf(y[15]));
        if(y[15]>=0) {
            if(margin && i) *margin=confidence;
            break;
        }
        if(margin) for(int j=0;j<15;j++) confidence=fminf(confidence,fabsf(y[j]));
        int code=0x3000;
        for(int j=0;j<15;j++) if(y[j]>=0) code+=1<<j;
        if(!(code>=0x4e00 && code<=0x9fff) && !(code>=0x3000 && code<=0x303f)) confidence=0;
        out[3*i]=(uint8_t)(224+(code>>12));
        out[3*i+1]=(uint8_t)(128+((code>>6)&63));
        out[3*i+2]=(uint8_t)(128+(code&63));
        memcpy(x+192,x+128,64*4);
        m3_signal(x+128,code);
    }
    return i*3;
}
#endif
