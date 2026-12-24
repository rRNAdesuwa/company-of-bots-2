/* Offline deployment ABI. Include after coh2_lnn_moe.h, no Python or heap on a tick.
   All arrays are row-major float32. Use a fresh MjNet for each successful reload. */
#ifndef COH2_MJ_H
#define COH2_MJ_H
#include "../../coh2_sim_lab/coh2_lnn_moe.h"

typedef struct {
    float field[128*209], sensory[128*49], loop[128*64];
    float router[4*65], experts[128*65], project[32*65];
    float action[24*50], trunk1[96*121], trunk2[64*97], motor[62*65];
    float value1[32*33], value2[33], read1[128*97], read2[9*129];
    float pred1[96*57], pred2[32*97];
} MjExtra;
typedef struct { Coh2LnnMoeModel base; MjExtra w; int anchored; } MjNet;
typedef struct { float h[64], z[32], drive[128]; } MjState;
typedef struct { float mac[30], mic[16], query[16], value; } MjPolicy;
typedef struct { float taps[32], sums[8]; uint32_t n; } MjStream;

static inline uint32_t mj_checksum(uint32_t h, const void *data, size_t n) {
    const unsigned char *p = (const unsigned char*)data;
    for(size_t i=0;i<n;i++) h=(h^p[i])*16777619u;
    return h;
}
static inline int mj_load(const char *path, MjNet *m) {
    /* Never overwrite active weights during a reload. Discard m on failure. */
    FILE *f=fopen(path,"rb");
    if(!f) return 0;
    uint32_t head[5];
    memset(m,0,sizeof(*m));
    int ok=fread(head,sizeof(head),1,f)==1 &&
        (head[0]==0x31414a4du || head[0]==0x32414a4du) &&
        head[1]<=1 && head[2]==COH2_LNN_MOE_PARAMS && head[3]==sizeof(m->w)/4 &&
        fread(m->base.w,sizeof(m->base.w),1,f)==1 &&
        fread(&m->w,sizeof(m->w),1,f)==1 && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if(!ok) return 0;
    uint32_t hash=mj_checksum(2166136261u,head,16);
    hash=mj_checksum(hash,m->base.w,sizeof(m->base.w));
    hash=mj_checksum(hash,&m->w,sizeof(m->w));
    if(hash!=head[4]) return 0;
    m->base.faction=(int)head[1];
    m->anchored=(head[0]==0x32414a4du);
    m->base.loaded=true;
    return 1;
}

static inline float mj_dot(const float *w, const float *x, int n) {
#ifdef MJA_PAIRWISE_SUM
    float lane[8]={0};
    int i=0;
    for(;i+8<=n;i+=8) for(int j=0;j<8;j++) lane[j]+=w[i+j]*x[i+j];
    for(;i<n;i++) lane[0]+=w[i]*x[i];
    for(int width=4;width>0;width/=2)
        for(int j=0;j<width;j++) lane[j]+=lane[j+width];
    return lane[0];
#else
    float v=0;
    for(int i=0;i<n;i++) v+=x[i]*w[i];
    return v;
#endif
}
static inline void mj_affine(float *y, const float *w, const float *x, int in, int out, int bias) {
    for(int j=0;j<out;j++) y[j]=mj_dot(w+j*in,x,in)+(bias?w[out*in+j]:0);
}
static inline void mj_silu(float *x,int n) {
    for(int i=0;i<n;i++) x[i]/=(1.0f+expf(-x[i]));
}
static inline void mj_latent(const MjExtra *w, MjState *s) {
    float r[4];
    mj_affine(r,w->router,s->h,64,4,1);
    int a=0,b=1;
    if(r[b]>r[a]) { a=1; b=0; }
    for(int i=2;i<4;i++) {
        if(r[i]>r[a]) { b=a; a=i; }
        else if(r[i]>r[b]) b=i;
    }
    float p=expf(fmaxf(-16.f,r[b]-r[a])), den=1.f+p+1e-6f;
    mj_affine(s->z,w->project,s->h,64,32,1);
    for(int i=0;i<32;i++) {
        int ia=a*32+i, ib=b*32+i;
        float va=tanhf(mj_dot(w->experts+ia*64,s->h,64)+w->experts[128*64+ia]);
        float vb=tanhf(mj_dot(w->experts+ib*64,s->h,64)+w->experts[128*64+ib]);
        s->z[i]+=(va+p*vb)/den;
    }
}
static inline void mj_tick(const MjExtra *w, MjState *s, const float *additional, float dt) {
    float u[128];
    mj_affine(u,w->loop,s->h,64,128,0);
    for(int i=0;i<128;i++) u[i]+=s->drive[i]+(additional?additional[i]:0);
    for(int i=0;i<64;i++) {
        float a=expf(-dt*(.08f+1.92f/(1.f+expf(-u[i]))));
        s->h[i]=a*s->h[i]+(1.f-a)*tanhf(u[i+64]);
    }
    mj_latent(w,s);
}
/* hm and hs are POST-native CfC states. Reset s to zero at episode boundaries. */
static inline void mj_observe(const MjNet *m, MjState *s, const float *mx, const float *sx,
                              const float *hm, const float *hs, float dt) {
    float f[208];
    memcpy(f,mx,52*4);
    memcpy(f+52,sx,48*4);
    memcpy(f+100,hm,64*4);
    memcpy(f+164,hs,44*4);
    for(int i=100;i<208;i++) f[i]*=.15f;
    for(int i=0;i<208;i++) f[i]=coh2_clampf(f[i],-3,3);
    mj_affine(s->drive,m->w.field,f,208,128,1);
    mj_tick(&m->w,s,NULL,coh2_clampf(dt,.25f,8));
}
static inline void mj_byte(const MjNet *m, MjState *s, MjStream *stream, uint8_t byte) {
    float x[49], u[128];
    const float freq[]={.13f,.37f,.81f,1.77f};
    float t=(float)++stream->n;
    memmove(stream->taps,stream->taps+8,24*4);
    for(int i=0;i<8;i++) {
        float bit=(byte>>i)&1 ? 1.f : -1.f;
        stream->taps[24+i]=bit;
        stream->sums[i]+=bit;
        x[41+i]=stream->sums[i]/sqrtf(t);
    }
    memcpy(x,stream->taps,32*4);
    for(int i=0;i<4;i++) { x[32+i]=sinf(t*freq[i]); x[36+i]=cosf(t*freq[i]); }
    x[40]=1;
    mj_affine(u,m->w.sensory,x,49,128,0);
    mj_tick(&m->w,s,u,.65f);
}
static inline void mj_listen(const MjNet *m, MjState *s, const uint8_t *bytes, size_t n) {
    MjStream stream;
    memset(&stream,0,sizeof(stream));
    for(size_t i=0;i<n;i++) mj_byte(m,s,&stream,bytes[i]);
}
static inline void mj_logits(const MjNet *m, const MjState *s, float out[9]) {
    float x[96], a[128];
    memcpy(x,s->h,64*4);
    memcpy(x+64,s->z,32*4);
    mj_affine(a,m->w.read1,x,96,128,1);
    mj_silu(a,128);
    mj_affine(out,m->w.read2,a,128,9,1);
}
static inline size_t mj_reply(const MjNet *m, MjState *s, uint8_t *out, size_t cap) {
    MjStream stream;
    MjState readout=*s;
    memset(&stream,0,sizeof(stream));
    for(size_t j=0;j<cap;j++) {
        float v[9];
        if(m->anchored) {
            memcpy(readout.h,s->h,sizeof(s->h));
            mj_logits(m,&readout,v);
        } else mj_logits(m,s,v);
        if(v[8]>=0) return j;
        uint8_t b=0;
        for(int i=0;i<8;i++) if(v[i]>=0) b|=(uint8_t)(1u<<i);
        out[j]=b;
        mj_byte(m,s,&stream,b);
    }
    return cap;
}
static inline void mj_predict(const MjNet *m, const float *z, const float *action, float *out) {
    float x[56], a[96];
    memcpy(x,z,32*4);
    mj_affine(x+32,m->w.action,action,50,24,0);
    mj_affine(a,m->w.pred1,x,56,96,1);
    mj_silu(a,96);
    mj_affine(out,m->w.pred2,a,96,32,1);
    for(int i=0;i<32;i++) out[i]+=x[i];
}
/* For a text goal, copy current, call mj_listen on the copy, pass copy.z here. */
static inline void mj_act(const MjNet *m, const float *z, const float *goal, const float *prev,
                          const float *mac, const float *mic, MjPolicy *p) {
    float x[120], a[96], b[64], motor[62], v[32];
    for(int i=0;i<32;i++) {
        x[i]=z[i];
        x[32+i]=goal?goal[i]-z[i]:0;
        x[64+i]=z[i]*x[32+i];
    }
    mj_affine(x+96,m->w.action,prev,50,24,0);
    mj_affine(a,m->w.trunk1,x,120,96,1);
    mj_silu(a,96);
    mj_affine(b,m->w.trunk2,a,96,64,1);
    mj_silu(b,64);
    mj_affine(motor,m->w.motor,b,64,62,1);
    for(int i=0;i<30;i++) p->mac[i]=mac[i]+motor[i];
    for(int i=0;i<16;i++) p->mic[i]=mic[i]+motor[30+i];
    memcpy(p->query,motor+46,16*4);
    mj_affine(v,m->w.value1,z,32,32,1);
    for(int i=0;i<32;i++) v[i]=tanhf(v[i]);
    mj_affine(&p->value,m->w.value2,v,32,1,1);
}
static inline float mj_point(const MjNet *m, const MjPolicy *p, const float *hs, const float *pf) {
    float score=coh2_point_score_residual(&m->base,hs,pf);
    for(int i=0;i<16;i++) score+=p->query[i]*coh2_clampf(pf[i],-3,3);
    return score;
}
#endif
