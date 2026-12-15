/* MJA4. One event-loop owner per stream, immutable weights, no heap on events. */
#ifndef COH2_MJA_DUPLEX_H
#define COH2_MJA_DUPLEX_H
#define MJA_PAIRWISE_SUM
#include "mj3.h"
#undef MJA_PAIRWISE_SUM

typedef enum { MJA_SILENT, MJA_SPEAK, MJA_CONTINUE, MJA_YIELD_BARGE_IN, MJA_PIVOT_ACK } MjaMode;
typedef struct { float gain[3*65], hidden[32*182], logits[5*33]; } MjaControl;
typedef struct { M3Net core; MjaControl ctrl; } MjaDuplexNet;
typedef struct { int macro, micro, point; } MjaAction;
typedef struct {
    MjaMode mode;
    unsigned epoch, yielded, cursor;
    int speaking, receiving, ready;
} MjaDuplexState;
typedef struct {
    const MjaDuplexNet *net;
    MjaDuplexState status;
    M3Input in;
    M3Result r;
    M3Memory mem;
    float previous[50], mac[30], mic[16];
    M3State preview;
    float last[64], sum[192], peak[192];
    uint8_t tail[2];
    unsigned remain, count;
    int queued;
    float turn[5], x[264], bits[16], margin;
} MjaDuplex;

static inline int m4_block(FILE *f, void *dst, size_t size, uint32_t *fnv) {
    if(fread(dst,1,size,f)!=size) return 0;
    *fnv=mj_checksum(*fnv,dst,size);
    for(size_t j=0;j<size;j+=4) {
        float v;
        memcpy(&v,(unsigned char *)dst+j,4);
        if(!isfinite(v)) return 0;
    }
    return 1;
}

/* Load into a fresh destination. Never reload a network under active readers. */
static inline int mja_duplex_load(const char *path,MjaDuplexNet *net) {
    if(!net || !path) return 0;
    memset(net,0,sizeof(*net));
    FILE *f=fopen(path,"rb");
    if(!f) return 0;
    uint32_t head[5], fnv;
    int ok=fread(head,sizeof(head),1,f)==1 && head[0]==0x34414a4du && head[1]==0 &&
        head[2]==COH2_LNN_MOE_PARAMS && 4u*(uint64_t)head[3]==sizeof(M3Weights)+sizeof(MjaControl);
    if(ok) {
        fnv=mj_checksum(2166136261u,head,16);
        ok=m4_block(f,net->core.base.w,sizeof(net->core.base.w),&fnv) &&
           m4_block(f,&net->core.w,sizeof(net->core.w),&fnv) &&
           m4_block(f,&net->ctrl,sizeof(net->ctrl),&fnv) &&
           fnv==head[4] && fgetc(f)==EOF && !ferror(f);
    }
    fclose(f);
    net->core.base.loaded=ok!=0;
    return ok;
}

static inline int mja_duplex_init(MjaDuplex *s,const MjaDuplexNet *net,const float *prev) {
    if(!s || !net || !net->core.base.loaded) return 0;
    memset(s,0,sizeof(*s));
    s->net=net;
    s->r.macro=s->r.micro=s->r.point=-1;
    if(prev) memcpy(s->mem.prev,prev,sizeof(s->mem.prev));
    return 1;
}
static inline MjaDuplexState mja_duplex_get_state(const MjaDuplex *s) {return s->status;}

/* Atomic at the event-loop boundary. Repeated reads never accrue extra dt or history. */
static inline MjaAction mja_duplex_step_action(const MjaDuplex *s) {
    MjaAction a={s->r.macro,s->r.micro,s->r.point};
    return a;
}

static inline void m4_decide(MjaDuplex *s) {
    const M3Weights *w=&s->net->core.w;
    const M3Input *in=&s->in;
    M3Result *r=&s->r;
    M3Memory *m=&s->mem;
    m3_act(w,r->before.z,m->slow,s->previous,s->mac,s->mic,in,&r->p);
    float k[3],power=mj_dot(m->slow,m->slow,64)/64.f,e=fminf(1.f,power);
    mj_affine(k,s->net->ctrl.gain,m->slow,64,3,1);
    float spatial=1-.97f*e/(1+expf(12.f-k[2]));
    for(int j=0;j<3;j++) k[j]=.25f*(1-e)+e*(.5f+.5f/(1+expf(-k[j])));
    k[1]=(k[1]+.75f*(1-e))*spatial;
    for(int j=0;j<19;j++) r->p.mac[j]=k[0]*r->p.mac[j]+(1-k[0])*(s->mac[j]+in->mbias[j]);
    for(int j=0;j<12;j++) r->p.mic[j]=k[1]*r->p.mic[j]+(1-k[1])*(s->mic[j]+in->sbias[j]);
    r->p.point_keep=(k[2]*r->p.point_keep+(1-k[2]))/(1+power);
    for(int j=0;j<16;j++) r->p.query[j]*=k[2]/(1+power);
    r->macro=m3_best(r->p.mac,in->mmask,19);
    r->micro=m3_best(r->p.mic,in->smask,12);
    r->point=-1;
    memset(r->score,0,sizeof(r->score));
    if(r->micro>=0 && r->micro<=3 && (float)r->micro==in->point_order) {
        for(int j=0;j<20;j++) if(in->pmask[j]>0)
            r->score[j]=m3_point(&s->net->core,r,in->pf[j],in->pbias[j]);
        r->point=m3_best(r->score,in->pmask,20);
    }
    memset(m->prev,0,sizeof(m->prev));
    if(r->macro>=0) m->prev[r->macro]=1;
    if(r->micro>=0) m->prev[19+r->micro]=1;
    if(r->point>=0) memcpy(m->prev+31,in->pf[r->point],16*4);
    for(int j=0;j<3;j++) m->prev[47+j]=(r->p.gate[j]>=0?1.f:-1.f)*in->gmask[j];

    float a[48],u[256],v[256];
    mj_affine(a,w->action,m->prev,50,48,0);
    mj_affine(u,w->write,a,48,256,0);
    mj_affine(v,w->focus,m->slow,64,256,0);
    for(int j=0;j<256;j++) r->after.drive[j]=.22f*r->before.drive[j]+5*u[j]+.035f*v[j];
    m3_step(w,&r->after,r->before.h,1.45f);
    float *h=r->after.h;
    for(int j=0;j<48;j++) h[j]=4*a[j]+.025f*h[j];
    h[48]=3*in->mx[9]+.025f*h[48];
    h[49]=3*in->mx[43]+.025f*h[49];
    h[50]=3*m->prev[31]+.025f*h[50];
    h[51]=3*m->prev[32]+.025f*h[51];
    h[52]=3*tanhf((m->prev[35]-.4f)*128)+.025f*h[52];
    m3_project(w,&r->after);
    memcpy(m->h,h,sizeof(m->h));
}

static inline void m4_route(MjaDuplex *s,int ready,int arrival,int final) {
    MjaDuplexState *st=&s->status;
    const M3Weights *w=&s->net->core.w;
    const MjaControl *c=&s->net->ctrl;
    const float *z=arrival||st->receiving ? s->preview.z:s->mem.slow;
    float x[181],a[32];
    for(int j=0;j<64;j++) {
        x[j]=.1f*tanhf(s->r.after.z[j]);
        x[64+j]=.1f*tanhf(z[j]);
    }
    mj_affine(x+128,w->action,s->mem.prev,50,48,0);
    x[176]=3.f*ready; x[177]=3.f*st->speaking; x[178]=3.f*arrival;
    x[179]=3.f*st->receiving; x[180]=3.f*final;
    mj_affine(a,c->hidden,x,181,32,1);
    mj_silu(a,32);
    mj_affine(s->turn,c->logits,a,32,5,1);
    int best=0;
    for(int j=1;j<5;j++) if(s->turn[j]>s->turn[best]) best=j;
    st->mode=(MjaMode)best;
    if(best==MJA_YIELD_BARGE_IN) {
        st->speaking=0; st->yielded++; st->cursor=0;
    } else if(best==MJA_SPEAK || best==MJA_PIVOT_ACK) {
        float ctx[192];
        memcpy(ctx,s->r.after.h,128*4);
        memcpy(ctx+128,s->r.after.z,64*4);
        for(int j=53;j<192;j++) ctx[j]*=.025f;
        memset(s->x,0,sizeof(s->x));
        mj_affine(s->x,w->anchor,ctx,192,128,1);
        for(int j=0;j<128;j++) s->x[j]=tanhf(s->x[j]);
        st->cursor=0; st->speaking=1; st->epoch++;
        s->margin=1.e20f;
    }
}

static inline void m4_hear(MjaDuplex *s,M3State *out,const float *old,float dt) {
    const M3Weights *w=&s->net->core.w;
    float v[192];
    for(int j=0;j<192;j++) v[j]=s->peak[j]+.35f*(s->sum[j]/(float)s->count);
    mj_affine(out->drive,w->hear,v,192,256,1);
    for(int j=0;j<256;j++) out->drive[j]+=.05f*s->r.before.drive[j];
    m3_encode(w,out,old,dt);
}

static inline void m4_finalize(MjaDuplex *s) {
    float h[128];
    M3State heard;
    for(int j=0;j<128;j++) h[j]=.1f*s->r.before.h[j];
    m4_hear(s,&heard,h,1.6f);
    for(int j=0;j<64;j++) s->mem.slow[j]=3.5f*tanhf(heard.z[j]);
}

static inline int mja_duplex_push_obs(MjaDuplex *s,const M3Input *in) {
    if(!s || !s->net || !in || !(in->dt>0)) return 0;
    for(size_t i=0;i<sizeof(*in);i+=sizeof(float)) {
        float v;
        memcpy(&v,(const unsigned char *)in+i,4);
        if(!isfinite(v)) return 0;
    }
    const M3Net *net=&s->net->core;
    float x[208];
    Coh2MacroState ma;
    Coh2MicroState mi;
    memset(&ma,0,sizeof(ma));memset(&mi,0,sizeof(mi));
    s->in=*in;
    memcpy(s->previous,s->mem.prev,sizeof(s->previous));
    memcpy(ma.h,in->hm,64*4);memcpy(mi.h,in->hs,44*4);
    coh2_macro_step(&net->base,&ma,in->mx,in->dt,s->mac,NULL);
    coh2_micro_step(&net->base,&mi,in->sx,in->dt,s->mic,NULL);
    memcpy(s->r.hs,mi.h,sizeof(s->r.hs));
    memcpy(x,in->mx,52*4);memcpy(x+52,in->sx,48*4);
    memcpy(x+100,ma.h,64*4);memcpy(x+164,mi.h,44*4);
    for(int j=0;j<208;j++) x[j]=coh2_clampf((x[j]-net->w.center[j])*net->w.scale[j],-3,3);
    mj_affine(s->r.before.drive,net->w.field,x,208,256,1);
    m3_encode(&net->w,&s->r.before,s->mem.h,in->dt);
    if(s->queued) m4_finalize(s);
    else {
        float keep=expf(-in->dt/24.f);
        for(int j=0;j<64;j++) s->mem.slow[j]*=keep;
    }
    s->status.ready=1;
    m4_decide(s);
    m4_route(s,1,s->queued,s->queued);
    s->queued=0;
    return 1;
}

static inline int m4_valid(unsigned u) {
    return (u>=0x4e00 && u<=0x9fff) || (u>=0x3000 && u<=0x303f);
}

/* Validate the entire new slice before changing state. A split scalar costs at most two bytes. */
static inline int mja_duplex_push_utf8_chunk(MjaDuplex *s,const uint8_t *p,size_t n,
                                              float dt,int final) {
    if(!s || !s->net || n>96 || (!n && !final) || (n && !p) ||
       (final!=0 && final!=1) || dt<0 || !isfinite(dt)) return 0;
    uint8_t buf[98];
    memcpy(buf,s->tail,s->remain);
    if(n) memcpy(buf+s->remain,p,n);
    n+=s->remain;
    unsigned total=(s->status.receiving?s->count:0)+(unsigned)(n/3);
    if(total>1024 || (final && (n%3 || total==0))) return 0;
    for(size_t i=0;i<n;i+=3) {
        if(buf[i]<227 || buf[i]>239) return 0;
        if(i+1<n && (buf[i+1]&192)!=128) return 0;
        if(i+2<n) {
            if((buf[i+2]&192)!=128) return 0;
            unsigned u=((buf[i]&15)<<12)|((buf[i+1]&63)<<6)|(buf[i+2]&63);
            if(!m4_valid(u) && !(u>=0xff01 && u<=0xff0f) && !(u>=0xff1a && u<=0xff20)) return 0;
        }
    }
    if(!s->status.receiving) {
        memset(s->last,0,sizeof(s->last));
        memset(s->sum,0,sizeof(s->sum));
        for(int j=0;j<192;j++) s->peak[j]=-1;
        s->preview=s->r.before;
        s->queued=0;
    }
    s->remain=(unsigned)(n%3);
    memcpy(s->tail,buf+n-s->remain,s->remain);
    s->count=total;
    for(size_t i=0;i+2<n;i+=3) {
        float x[128],y[192];
        m3_signal(x,((buf[i]&15)<<12)|((buf[i+1]&63)<<6)|(buf[i+2]&63));
        memcpy(x+64,s->last,sizeof(s->last));
        memcpy(s->last,x,sizeof(s->last));
        mj_affine(y,s->net->core.w.sensory,x,128,192,1);
        mj_silu(y,192);
        for(int j=0;j<192;j++) {
            s->sum[j]+=y[j];
            s->peak[j]=fmaxf(s->peak[j],y[j]);
        }
    }
    if(s->count) {
        float old[128];
        memcpy(old,s->preview.h,sizeof(old));
        m4_hear(s,&s->preview,old,dt);
    }
    s->status.receiving=!final;
    if(!s->status.ready) { s->queued=final; return 1; }
    if(!final || s->status.speaking) m4_route(s,0,1,final);
    if(final) {
        m4_finalize(s);
        m4_decide(s);
        m4_route(s,0,1,1);
    }
    return 1;
}

/* At most one autoregressive step, no whole-string precomputation or partial code points. */
static inline size_t mja_duplex_poll_text_chunk(MjaDuplex *s,uint8_t *out,size_t cap) {
    MjaDuplexState *st=&s->status;
    if(!out || cap<3 || !st->speaking) return 0;
    m4_route(s,0,0,0);
    if(st->mode!=MJA_CONTINUE) return 0;
    const M3Weights *w=&s->net->core.w;
    const float f[]={.31f,.71f,1.43f,2.39f};
    float a[224],b[160];
    for(int j=0;j<4;j++) {
        float t=st->cursor*f[j];
        s->x[256+j]=sinf(t); s->x[260+j]=cosf(t);
    }
    mj_affine(a,w->read1,s->x,264,224,1);mj_silu(a,224);
    mj_affine(b,w->read2,a,224,160,1);mj_silu(b,160);
    mj_affine(s->bits,w->read3,b,160,16,1);
    s->margin=fminf(s->margin,fabsf(s->bits[15]));
    if(s->bits[15]>=0) { st->speaking=0; st->mode=MJA_SILENT; return 0; }
    unsigned u=0x3000;
    for(int j=0;j<15;j++) {
        s->margin=fminf(s->margin,fabsf(s->bits[j]));
        if(s->bits[j]>=0) u+=1u<<j;
    }
    if(!m4_valid(u)) {
        st->speaking=0; st->mode=MJA_SILENT; s->margin=0; return 0;
    }
    out[0]=(uint8_t)(224+(u>>12));
    out[1]=(uint8_t)(128+((u>>6)&63));
    out[2]=(uint8_t)(128+(u&63));
    memcpy(s->x+192,s->x+128,64*4);
    m3_signal(s->x+128,(int)u);
    if(++st->cursor==20) { st->speaking=0; st->mode=MJA_SILENT; s->margin=0; }
    return 3;
}
#endif
