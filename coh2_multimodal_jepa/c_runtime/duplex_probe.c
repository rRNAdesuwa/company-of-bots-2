/* Test and shadow-replay binding. Each caller owns its own MjaDuplex. */
#include "mja_duplex.h"
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#ifdef __cplusplus
extern "C" {
#endif
static MjaDuplexNet model;
API int d_load(const char *path) {return mja_duplex_load(path,&model);}
API void d_sizes(int *p) {
    p[0]=sizeof(model); p[1]=sizeof(MjaDuplex); p[2]=sizeof(M3Input);
    p[3]=sizeof(MjaDuplexState); p[4]=sizeof(MjaAction);
}
API int d_init(MjaDuplex *s,const float *prev) {return mja_duplex_init(s,&model,prev);}
API int d_obs(MjaDuplex *s,const M3Input *in) {return mja_duplex_push_obs(s,in);}
API int d_push(MjaDuplex *s,const uint8_t *p,int n,float dt,int final) {
    return mja_duplex_push_utf8_chunk(s,p,(size_t)n,dt,final);
}
API void d_step(const MjaDuplex *s,MjaAction *out) {*out=mja_duplex_step_action(s);}
API int d_poll(MjaDuplex *s,uint8_t *p,int n) {
    if(n<0) return 0;
    return (int)mja_duplex_poll_text_chunk(s,p,(size_t)n);
}
API void d_status(const MjaDuplex *s,MjaDuplexState *st) {*st=mja_duplex_get_state(s);}
API void d_debug(const MjaDuplex *s,float *v) {
    const M3Result *r=&s->r;
    memcpy(v,r->before.h,128*4);
    memcpy(v+128,r->before.z,64*4);
    memcpy(v+192,r->p.mac,19*4);
    memcpy(v+211,r->p.mic,12*4);
    memcpy(v+223,r->p.gate,3*4);
    for(int j=0;j<20;j++) v[226+j]=m3_point(&model.core,r,s->in.pf[j],s->in.pbias[j]);
    v[246]=r->p.value;
    memcpy(v+247,r->after.h,128*4);
    memcpy(v+375,r->after.z,64*4);
    memcpy(v+439,s->mem.slow,64*4);
    memcpy(v+503,s->mem.prev,50*4);
    m3_predict(&model.core.w,r->before.z,s->mem.prev,v+553);
    memcpy(v+617,s->preview.h,128*4);
    memcpy(v+745,s->preview.z,64*4);
    memcpy(v+809,s->turn,5*4);
    memcpy(v+814,s->bits,16*4);
    v[830]=s->margin;
}
#ifdef __cplusplus
}
#endif
