/* ABI for offline ctypes parity/latency tests. One static net per loaded test library. */
#include "mj.h"
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static MjNet local;
API int probe_load(const char *path) { return mj_load(path,&local); }

/* Same native base calls, same flat input and ABI for incremental timing. */
API int probe_base(const float *x, int n, const uint8_t *str, int bytes, int use_goal,
                   float *out, int diagnostics, uint8_t *reply) {
    (void)str; (void)bytes; (void)use_goal; (void)diagnostics; (void)reply;
    if(n<0 || n>20) return -1;
    Coh2MacroState ma;
    Coh2MicroState mi;
    memset(&ma,0,sizeof(ma)); memset(&mi,0,sizeof(mi));
    memcpy(ma.h,x+100,64*4);
    memcpy(mi.h,x+164,44*4);
    coh2_macro_step(&local.base,&ma,x,x[208],out+128,NULL);
    coh2_micro_step(&local.base,&mi,x+52,x[208],out+158,NULL);
    for(int i=0;i<n;i++) out[174+i]=coh2_point_score_residual(&local.base,mi.h,x+355+16*i);
    return 0;
}

/* x = mx52, sx48, hmac64, hmic44, dt1, h64, previous50, goal32, points Nx16.
   out = h64, z32, endpoint32, macro30, micro16, pointN, value1. */
API int probe_control(const float *x, int n, const uint8_t *str, int bytes, int use_goal,
                      float *out, int diagnostics, uint8_t *reply) {
    if(n<0 || n>20 || bytes<0) return -1;
    Coh2MacroState ma;
    Coh2MicroState mi;
    MjState s, end;
    MjPolicy p;
    float mac[30], mic[16];
    memset(&ma,0,sizeof(ma)); memset(&mi,0,sizeof(mi));
    memcpy(ma.h,x+100,64*4);
    memcpy(mi.h,x+164,44*4);
    float dt=x[208];
    memcpy(s.h,x+209,64*4);
    const float *prev=x+273, *goal=x+323, *pf=x+355;
    coh2_macro_step(&local.base,&ma,x,dt,mac,NULL);
    coh2_micro_step(&local.base,&mi,x+52,dt,mic,NULL);
    mj_observe(&local,&s,x,x+52,ma.h,mi.h,dt);
    end=s;
    if(bytes>0) mj_listen(&local,&end,str,(size_t)bytes);
    mj_act(&local,s.z,use_goal?goal:end.z,prev,mac,mic,&p);
    memcpy(out,s.h,64*4);
    memcpy(out+64,s.z,32*4);
    memcpy(out+96,end.z,32*4);
    memcpy(out+128,p.mac,30*4);
    memcpy(out+158,p.mic,16*4);
    for(int i=0;i<n;i++) out[174+i]=mj_point(&local,&p,mi.h,pf+16*i);
    out[174+n]=p.value;
    if(diagnostics) {
        mj_logits(&local,&end,out+175+n);
        mj_predict(&local,s.z,prev,out+184+n);
        return (int)mj_reply(&local,&end,reply,32);
    }
    return 0;
}
