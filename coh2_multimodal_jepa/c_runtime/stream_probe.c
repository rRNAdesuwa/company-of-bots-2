/* ABI only for single-threaded local tests. Compile as C11 or C++17. */
#include "mj3.h"
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#ifdef __cplusplus
extern "C" {
#endif
static M3Net model;
API int stream_load(const char *path) { return m3_load(path,&model); }
API void stream_sizes(int *y) {
    y[0]=sizeof(M3Net); y[1]=sizeof(M3Memory);y[2]=sizeof(M3Input);
    y[3]=sizeof(M3Result);y[4]=sizeof(M3Weights);
}
API int stream_probe(const M3Input *in,M3Memory *mem,const uint8_t *bytes,int n,
                     const float *goal,float *out,uint8_t *reply,int cap) {
    M3Result r;
    if(n<0 || cap<0 || !m3_begin(&model,in,mem,bytes,(size_t)n,goal,&r)) return -1;
    m3_finish(&model,in,mem,&r);
    if(out) {
        memcpy(out,r.before.h,128*4);memcpy(out+128,r.before.z,64*4);
        memcpy(out+192,r.p.mac,19*4);memcpy(out+211,r.p.mic,12*4);
        memcpy(out+223,r.p.gate,3*4);
        for(int j=0;j<20;j++) out[226+j]=m3_point(&model,&r,in->pf[j],in->pbias[j]);
        out[246]=r.p.value;
        out[247]=(float)r.macro;out[248]=(float)r.micro;out[249]=(float)r.point;
        memcpy(out+250,r.after.h,128*4);memcpy(out+378,r.after.z,64*4);
        m3_predict(&model.w,r.before.z,mem->prev,out+442);
    }
    float margin;
    return reply?(int)m3_say(&model.w,&r.after,reply,(size_t)cap,out?out+506:NULL,
                             out?out+522:&margin):0;
}
#ifdef __cplusplus
}
#endif
