/* C11. Only loaded by the opt-in Python worker. No game handles or command API. */
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "hook/unified_1v1_v2/native/gym_queue.h"
#include "../coh2_native_multimodal/c_runtime/mja_duplex.h"
#define API __declspec(dllexport)
static MjaDuplexNet net;
static GymQueue *queue;
static HANDLE mapping;

API int live_open(const char *file, const char *name) {
    if (queue || !mja_duplex_load(file,&net)) return 0;
    HANDLE h=CreateFileMappingA(INVALID_HANDLE_VALUE,NULL,PAGE_READWRITE,0,sizeof(GymQueue),name);
    if (!h) return 0;
    if (GetLastError()!=ERROR_ALREADY_EXISTS)
        queue=(GymQueue*)MapViewOfFile(h,FILE_MAP_WRITE,0,0,sizeof(GymQueue));
    /* Windows removes the name after the last handle closes, even with a live view. */
    if (queue) mapping=h; else CloseHandle(h);
    return queue!=NULL;
}
API void live_close(void) {
    if (queue) UnmapViewOfFile(queue);
    if (mapping) CloseHandle(mapping);
    mapping=NULL;
    queue=NULL;
}
API int live_size(void) {return (int)sizeof(MjaDuplex);}
API int live_init(MjaDuplex *s) {return mja_duplex_init(s,&net,NULL);}
API int live_push(MjaDuplex *s,const char *p,int n,float dt,int last) {
    return mja_duplex_push_utf8_chunk(s,(const uint8_t*)p,(size_t)n,dt,last);
}
API void live_state(const MjaDuplex *s,int *v) {
    MjaAction a=mja_duplex_step_action(s);
    MjaDuplexState st=mja_duplex_get_state(s);
    v[0]=a.macro; v[1]=a.micro; v[2]=a.point;
    v[3]=st.mode; v[4]=st.epoch; v[5]=st.yielded; v[6]=st.cursor;
    v[7]=st.speaking; v[8]=st.receiving;
}
API float live_margin(const MjaDuplex *s) {return s->margin;}
API int live_poll(MjaDuplex *s,uint8_t *out) {
    return (int)mja_duplex_poll_text_chunk(s,out,3);
}
API int live_next(int *identity, float *seconds) {
    if (queue->dropped) return -1;
    LONG r=queue->consumed;
    if (r==InterlockedCompareExchange(&queue->produced,0,0)) return 0;
    const GymEvent *e=&queue->ring[r%GYM_QUEUE_CAPACITY];
    identity[0]=e->episode; identity[1]=e->frame;
    identity[2]=e->has_micro ? e->micro.sq_id : -1;
    identity[3]=e->has_micro ? (int)e->micro.ord_mask : 0;
    *seconds=e->macro.t_sec;
    return 1;
}
static int pack(M3Input *x,const GymEvent *e) {
    const GymMacStep *m=&e->macro;
    if (m->n_cands<0 || m->n_cands>20) return 0;
    memset(x,0,sizeof(*x));
    memcpy(x->mx,m->x,sizeof(x->mx));
    memcpy(x->hm,m->h_in,sizeof(x->hm));
    x->dt=m->dt;
    for (int i=0;i<m->n_cands;i++) {
        int j=m->cand_idx[i];
        if (j<0 || j>=19) return 0;
        x->mmask[j]=1;
        x->mbias[j]=m->cand_bias[i];
    }
    for (int j=0;j<3;j++) x->gmask[j]=(m->gate_mask>>j)&1;
    x->point_order=-1;
    if (!e->has_micro) return !e->has_point;
    const GymMicStep *s=&e->micro;
    if (m->t_sec!=s->t_sec || s->dt!=m->dt) return 0;
    memcpy(x->sx,s->x,sizeof(x->sx));
    memcpy(x->hs,s->h_in,sizeof(x->hs));
    memcpy(x->sbias,s->ord_bias,sizeof(x->sbias));
    for (int j=0;j<12;j++) x->smask[j]=(s->ord_mask>>j)&1;
    if (e->has_point) {
        const GymPtStep *p=&e->point;
        if (p->t_sec!=m->t_sec || p->n_cands<1 || p->n_cands>20 ||
            s->chosen_ord<0 || s->chosen_ord>3) return 0;
        x->point_order=(float)s->chosen_ord;
        for (int j=0;j<p->n_cands;j++) {
            memcpy(x->pf[j],p->pf[j],sizeof(x->pf[j]));
            x->pmask[j]=1;
            x->pbias[j]=p->base_sc[j];
        }
    }
    return 1;
}
API int live_observe(MjaDuplex *s) {
    M3Input input;
    LONG r=queue->consumed;
    if (r==InterlockedCompareExchange(&queue->produced,0,0)) return 0;
    int ok=pack(&input,&queue->ring[r%GYM_QUEUE_CAPACITY]);
    InterlockedIncrement(&queue->consumed);
    return ok && mja_duplex_push_obs(s,&input);
}
API int live_count(int *counts) {
    counts[0]=queue->produced;
    counts[1]=queue->consumed;
    counts[2]=queue->dropped;
    return counts[0]>0 && counts[0]==counts[1] && !counts[2];
}
