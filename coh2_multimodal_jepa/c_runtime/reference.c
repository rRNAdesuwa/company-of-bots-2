/* Independent ABI and numerical oracle. Never links the gym bridge. */
#include "../../coh2_sim_lab/coh2_lnn_moe.h"
#include "gym2_archive.h"
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

_Static_assert(sizeof(GymTrajHeader)==128 && sizeof(GymMacStep)==660 &&
               sizeof(GymMicStep)==444 && sizeof(GymPtStep)==1556, "GYM2 ABI changed");
_Static_assert(sizeof(Coh2ModelHeader)==48 && COH2_LNN_MOE_PARAMS==97961, "V1 ABI changed");

static Coh2LnnMoeModel ref;

API int oracle_load(const char *path, float *flat) {
    if (!coh2_model_load(path, &ref)) return 0;
    memcpy(flat, ref.w, sizeof(ref.w));
    return 1;
}
API void oracle_eval(const float *mx, const float *sx, const float *hm, const float *hs,
                     float dt, const float *pf, int n, float *out) {
    Coh2MacroState ma = {0};
    Coh2MicroState mi = {0};
    memcpy(ma.h, hm, sizeof(ma.h));
    memcpy(mi.h, hs, sizeof(mi.h));
    coh2_macro_step(&ref, &ma, mx, dt, out+108, NULL);
    coh2_micro_step(&ref, &mi, sx, dt, out+138, NULL);
    memcpy(out, ma.h, sizeof(ma.h));
    memcpy(out+64, mi.h, sizeof(mi.h));
    for(int i=0;i<n;i++)
        out[154+i] = coh2_point_score_residual(&ref, mi.h, pf+16*i);
}
