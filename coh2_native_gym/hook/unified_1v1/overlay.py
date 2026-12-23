"""Compose pinned RosterV1, 5B kernels and feedback only in a private build."""
from pathlib import Path
import hashlib
import sys

HERE = Path(__file__).resolve().parent
HOOK = HERE.parent
ROOT = HOOK.parent
TREE = Path.cwd()
SRC = TREE/'private/src'
if TREE not in [HOOK/'build'/v for v in ('unified_1v1', 'realtime_unified_1v1')] or SRC.resolve()!=SRC:
    raise RuntimeError('unsafe private tree')


def pin(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise RuntimeError(f'review changed input {path}')
    return path.read_text('utf8')


def one(t,a,b):
    if t.count(a)!=1:
        raise ValueError(a)
    return t.replace(a,b)


def span(t,a,b,value=''):
    i=t.index(a)
    return t[:i]+value+t[t.index(b,i+len(a)):]


# Reuse P5's source transformations without invoking the P5 build or writing there.
p5=HOOK/'p5/overlay.py'
src=pin(p5,'df6842ddaee6b99617633f9d2b1cdf2b7022996d4199669e02583c3c079930e0')
src=one(src,"HOOK / 'build/p5'",'Path.cwd()')
exec(compile(src,str(p5),'exec'),{'__file__':str(p5)})
roster=pin(HOOK/'p5/roster.inc','fca37a97b579f4f578ce66880cd39948227e65df3ef45c1846d1d5ada4fb13dc')
roster=one(roster,'count<2||count>8','count!=2')
roster=one(roster,'.gym_pool_p5_', '.gym_pool_p5_u1_')
roster=one(roster,'!PrivateBootstrapDesktop()','!(PrivateBootstrapDesktop() || VisibleDuelStage())')
(SRC/'roster.inc').write_text(roster,'utf8')
bootstrap=SRC/'session_bootstrap.cpp'
t=one(bootstrap.read_text('utf8'),'if (!GermanDuelRequested() || !flag("COH2_FASTSIM_BURST"',
      'if (GermanDuelRequested() || !flag("COH2_FASTSIM_BURST"')
bootstrap.write_text(t,'utf8')
(SRC/'protocol.h').write_text(pin(HOOK/'p5/protocol.h',
    '787dfa7fd5da284cc697cab5d87cae3eeacd07769dfda2b89014de07b890c145'),'utf8')
# Only parser, reconciliation and status transitions. No TTC2 policy/load/commit.
feedback=pin(HOOK/'tactical_v2/ttc2.h','6237dc781e97bf9ebcf2260907a49e09795f79ca0dcb60064e379784ffdc6519')
feedback=feedback[feedback.index('    bool reconcile'):feedback.index('    bool commit')]
feedback=one(feedback,'head.hold','0')
feedback=one(feedback,'i<Dim-1','i<156')
feedback=one(feedback,'i==Dim-2','i==155')
(SRC/'feedback.inc').write_text(feedback,'utf8')
for name in ('gym_engine.h','gym_seat.h','gym_selfplay.h'):
    path=SRC/name
    t=path.read_text('utf8').replace('COH2_GYM_TACTICAL','COH2_GYM_UNIFIED')
    path.write_text(t,'utf8')
path=SRC/'gym_engine.h'
t=path.read_text('utf8')
t=one(t,'#include "gym_traj.h"', '#include "joint.h"')
t=one(t,'#include "gym_tactical.h"','#include "decision.inc"')
t=span(t,'    if (pair) {\n        if (kSeat','    // Tied to the actual','''    if (pair || !g_trajDir[0] || !j_load(g_modelPath,&g_model,&g_actions) ||
        g_model.faction!=g_faction || g_diff!=3) return false;
    g_modelLoaded=true;
    if(g_log) g_log("gym_engine: hot-loaded model=%s fac=%d gen=%d",g_modelPath,g_faction,g_model.generation);
''')
t=one(t,'slots>=2 && slots<=8 && !(slots%2)','slots==2')
t=one(t,'tactical.frame(o.own_vp-o.opp_vp, vpOwn-vpEn, dt);','tactical.observe(o);')
# g_paidRoles also affects the old production policy. Preserve this state
# transition while removing every intermediate reward assignment.
t=span(t,'    // Credit confirmed outcomes','    for (const auto& s : o.own)')
t=span(t,'            if (role == ROLE_MED_TANK || role == ROLE_HEAVY_TANK || role == ROLE_TD)\n                credit(',
       '            g_paidRoles |=')
t=span(t,'    // A short, local bonus','    for (const auto& s : o.own)')
t=span(t,'        if (personalConversion(pt,s.sq_id)', '        g_captureOrders.erase(it);')
t=span(t,'    float dVp =','    g_prevOwnVp = o.own_vp;', '    tactical.observe(o);\n')
t=span(t,'    macRec.reward = g_macSteps.empty()', '    float mout[MAC_OUT]', '    macRec.reward=0;\n')
t=one(t,'g_ptSteps.push_back(ptRec);','g_ptSteps.push_back(ptRec); tactical.pointOwner.push_back(microIndex);')
t=span(t,'    // At 500 tickets','    if (g_log) {\n        if (g_faction==COH2_FAC_GERMAN','''    if(!winSign || g_macSteps.empty()) return false;
    // Never serialize any of the historical shaping or per-command bonuses.
    for(auto& r:g_macSteps) r.reward=0;
    for(auto& r:g_micSteps) r.reward=0;
    for(auto& r:g_ptSteps) r.reward=0;
    g_macSteps.back().reward=g_epRewardSum=j_reward(winSign,ownVp,oppVp);
    if(g_log) g_log("U1_RETURN sign=%d dvp=%.1f total=%.6f",winSign,ownVp-oppVp,g_epRewardSum);
''')
t=span(t,'    if (!tactical.commit(', '#endif')
# Keep precision at extreme gate probabilities. Use the same lower logit
# cutoff and probability definition as in the native trajectory replay.
t=one(t,'float probs[32];\n    float sum = 0.0f;', 'double probs[32];\n    double sum = 0;')
t=one(t,'float e = std::exp(std::max(-40.0f, (logits[i] - mx) * invT));',
      'double e=std::exp(std::max(-40.,double(logits[i]-mx)/std::max(.05f,temp)));')
t=one(t,'float u = Rng01() * sum;\n        float acc = 0.0f;', 'double u=Rng01()*sum, acc=0;')
t=span(t,'        float p = (sum > 0.0f)', '    }\n    return chosen;', 
       '        *outLogp=float(std::log(probs[chosen]/sum));\n')
t=one(t,'float p = 1.0f / (1.0f + std::exp(-std::clamp(z, -20.0f, 20.0f)));',
      'double p=1./(1.+std::exp(-std::clamp(double(z),-20.,20.)));')
t=one(t,'std::log(std::max(1e-7f, take ? p : (1.0f - p)))','float(std::log(take?p:1.-p))')
t=one(t,'= GYM_TRAJ_MAGIC;', '= J_TRAJ;')
t=one(t,'        if (std::fclose(f) != 0) ok = false;',
      '        ok=ok && tactical.append(f);\n        if (std::fclose(f) != 0) ok = false;')
path.write_text(t,'utf8')
# Compile just the original C11 analytical forward/backward primitives.
sim=ROOT.parent/'coh2_sim_lab'
pin(sim/'coh2_lnn_moe.h','7266a56b9d655d8835e55037e2a082e1e97abfbe76d7b01523298f8161e87165')
p=pin(sim/'coh2_ppo.h','fdf2c34131257338d4bb0124192fa8385e0e6fcadaa713ccd20656e4e70e2112')
p=(p[p.index('#define PPO_CRITIC_MAC_IN'):p.index('static inline float ppo_rand_gauss')]+
   p[p.index('typedef struct {'):p.index('static void ppo_critic_init')])
(SRC/'kernels.h').write_text(p,'utf8')
sys.path.insert(0,str(HERE))
from runtime_overlay import generate
generate(ROOT,TREE,pin,one,span)
from policy import HOSTS, warm
for side in HOSTS:
    tmp=TREE/(side+'.next')
    if tmp.exists():
        tmp.unlink()
    warm(side,tmp).replace(TREE/(side+'.bin'))
