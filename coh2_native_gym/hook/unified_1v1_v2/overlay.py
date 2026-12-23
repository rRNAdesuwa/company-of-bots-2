"""Compose pinned RosterV1, 5B kernels and feedback only in a private build."""
from pathlib import Path
import hashlib
import sys

HERE = Path(__file__).resolve().parent
HOOK = HERE.parent
ROOT = HOOK.parent
TREE = Path.cwd()
SRC = TREE/'private/src'
if TREE not in [HOOK/'build'/v for v in ('unified_1v1_v2', 'realtime_unified_1v1_v2')] or SRC.resolve()!=SRC:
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
proto=pin(HOOK/'p5/protocol.h',
    '787dfa7fd5da284cc697cab5d87cae3eeacd07769dfda2b89014de07b890c145')
proto=one(proto,'v.in_supply,v.contributor) ||','v.in_supply,v.contributor,v.danger) || v.danger<0 || v.danger>3 ||')
(SRC/'protocol.h').write_text(proto,'utf8')
# Only parser, reconciliation and status transitions. No TTC2 policy/load/commit.
feedback=pin(HOOK/'tactical_v2/ttc2.h','6237dc781e97bf9ebcf2260907a49e09795f79ca0dcb60064e379784ffdc6519')
feedback=feedback[feedback.index('    bool reconcile'):feedback.index('    bool commit')]
feedback=one(feedback,'        if (!actors.count(sid) || op<0 || op>9) return false;',
    """        if (op==11) return unsentFaust(sid,target);
        if (op==10) return rejectRoute(sid,target);
        if (!actors.count(sid) || op<0 || op>9) return false;""")
feedback=one(feedback,'head.hold','0')
feedback=one(feedback,"        if (*s=='A') {",
             """        if (s[0]=='F' && !s[1]) return protectFaust ? "1" : "0";
        if (*s=='A') {""")
feedback=one(feedback,'i<Dim-1','i<Dim')
feedback=one(feedback,'i==Dim-2','i==Dim-1')
feedback=one(feedback,'r.x[Dim-1]=1;', 'r.x[159]=1;')
feedback=one(feedback,'char* end=nullptr;', 'if(i>=156 && i<160) continue; char* end=nullptr;')
# B checks a savings window without sampling or authorizing a purchase.
feedback=one(feedback,'if (std::sscanf(s,"D|','const bool preview=*s==\'B\';\n        if (std::sscanf(s,preview?"B|%d|%d|%d|%f|%n":"D|')
feedback=one(feedback,'if (!choose(r)) return {};','if (preview) return budget(r);\n        if (!choose(r)) return {};')
(SRC/'feedback.inc').write_text(feedback,'utf8')
for name in ('gym_engine.h','gym_seat.h','gym_selfplay.h'):
    path=SRC/name
    t=path.read_text('utf8').replace('COH2_GYM_TACTICAL','COH2_GYM_UNIFIED')
    path.write_text(t,'utf8')
path=SRC/'gym_engine.h'
t=path.read_text('utf8')
t=one(t,'#include "gym_traj.h"', '#include "joint.h"')
# GYM_STEP's vp is a sector count, not the remaining tickets. Keep the
# original record intact and log the same observation used by the policy.
t=one(t,'            g_log("GYM_STEP #', '''            g_log("GYM_SCORE #%zu vp=%.0f/%.0f",g_macSteps.size(),o.own_vp,o.opp_vp);
            g_log("GYM_STEP #''')
t=one(t,'#include "gym_tactical.h"','#include "decision.inc"')
# Do this before Equipment subtracts the prospective cost from local ammo.
# Preserve the Panzergrenadier anti-tank package (unit 5) and HQ medic.
expert=SRC/'gym_expert.h'
equipment=one(expert.read_text('utf8'),'int busy, int& ammo) {','int busy, int& ammo, bool protectFaust) {')
equipment=one(equipment,'    if (!best) return;\n    char msg[80];','''    if (!best) return;
    if (protectFaust && best->uidx!=5) {
        if(g_log) g_log("GYM_FAUST_HOLD t=%.1f op=SQUPG sid=%d",o.t_sec,best->sq_id);
        return;
    }
    char msg[80];''')
expert.write_text(equipment,'utf8')
t=one(t,'Equipment(o,sov,busyBuilderId,ammo);','Equipment(o,sov,busyBuilderId,ammo,tactical.protectFaust);')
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
# V1 nominations. Expand repair offers separately from active commitments.
t=span(t,'            // Once retreat was chosen','            if (!repair && !home.alert && !atRisk')
t=one(t,'if (tank) g_recover[s.sq_id] = {o.t_sec,s.hp_frac,o.t_sec};','// HQ requests are capacity checked by the joint arbiter.')
t=one(t,'int in_supply; int contributor{};', 'int in_supply; int contributor{}; int danger{};')
t=one(t,'            auto rank=[&](int i){',"""            // Filter before sampling and serializing the on-policy point set.
            legal.erase(std::remove_if(legal.begin(),legal.end(),[&](int i) {
                return i>=0 && tactical.blocked(s.sq_id,o.pts[i].eid,o.t_sec);
            }),legal.end());
            // Support units keep their original targets.
            auto exposedPoint=[&](int i) {
                if(i<0 || !capper || o.pts[i].danger<2) return false;
                const auto& p=o.pts[i];
                if(Dist2D(s.x,s.z,p.x,p.z)<=9.f) return false;
                if(p.danger==2 && s.models>=4 && s.hp_frac>=.65f && !s.in_combat) return false;
                for(const auto& a:o.own) if(a.sq_id!=s.sq_id && !a.retreating &&
                    !a.busy_build && a.hp_frac>.55f && Dist2D(a.x,a.z,p.x,p.z)<30.f) return false;
                return true;
            };
            if(std::any_of(legal.begin(),legal.end(),[&](int i){return !exposedPoint(i);}))
                legal.erase(std::remove_if(legal.begin(),legal.end(),exposedPoint),legal.end());
            auto rank=[&](int i){""")
t=one(t,'                float res = coh2_point_score_residual',"""                if (!base && capper && pt.danger>=2 && d>9.f) {
                    // Preserve the trained ownership input, including for support.
                    sc-=exposedPoint(pi)?3.f:.45f;
                }
                float res = coh2_point_score_residual""")
t=one(t,'bool doCap = capper && pt.eid','bool doCap = capper && !exposedPoint(pi) && pt.eid')
t=one(t,'const bool withdrawSmall = ost && capper',"""const bool caught = capper && dHq>35.f && s.in_combat &&
            (!ost || s.models<=3 || s.hp_frac<.60f) &&
            (s.supp>=.55f || (s.hp_frac<.55f && !screened && closest<19.f));
        const bool withdrawSmall = caught || ost && capper""")
# Leave a second reconnection choice open during an actual fuel cutoff.
# Earlier VP deficits cleared this nomination even when no tank could be built.
t=one(t,'        spareId=0;\n    }\n    int raidId=0;',
      '        if (g_mtDone || o.fuel_rate>=13.f || o.own_vp<95.f) spareId=0;\n    }\n    int raidId=0;')
t=one(t,'o.t_sec>85.f && nonVpUnowned && o.fuel_rate>=13.f',
      'o.t_sec>85.f && nonVpUnowned && o.fuel_rate>=20.f')
# T4 used to require a surviving *ordinary* P4 and (often) 155 fuel,
# while another P4 could consume 120 first. Count either medium and let
# the existing macro choose the 35-fuel phase after the first tank.
header=SRC/'gym_ostheer.h'
h=one(header.read_text('utf8'),
      'if (emergency || !n[9] || (n[9]+n[8]<2 && (o.fuel<155.f || o.fuel_rate<20.f))) return false;',
      'if (emergency || !(n[9]+n[13]) || (n[9]+n[13]+n[8]<2 && o.fuel<65.f)) return false;')
# Prioritise a third rifle squad when the supply line is intact. Otherwise
# preserve the original inexpensive engineer option for reconnection.
h=one(h,'n[1]<3 ? 6.f : 0.f;',
       'n[1]<3 && o.fuel_rate>=20.f && o.t_sec>=300.f ? 12.f : n[1]<3 ? 6.f : 0.f;')
h=one(h,'return n[1]>=2 && !n[2] && !g_ost.produced[2];',
       '''return n[1]>=2 && !n[2] && (!g_ost.produced[2] ||
            (g_ost.produced[2]<2 && n[1]>=3 && !emergency && !fundThird &&
             o.t_sec-g_ost.last[2]>180.f && (n[6] || n[9] || n[13])));''')
# A lone vehicle already inside the base should count for replacing a lost
# gun. Allow time for recrewing before authorising another 320 MP.
h=one(h,'const bool breach = h.armor && emergency && o.t_sec-g_ost.lastGunOut>15.f;',
      '''const bool breach = h.armor && o.t_sec-g_ost.lastGunOut>(emergency ? 15.f : 35.f) &&
            (emergency || (!n[9] && !n[13] && !n[8] && !n[11]));''')
# A fielded P4 opens the phase window. Do not let another engineer or an
# elective StuG consume the budget first, unless home defense is urgent.
t=one(t,'if (ost && t==4) bias+=6.f;',
       'if (ost && t==4) bias+=(roleCnt[ROLE_INF]>=3 && !home.alert ? 12.f : 6.f);')
h=one(h,'case 8: return !n[8] && (!saveMedium ||',
       '''case 8: return !n[8] && (emergency || n[9] || n[13] || o.t_sec>=960.f ||
                (o.fuel_rate<=7.f && !n[6] && !mobile)) && (!saveMedium ||''')
header.write_text(h,'utf8')
# Preserve the forward firing position while a crew holds the outer sector.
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
    dest=TREE/(side+'.bin')
    warm(side,tmp)
    if dest.is_file() and tmp.read_bytes()==dest.read_bytes():
        tmp.unlink()
    else:
        tmp.replace(dest)
