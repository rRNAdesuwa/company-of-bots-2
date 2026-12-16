"""Build an isolated, version-pinned variant of the production policy.

Only generated files under hook/build/p5/private are written. Keep the
shared computation in the source of record, with no P5 switch in legacy code.
"""
import hashlib
from pathlib import Path
import shutil

P5 = Path(__file__).resolve().parent
HOOK = P5.parent
OUT = Path.cwd() / 'private'
if OUT.parent != (HOOK / 'build/p5').resolve() or OUT.resolve() != OUT:
    raise RuntimeError('wrong P5 output directory')
OUT.mkdir(exist_ok=True)
shutil.copyfile(HOOK / 'CMakeLists.txt', OUT / 'CMakeLists.txt')
shutil.copytree(HOOK / 'src', OUT / 'src', dirs_exist_ok=True)


def edit(name, digest, substitutions):
    path = OUT / 'src' / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f'{name} changed, review P5 overlay first')
    text = path.read_text('utf8')
    for anchor, new in substitutions:
        if isinstance(anchor, tuple):
            first, last = anchor
            i = text.index(first)
            text = text[:i] + new + text[text.index(last, i+len(first)):]
        else:
            if text.count(anchor) != 1:
                raise ValueError(anchor)
            text = text.replace(anchor, new)
    path.write_text(text, 'utf8')


edit('session_bootstrap.cpp','64e459325780e493f248782ec24aac096ce269a6468e1b940cd19fd0a20aead7',[
    ('namespace promoter_session {','#include "fastsim_burst.h"\nnamespace promoter_session {'),
    ('bool RestrictLocalBattleRoster(uintptr_t base) {','#include "roster.inc"\nbool RestrictLocalBattleRoster(uintptr_t base) {'),
    ('return !GermanDuelRequested() || SetDuelDefault(base,true);','return p5_roster::install(base);'),
    ('if (GermanDuelRequested()) return false;\n    constexpr unsigned char compiledRoster',
     'return false; // no other executable layout accepted\n    constexpr unsigned char compiledRoster'),
    ('SetDuelDefault(base,false);','p5_roster::restore();'),
    ('if (!SetDuelDefault(base,false)) {','if (!p5_roster::restore()) {'),
    ('g_state.store(BootstrapState::Faulted);\n        if (g_logger) g_logger("session bootstrap faulted after',
     'if(p5_roster::installed) p5_roster::restore();\n        g_state.store(BootstrapState::Faulted);\n        if (g_logger) g_logger("session bootstrap faulted after'),
])
edit('gym_ostheer.h','983483014c45115ede02878b64d02655d17225b7ae9e4ea5c3bd15e7da7b1752',[
    ('float dangerUntil[GYM_MAX_PT_CANDS]','float dangerUntil[kPointLimit]'),
    *((f'{field}[GYM_MAX_PT_CANDS]',f'{field}[kPointLimit]') for field in
      ('cutUntil','previousOwner','previousId','supplied','junction')),
    ('std::min(int(o.pts.size()),GYM_MAX_PT_CANDS)','int(o.pts.size())'),
])
edit('gym_expert.h','86a44c45045eaf0e6c4b6da71a3cde7b016ddc00986cdc7e2d15db9b3e2941f8',[
    ('for (const auto& a:o.own) if (Dist2D(a.x,a.z,e.x,e.z)<8.f) v=-10;',
     '''for (const auto& a:o.own) if (Dist2D(a.x,a.z,e.x,e.z)<8.2f) v=-10;
        for (const auto& a:o.ally) if (Dist2D(a.x,a.z,e.x,e.z)<8.2f) v=-10;'''),
])

edit('gym_engine.h','7a5005b6b8018e07d9640b8a8c0fa6b1d5da428c6b7a5a2d3e650aad01fe7669',[
    ('#include <windows.h>', '''#include <windows.h>
#include <charconv>
#include <string_view>
#include <tuple>'''),
    *((f'../../../coh2_sim_lab/{h}.h',(HOOK.parents[1]/'coh2_sim_lab'/f'{h}.h').as_posix())
      for h in ('coh2_unit_table','coh2_lnn_moe')),
    ('int in_supply;', 'int in_supply; int contributor{};'),
    ('int target_pt;', 'int target_pt; int role;'),
    ('struct GymEnemySquad {','struct GymEnemySquad {\n    int role;'),
    ('std::vector<GymEnemySquad> en;', 'std::vector<GymEnemySquad> en,ally,fort; int seats;'),
    ('#include "gym_home.h"', '#include "protocol.h"\n#include "gym_home.h"'),
    (' ^ (static_cast<uint64_t>(GetCurrentProcessId()) * 0x9E3779B97F4A7C15ULL)', ''),
    (('        if (coh2_model_load(g_modelPath, &tmp)) {','    // Tied to the actual'),
     '''        if (!coh2_model_load(g_modelPath,&tmp) || tmp.faction!=g_faction || g_diff!=3)
            return false;
        for(float w:tmp.w) if(!std::isfinite(w)) return false;
        g_model=tmp;
        g_modelLoaded=true;
        if(g_log) g_log("gym_engine: hot-loaded model=%s fac=%d gen=%d",g_modelPath,g_faction,g_model.generation);
    } else return false;
'''),
    (('inline bool ParseObs(', '// A persistent worker'),'''inline bool ParseObs(const char* text, GymObs& o) {
    char digest[66]{},plan[10]{};
    auto slots=GetEnvironmentVariableA("COH2_P5_SLOTS",plan,sizeof(plan));
    return text && GetEnvironmentVariableA("COH2_P5_DIGEST",digest,sizeof(digest))==64 &&
        slots>=2 && slots<=8 && !(slots%2) && wire.parse(text,digest,slots/2,o);
}

'''),
    (('    if (!ParseObs(obsText, o))','    AttachOrderHistory(o);'),
     '''    auto reject=[](){ wire.failed=true; if(g_log) g_log("FATAL_P5_FRAME %d",wire.seq); return std::string{}; };
    if (!ParseObs(obsText,o) || Pair) return reject();
    if(wire.seq==1) { if(!ResetEpisode()) return reject(); }
    else if(!g_epActive || !(o.t_sec>g_lastStepSec)) return reject();
'''),
    ('if (Dist2D(s.x, s.z, pt.x, pt.z) < 18 && rewarded.insert',
     'if (personalConversion(pt,s.sq_id) && Dist2D(s.x, s.z, pt.x, pt.z) < 18 && rewarded.insert'),
    ('if (o.fuel_rate >= 10.0f + 7.0f * i', 'if (o.seats==1 && o.fuel_rate >= 10.0f + 7.0f * i'),
    ('if (s.uidx < 0 || s.uidx >= COH2_NUM_UNITS) continue;\n        const Coh2UnitSpec& u = COH2_UNITS[fac][s.uidx];\n        roleCnt',
     '''if (s.uidx < 0 || s.uidx >= COH2_NUM_UNITS) {
            if(s.role>=0) ++roleCnt[s.role];
            continue;
        }
        const Coh2UnitSpec& u = COH2_UNITS[fac][s.uidx];
        roleCnt'''),
    (('        int r = e.is_veh ?', '        if (Dist2D(o.own_hq_x'),
     '''        if(e.role>=0) g_seenEnemyRoles[e.role]=std::min(4.f,g_seenEnemyRoles[e.role]+.35f/o.seats);
        enPwr+=readPower(e);
'''),
    ('    hqThr = coh2_clampf(hqThr,', '''    enPwr/=o.seats;
    for(const auto& v:o.fort) if(Dist2D(o.own_hq_x,o.own_hq_z,v.x,v.z)<95.f) hqThr+=.5f;
    hqThr = coh2_clampf(hqThr,'''),
    ('if (nCands >= GYM_MAX_MAC_CANDS) return;', 'if (nCands >= GYM_MAX_MAC_CANDS) { wire.failed=true; return; }'),
    ('int nearDmgVehId = 0;', '''for(const auto& v:o.ally) {
            float d=Dist2D(s.x,s.z,v.x,v.z);
            if(d<50.f) localAlly+=readPower(v);
            if(d<46.f && (v.is_at || v.role==ROLE_TD || v.role==ROLE_MED_TANK || v.role==ROLE_HEAVY_TANK)) covered=true;
            if(d<36.f && v.role>=0 && v.role<=ROLE_HMG) screened=true;
            if(d<38.f && v.role>=0 && v.role<=ROLE_INF) lineNear=true;
        }
        for(const auto& v:o.fort) {
            float d=Dist2D(s.x,s.z,v.x,v.z);
            if(d<50.f) localEnemy+=readPower(v);
            if(d<52.f && v.is_at) enemyAT=true;
            if(v.is_hmg) nearHmgD=std::min(nearHmgD,d);
        }
        int nearDmgVehId = 0;'''),
    ('for (int pi = offerHome ? -1 : 0; pi < realPts && nPt < GYM_MAX_PT_CANDS; ++pi) {',
     '''std::vector<int> legal;
            for (int pi = offerHome ? -1 : 0; pi < realPts; ++pi) {'''),
    ('                float d = Dist2D(s.x, s.z, pt.x, pt.z);\n                float sc = -d',
     '''                legal.push_back(pi);
            }
            auto rank=[&](int i){
                const auto& p=i<0?homePoint:o.pts[i];
                bool critical=i<0 || p.kind==3 || i==prevPt || p.kind==1 ||
                    (ost && (i==g_ost.trunk || g_ost.cutUntil[i]>o.t_sec || g_ost.junction[i]>0));
                float distance=Dist2D(s.x,s.z,p.x,p.z);
                for(const auto& v:o.en) if(Dist2D(v.x,v.z,p.x,p.z)<35.f) distance+=12.f;
                return std::tuple(!critical,distance,p.eid);
            };
            if(!reducePoints(legal,rank,wire.reduced)) return reject();
            for(int pi:legal) {
                const bool localSector=ost && ord==0 && pi>=0 && o.pts[pi].kind!=3;
                const bool base=pi<0;
                const auto& pt=base?homePoint:o.pts[pi];
                float d = Dist2D(s.x, s.z, pt.x, pt.z);
                float sc = -d'''),
    ('pf[11] = coh2_clampf(static_cast<float>(alliesOn)', '''int nearby=0;
                for(const auto& a:o.ally) if(Dist2D(pt.x,pt.z,a.x,a.z)<18.f) ++nearby;
                pf[11] = coh2_clampf(static_cast<float>(alliesOn+nearby)'''),
    (('    std::string cmds = RunGymStep<false,Observer>(obs);','    pushLStr(L, cmds.c_str()'),
     '''    if(!obs || !len || len>2*1024*1024 || std::memchr(obs,0,len)) wire.failed=true;
    std::string cmds=wire.failed?"":RunGymStep<false,Observer>(obs);
    if(wire.failed) { cmds.clear(); if(g_log)g_log("FATAL_P5_PROTOCOL"); }
'''),
    (('    if (s) {\n        std::sscanf(s, "%d|%d|%f|%f|%f|%d|%d|%d|%d"', '    pushLStr(L, "OK", 2);'),
     '''    if(g_log) g_log("P5_WIRE frames=%d bytes=%d pts=%d own=%d ally=%d enemy=%d forts=%d reduced=%d failed=%d",
        wire.seq,wire.maxBytes,wire.maxPoints,wire.maxOwn,wire.maxAlly,wire.maxEnemy,wire.maxFort,wire.reduced,wire.failed);
    if (!s || wire.failed || !wire.seq || !Fields{std::string_view(s,len)}.all(wt,ot,ovp,evp,gsec,bd,ud,cok,cfl)
        || wt<0 || wt>1 || ot!=0 || ovp<0 || ovp>500 || evp<0 || evp>500 || gsec<=0 || cok<=0
        || !FinishEpisode(wt, ot, ovp, evp, gsec, bd, ud, cok, cfl)) {
        if(g_log)g_log("FATAL_P5_END");
        return 0;
    }
'''),
])
engine=OUT/'src/gym_engine.h'
text=engine.read_text('utf8').replace('pi<GYM_MAX_PT_CANDS','pi<kPointLimit')
engine.write_text(text,'utf8')
(OUT/'types.h').write_text(text[text.index('struct GymPoint {'):text.index('inline uintptr_t g_base')], 'utf8')

