"""Generate the V2 engine only inside the two private MSVC trees."""
import hashlib
from pathlib import Path
import shutil

hook = Path(__file__).resolve().parents[1]
tree = Path.cwd()
if tree not in [hook/'build'/v for v in ('tactical_v2', 'realtime_tactical_v2')]:
    raise RuntimeError('wrong TTC2 output directory')
out = tree/'private'
if out.resolve() != out or (out/'src').resolve() != out/'src':
    raise RuntimeError('expected private build files')
shutil.copytree(hook/'src', out/'src', dirs_exist_ok=True)
shutil.copyfile(hook/'CMakeLists.txt', out/'CMakeLists.txt')
for name in ('gym_seat.h', 'gym_selfplay.h', 'gym_engine.h'):
    path = out/'src'/name
    text = path.read_text('utf8').replace('#ifdef COH2_GYM_TACTICAL\n', '#ifdef COH2_GYM_TACTICAL_V2\n')
    if name != 'gym_engine.h':
        path.write_text(text, encoding='utf8')
if hashlib.sha256(path.read_bytes()).hexdigest() != '7a5005b6b8018e07d9640b8a8c0fa6b1d5da428c6b7a5a2d3e650aad01fe7669':
    raise RuntimeError('review changed gym_engine.h before applying the V2 overlay')


def edit(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError(old)
    text = text.replace(old, new)


def span(start, stop, replacement):
    a = text.index(start)
    edit(text[a:text.index(stop, a + len(start))], replacement)


for name in ('coh2_unit_table', 'coh2_lnn_moe'):
    edit(f'../../../coh2_sim_lab/{name}.h', (hook.parents[1]/'coh2_sim_lab'/f'{name}.h').as_posix())
edit('#include "gym_tactical.h"', '#include "ttc2.h"')
edit('struct GymPoint {', '''#ifndef COH2_GYM_TACTICAL_V2
#error This private engine requires COH2_GYM_TACTICAL_V2
#endif
struct V2View {
    int suppressed{}, pinned{}, smg{}, cover{}, mg{}, fort{}, engineer{};
    float rallyX{}, rallyZ{};
};
struct GymPoint {''')
edit('    std::vector<GymPoint> pts;', '''    std::unordered_map<int,V2View> views;
    std::unordered_map<int,float> progress;
    std::vector<GymPoint> pts;''')
# The fixed-size buffer holds one row. A partial header would otherwise
# silently zero the cumulative building, unit and command counters.
edit('    if (!text || !*text) return false;', '    if (!text || std::strncmp(text,"H|",2)) return false;')
edit('            size_t clen = std::min(len, sizeof(line) - 1);', '''            if (len >= sizeof(line)) return false;
            size_t clen = len;''')
edit('                std::sscanf(line + 2,\n', '                if (p!=text || std::sscanf(line + 2,\n')
edit('&o.units_done_cnt, &o.cmds_ok, &o.cmds_fail);', '&o.units_done_cnt, &o.cmds_ok, &o.cmds_fail)!=40) return false;')
edit('''&pt.eid, &pt.in_supply) >= 5) {
                    o.pts.push_back(pt);
                }''', '''&pt.eid, &pt.in_supply)!=6 || pt.eid<=0) return false;
                o.pts.push_back(pt);''')
edit("            } else if (line[0] == 'X') {", '''            } else if (line[0]=='V') {
                int sid;
                V2View v{};
                if (std::sscanf(line+2,"%d|%d|%d|%d|%d|%d|%d|%d|%f|%f",&sid,&v.suppressed,
                    &v.pinned,&v.smg,&v.cover,&v.mg,&v.fort,&v.engineer,&v.rallyX,&v.rallyZ)!=10 ||
                    sid<=0 || !std::isfinite(v.rallyX) || !std::isfinite(v.rallyZ) ||
                    !o.views.emplace(sid,v).second) return false;
            } else if (line[0]=='Q') {
                int id;
                float progress;
                if(std::sscanf(line+2,"%d|%f",&id,&progress)!=2 || id<=0 ||
                    !(progress>=-1 && progress<=1) || !o.progress.emplace(id,progress).second) return false;
            } else if (line[0] == 'X') {''')
span('    if (pair) {\n        if (kSeat', '    // Tied to the actual', '''    if (pair || !g_modelPath[0] || !g_trajDir[0] || g_explore || g_diff!=3 ||
        !coh2_model_load(g_modelPath,&g_model) || g_model.faction!=g_faction ||
        (g_model.generation!=(g_faction ? 1595 : 1587) &&
         g_model.generation!=(g_faction ? 1599 : 1591))) return false;
    for (float w:g_model.w) if (!std::isfinite(w)) return false;
    g_modelLoaded=true;
    if (g_log) g_log("gym_engine: hot-loaded model=%s fac=%d gen=%d",g_modelPath,g_faction,g_model.generation);
''')
edit('    if (!ParseObs(obsText, o)) return "";', '''    if (!ParseObs(obsText, o) || !tactical.valid(o)) {
        if (g_log) g_log("FATAL_TTC2_OBS t=%.1f pts=%zu bDone=0x%x hq=%d bldg=%d units=%d S=%zu V=%zu",
            o.t_sec,o.pts.size(),o.bldg_done_mask,o.bldg_eid[0],o.bldg_done_cnt,o.units_done_cnt,o.own.size(),o.views.size());
        return "";
    }''')
edit('        ResetEpisode();','''        if (!ResetEpisode()) {
            if (g_log) g_log("FATAL_TTC2_BASE");
            return "";
        }''')
edit('    AttachOrderHistory(o);','''    if (!tactical.observe(o)) return "";
    AttachOrderHistory(o);''')
edit('g_macSteps.size() < 4 ||', 'g_macSteps.size() <= 30 ||')
edit('bDone=0x%x bldr=%d K/L=', 'bDone=0x%x bldr=%d hq=%d bldg=%d units=%d pt=%zu K/L=')
edit('builderSqId, o.k_sq, o.l_sq,', '''builderSqId, o.bldg_eid[0], o.bldg_done_cnt,
                  o.units_done_cnt, g_ptSteps.size(), o.k_sq, o.l_sq,''')
# P4 owns every wait, target, CAP exception, duplicate check and repair order.
# Preserve only an already legal infantry RET across later priority overrides.
# Don't enter the micro head early, force a choice or use V/Q as policy inputs.
edit('            // Store emergency constraints in the behavior mask itself', '''            const unsigned pressureRet = capper && s.in_combat && !s.garrisoned &&
                dHq>35.f && s.supp>=.65f ? (omask & (1u<<10)) : 0u;
            // Store emergency constraints in the behavior mask itself''')
edit('            if (omask == 0) continue;', '''            if (!repair) omask |= pressureRet;
            if (omask == 0) continue;''')
path.write_text(text, encoding='utf8')
