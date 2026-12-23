"""Bind TTC2 to the two-slot extension without changing TTC1 or the legacy SCAR."""
from pathlib import Path
import os
from textwrap import indent

import smoke_gym as gym

HERE = Path(__file__).resolve().parent


def library():
    return '\n'.join((HERE/f'{name}.scar').read_text('utf8') for name in
                     ('fieldcraft_exec', 'tactical_v2_view', 'hook/tactical_v2/cover', 'tactical_v2'))


def instrument(ext):
    def edit(src, dst):
        nonlocal ext
        if ext.count(src) != 1:
            raise ValueError(f'Unexpected V2 SCAR anchor {src}')
        ext = ext.replace(src, dst)

    # The base gym reads the same handles before branch.observe. Isolate its
    # per-item reads in this generated copy, leaving the shared SCAR untouched.
    def group_loop(anchor, group, item, *, prefix='', tail=''):
        kind, visit = ('Squad', 'TTC2_Squads') if group.startswith('sg') else ('Entity', 'TTC2_Entities')
        api = kind[0]+'Group'
        head = f'for i = 1, {api}_CountSpawned({group}) do\n'
        a = ext.index(head, ext.index(anchor))
        pad = ext[ext.rindex('\n', 0, a)+1:a]
        fetch = f'{pad}    local {item} = {api}_GetSpawned{kind}At({group}, i)'
        end = '\n'+pad+'end'
        b = ext.index(end+'\n', a)
        body = ext[a+len(head):b]
        if not body.startswith(fetch):
            raise ValueError(f'Unexpected V2 SCAR group lookup after {anchor}')
        edit(ext[a:b+len(end)], f'{prefix}{visit}({group},function({item}){body[len(fetch):]}{end}){tail}')

    edit('local n = EGroup_CountSpawned(eg)\n    for i = 1, n do', 'for i = 1, EGroup_CountSpawned(eg) do')
    group_loop('local function Gym_CacheMapPoints()', 'eg', 'e', prefix='local _,complete,n=',
               tail='''
    if not complete or n==0 or #GYM_STATE.points~=n then
        error(string.format("FATAL_TTC2_POINTS spawned=%d cached=%d",n,#GYM_STATE.points))
    end
    -- Join CAP targets and decision coordinates to the public flag geometry.
    for _,pt in ipairs(GYM_STATE.points) do
        Gym_EmitLog(string.format("TTC2_POINT_META point=%d kind=%d x=%.2f z=%.2f",pt.eid,pt.kind,pt.x,pt.z))
    end''')
    group_loop('local function Gym_FindHqPos(', 'eg', 'e', prefix='local hq,_,n=',
               tail='\n    if hq then return hq end')
    edit('''    local ok, sp = pcall(Player_GetStartingPosition, player)
    if ok and sp ~= nil then return sp end
    return World_Pos(0, 0, 0)''', '''    error(string.format("FATAL_TTC2_HQ spawned=%d",n))''')
    group_loop('local function CheckEnd()', 'eg', 'e')
    group_loop('local function Tick()', 'eg', 'e')
    edit('''    for i = 1, EGroup_CountSpawned(eg0) do
        table.insert(eNames, Gym_ShortBP(Entity_GetBlueprint(EGroup_GetSpawnedEntityAt(eg0, i))))
    end''', '''    TTC2_Entities(eg0,function(e) table.insert(eNames,Gym_ShortBP(Entity_GetBlueprint(e))) end)''')
    edit('''    for i = 1, SGroup_CountSpawned(sg0) do
        table.insert(sNames, Gym_ShortBP(Squad_GetBlueprint(SGroup_GetSpawnedSquadAt(sg0, i))))
    end''', '''    TTC2_Squads(sg0,function(sq)
        table.insert(sNames,Gym_ShortBP(Squad_GetBlueprint(sq)))
    end)''')

    # Publish each base handle only after its row. Supplemental weapon, cover
    # and member queries run later and must never filter P4's S/E rosters.
    group_loop('local sgOwn =', 'sgOwn', 'sq')
    edit('            ownSqMap[sid] = sq\n', '')
    edit('blocked,queue,setup))', 'blocked,queue,setup))\n            ownSqMap[sid]=sq')
    # Captured weapons keep the original blueprint. Map only foreign crews,
    # preserving the base fallback for other unrecognized units.
    edit('            if uidx == nil then uidx = 1 end', '''            if uidx==nil then
                local sov=GYM_OWN_FACTION=="soviet"
                if string.find(short,"at_gun",1,true) then uidx=sov and 7 or 6
                elseif string.find(short,"mortar",1,true) then uidx=sov and 6 or 3
                elseif string.find(short,"heavy_machine_gun",1,true) then uidx=sov and 5 or 2
                else uidx=1 end
            end''')

    # The same two visibility checks and public VP boundary as P4 R3.
    group_loop('local sgOpp =', 'sgOpp', 'esq')
    edit("if GYM_SELFPLAY and seeOk and canSee then", "if seeOk and canSee then")
    edit("if esq ~= nil and (not GYM_SELFPLAY or (seeOk and canSee == true)) then",
         "if esq ~= nil and seeOk and canSee == true then")
    start = ext.index("            if not GYM_SELFPLAY then\n                curOppAlive")
    edit(ext[start:ext.index("            if seeOk and canSee and not Gym_IsAirObject", start)], "")
    edit('                enSqMap[sid] = esq\n', '')
    edit('isVeh, isHmg, isAt, isMor, supp))',
         'isVeh, isHmg, isAt, isMor, supp))\n                enSqMap[sid]=esq')
    edit('if pt.ent ~= nil then', '''local position=TTC2_PointPosition(pt.ent,pt.eid)
        if position then''')
    edit('Player_CanSeePosition(own_p, Entity_GetPosition(pt.ent))', 'TTC2_Read(Player_CanSeePosition,own_p,position)')
    edit('pcall(World_IsInSupply, own_p, Entity_GetPosition(pt.ent))', 'pcall(World_IsInSupply, own_p, position)')
    edit("if not GYM_SELFPLAY or pt.kind == 3 or", "if pt.kind == 3 or")
    # Retry a stale cached handle from the world once, before exporting any P
    # rows. Never reinterpret a partial scan as a change to the map.
    a = ext.index('    local ptEntMap = {}')
    points = ext[a:ext.index('    local hLine = ', a)]
    edit(points, '''    local expectedPoints=#GYM_STATE.points
    local function readPoints()
''' + indent(points,'    ') + '''        return ptEntMap,pLines
    end
    local ptEntMap,pLines=readPoints()
    if #pLines~=expectedPoints then
        Gym_CacheMapPoints()
        ptEntMap,pLines=readPoints()
        if #pLines~=expectedPoints then
            error(string.format("FATAL_TTC2_POINTS expected=%d read=%d",expectedPoints,#pLines))
        end
    end

''')
    edit("GYM_STATE.opp_hq_pos = Gym_FindHqPos(opp_p)",
         "GYM_STATE.opp_hq_pos = {x=-GYM_STATE.own_hq_pos.x,z=-GYM_STATE.own_hq_pos.z}")
    marker = 'local function Gym_ExecCommands('
    edit(marker, '''local branch=Gym_TTC2(GYM_OWN_FACTION,Gym_ShortBP,Gym_EmitLog,Gym_Split,Gym_RepairAbility,
    function(msg) return Gym_Tactical(msg) end)
''' + marker)
    # A target can disappear between planning and dispatch. Keep protocol
    # calls outside the protected block so a broken bridge remains visible.
    start = ext.index('            if op == "BUILD" then')
    marker = '            if ok then GYM_STATE.cmds_ok = GYM_STATE.cmds_ok + 1'
    commands = ext[start:ext.index(marker, start)]
    edit(commands, '''            if op=="TTC2" then
                ok=branch.execute(f)
            elseif not pcall(function()
                if op=="CAP" then
                    local target=tonumber(f[3])
                    if not TTC2_PointPosition(ptEntMap[target],target) then return end
                end
''' + indent(commands,'    ') + '''            end) then ok=false end
            branch.dispatched(f,ok)
            if not ok then
                Gym_EmitLog(string.format("TTC2_CMD_FAIL t=%.3f op=%s actor=%s arg=%s",World_GetGameTime(),
                    op,f[2] or "-",f[3] or "-"))
            end
''')
    edit('        GYM_STATE.ended = true', '        GYM_STATE.ended = true\n        branch.finish()')
    marker = '    local obsStr = table.concat(parts, "\\n")'
    edit(marker, '''    branch.observe(own_p,opp_p,ownSqMap,enSqMap,ptEntMap,GYM_STATE.own_hq_pos,parts,true)
''' + marker)
    edit('elseif cmdStr ~= nil and cmdStr ~= "" then', 'elseif cmdStr ~= nil then\n        cmdStr=branch.plan(cmdStr)')
    return library()+'\n'+ext


def build_gym_scar(out_path, own_faction, opp_diff, *, german_1v1=False):
    if (own_faction not in ('soviet', 'german') or german_1v1 != (own_faction=='german') or opp_diff!=3
            or any(os.getenv('COH2_GYM_'+k) for k in ('EXT_SCAR','SELFPLAY','SAFE_REVERSE','AT_AUDIT','SAFE_ANTI_ARMOR'))):
        raise ValueError('TTC2 requires an unmodified expert 1v1')
    gym.build_gym_scar(out_path, own_faction, opp_diff, german_1v1=german_1v1)
    base = out_path.read_text('utf8')
    ext = (HERE/'rl_gym_ext.scar').read_text('utf8')
    if not base.endswith(ext):
        raise ValueError('Expected original gym extension')
    out_path.write_text(base[:-len(ext)]+instrument(ext), encoding='utf8', newline='\n')
    return out_path
