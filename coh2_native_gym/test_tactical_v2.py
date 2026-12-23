"""Offline only. Uses Lua 5.1 and the Release test binary, never a game process."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
from unittest.mock import patch

from lupa.lua51 import LuaRuntime
import numpy as np
import pytest

import realtime_duel as rt
import selfplay as sp
import tactical_v2_ppo as ppo
import tactical_v2_probe as probe
import tactical_v2_scar as scar
from ttc2 import realtime_duel as visible
from hook.tactical_v2 import keep_replay

ROOT = rt.GYM
BUILD = ROOT/"hook/build/tactical_v2"


def test_p0_switches():
    with patch.object(rt,"run_one_realtime") as run:
        with patch.object(sys,"argv",["demo","--with-sound","--map","novgorod_outskirts"]):
            rt.main()
        assert run.call_count==2
        for c in run.call_args_list:
            kw = c.kwargs
            assert kw["tactical_branch"] and not kw["tactical_v2"] and kw["with_sound"]
            assert kw["map_id"]=="novgorod_outskirts" and kw["duplex"] and not kw["windowed"]
        for flag in ("--tactical-v2","--no-tactical-branch"):
            with patch.object(sys,"argv",["demo","--faction","soviet",flag,"--no-duplex","--windowed"]):
                rt.main()
            kw = run.call_args.kwargs
            assert not kw["tactical_branch"] and kw["tactical_v2"]==(flag=="--tactical-v2")
            assert kw["windowed"] and not kw["duplex"]
        for bad in (["--tactical-branch","--tactical-v2"],["--tactical-v2-model","a"],
                    ["--tactical-v2","--tactical-model","a","--faction","german"]):
            with patch.object(sys,"argv",["demo",*bad]),pytest.raises(SystemExit):
                rt.main()


@pytest.mark.parametrize("side",range(2))
def test_demo_defaults_and_scar(tmp_path,side):
    fac = sp.SIDES[side]
    info = rt.tactical_weights(fac,None)
    assert info["gen"]==(6,18)[side] and info["sha256"]==rt.P4_SHA256[fac]
    assert rt.map_index("crossroads")==4 and rt.map_index("novgorod_outskirts")==7
    with rt.duel_environment(tmp_path,tmp_path,fac,3,ppo.champion(side),0,tmp_path,info,7):
        assert os.environ["COH2_GYM_MAP_IDX"]=="7"
        path = tmp_path/"demo.scar"
        rt.smoke_gym.build_gym_scar(path,fac,3,german_1v1=bool(side),tactical_branch=True,tactical_r3=True)
        assert "Gym_EmitLog,Gym_Split,true)" in path.read_text("utf8")
        scar.build_gym_scar(path,fac,3,german_1v1=bool(side))
        data = path.read_text("utf8")
        assert "branch.dispatched(f,ok)" in data and "branch.finish()" in data
        assert "Gym_TacticalBranch(" not in data and "TTC2_FIXTURE" not in data
        assert "or (seeOk and canSee == true)" not in data and "curOppAlive[sid] = isVeh" not in data
        LuaRuntime().execute('assert(loadstring(...))',data)
    assert ppo.BRIDGE.is_file() and rt.V2_BRIDGE.is_file()
    path = tmp_path/"ttc2.bin"
    ppo.initialize(path,side)
    assert rt.tactical_weights(fac,path,True)["format"]=="TTC2"
    with pytest.raises(ValueError):
        rt.tactical_weights(fac,rt.TACTICAL_BEST[fac],True)
    with pytest.raises(ValueError):
        rt.tactical_weights(fac,path,False)


def test_partial_readback():
    log = "\n".join(f"GYM_LUA: P4_{event} side=soviet t=35.000 id={i} sid=3 act=3 status={s}"
                    for i,event,s in [(1,"PICK",0),(1,"READ",1),(1,"READ",4),
                                      (2,"PICK",0),(2,"READ",1),(2,"READ",2)])
    assert rt.action_summary(log)["by_action"][3]==dict(choices=2,dispatched=2,product=1,confirmed=1,
                                                        rejected=0,unconfirmed=1)


@pytest.fixture
def lua():
    vm = LuaRuntime(unpack_returned_tuples=True)
    vm.execute(scar.library()+"\n"+(ROOT/"hook/tactical_v2/test_world.lua").read_text("utf8"))
    return vm.execute


INACTIVE = "No Squad state Active, all entities have been despawned or destroyed"


def test_inactive_conscript_leaves_other_squads_running(lua):
    lua('''
    local err=...
    setup(2); t=26.9; enemy("pioneer_squad_mp",10)
    local recruit=unit(50002,a.bp,-80)
    own[50002]=recruit
    local active=Squad_GetActiveCommand
    function Squad_GetActiveCommand(s)
        if s==recruit then error(err) end
        return active(s)
    end
    assert(tick("")=="TTC2|1" and call=="face")
    local v=branch.view
    assert(#v.ids==1 and v.ids[1]==1 and not v.own[50002])
    assert(not string.find(table.concat(parts),"V|50002|",1,true))
    assertRead(1)
    Squad_GetActiveCommand=active
    a.p=dest; tick("",1.5)
    assert(v.own[50002] and v.ids[2]==50002)
    assertRead(1,2)
    ''',INACTIVE)


@pytest.mark.parametrize("fault",[
    "a.n=0", "Squad_Count=fail", "Squad_EntityAt=fail",
    "Squad_EntityAt=function(s,i) if i==0 then return s.e end end",
    "Entity_IsSpawned=fail", "Entity_IsSpawned=function(e) return e==a.e end",
    "Entity_IsAlive=function(e) return e~=a.e end",
    "Squad_GetPosition=fail", "Squad_IsInHoldEntity=fail", "Entity_GetWeaponHardpointCount=fail",
])
def test_transient_members_are_never_candidates(lua,fault):
    lua('''
    setup(0)
    local err=...
    local function fail() error(err) end
    local queried=0
    Squad_FindCover=function() queried=queried+1; error(err) end
    '''+fault+'''
    point(4); tick("")
    assert(#branch.view.ids==0 and not branch.view.own[1])
    assert(#requests==0 and queried==0)
    ''',INACTIVE)


def test_partial_enemy_scan_never_publishes_an_arc(lua):
    lua('''
    local err=...
    setup(0); enemy("mg42_heavy_machine_gun_squad_mp",20,"mg42_hmg_mp")
    foes[3]=unit(3,"grenadier_squad_mp",90)
    theirs={{id=90,bp="machine_gun_nest_mp",p=p(20)}}
    point(4); pts[41]={id=41,p=p(6),progress=.25}; pts[42]={id=43,p=p(8),progress=.8}
    local bp,heading,position=Entity_GetBlueprint,Entity_GetHeading,Entity_GetPosition
    function Entity_GetBlueprint(e)
        if e.id==2001 then error(err) end -- after the sync weapon on member zero
        return bp(e)
    end
    function Entity_GetHeading(e) if e==theirs[1] then error(err) end; return heading(e) end
    function Entity_GetPosition(e) if e==pts[40] then error(err) end; return position(e) end
    tick("")
    local v=branch.view
    assert(#v.arcs==0 and #v.enemies==1 and v.enemies[1].id==3)
    assert(not v.progress[40] and v.progress[41]==.25 and not v.progress[42] and not v.own[1].arc)
    ''',INACTIVE)


def test_stale_cover_and_neutral_weapon(lua):
    lua('''
    local err=...
    setup(4); point(4); found=p(2)
    wall={id=66,bp="rough_m_01",p=p(3),h=p(1)}
    local valid=Entity_IsSpawned
    Entity_IsSpawned=function(e) return e~=wall end
    tick(""); assert(#requests==0) -- incomplete cover search cannot authorize construction
    Entity_IsSpawned=valid
    Squad_FindCover=function() error(err) end
    tick("",3); assert(#requests==0)
    setup(5)
    weapons={{id=80,p=p(2),sync=true},{id=81,p=p(5),sync=true}}
    function Squad_CanCaptureTeamWeapon(s,e) if e.id==80 then error(err) end; return true end
    function Cmd_CaptureTeamWeapon(g,eg) call=eg[1].id end
    tick(""); assert(call==81); assertRead(1)
    ''',INACTIVE)


@pytest.mark.parametrize("action",[3,5])
def test_neutral_object_without_member_state_checks_identity_at_dispatch(lua,action):
    lua('''
    local action=...
    local target,valid
    local spawned=Entity_IsSpawned
    function Entity_IsSpawned(e)
        if e==target then error("no member state") end
        return spawned(e)
    end
    function Entity_IsValid(id) return valid and id==target.id end
    local function start()
        setup(action)
        if action==3 then
            point(4); found=p(2)
            enemy("grenadier_squad_mp",22); a.attacking=true
            wall={id=66,bp="rough_m_01",p=p(3),h=p(1)}
            target=wall
        else
            target={id=80,bp="team_weapon",p=p(7),sync=true}
            weapons={target}
        end
    end
    valid=false; start(); tick(""); assert(#requests==0)
    valid=true; start(); tick(""); assertRead(1)
    assert(call==(action==3 and "face" or "recrew"))
    start()
    branch.observe(1,2,own,foes,pts,home,{})
    assert(branch.plan("")=="TTC2|1")
    target.id=target.id+1
    local f={"TTC2","1"}
    local sent=branch.execute(f); branch.dispatched(f,sent)
    assert(not sent and call==nil); assertRead(3)
    ''',action)


def test_late_ability_error_releases_lock_and_preserves_unknown_outcome(lua):
    lua('''
    local err=...
    setup(7); team()
    local cast=Squad_CanCastAbilityOnSquad
    local function fail() error(err) end
    Squad_CanCastAbilityOnSquad=fail
    tick(""); assert(#requests==0)
    Squad_CanCastAbilityOnSquad=cast
    branch.observe(1,2,own,foes,pts,home,{})
    assert(branch.plan("")=="TTC2|1")
    Squad_CanCastAbilityOnSquad=fail
    local f={"TTC2","1"}
    local sent=branch.execute(f); branch.dispatched(f,sent)
    assert(not sent and call==nil); assertRead(3)
    Squad_CanCastAbilityOnSquad=cast
    tick("",1.5); assertRead(3,1)
    Squad_GetActiveCommand=fail; Squad_IsValid=fail
    tick("",21); assertRead(3,1,5)
    assert(#outcomes==2 and outcomes[1][5]=="-1" and outcomes[2][5]=="-1")
    ''',INACTIVE)


def test_generated_tick_keeps_readable_base_s_when_tactical_inspection_fails(tmp_path):
    path=tmp_path/"soviet.scar"
    scar.build_gym_scar(path,"soviet",3)
    vm=LuaRuntime()
    vm.execute("function Scar_AddInit() end\n"+path.read_text("utf8")+"\n"+
               (ROOT/"hook/tactical_v2/test_world.lua").read_text("utf8"))
    frames=vm.execute('''
    local err=...
    setup(0); t=25.4; point(80)
    local hq={id=40254,bp="hq_mp",p=home}
    local stale={id=40400,bp="barracks_mp",p=p(50)}
    mine={stale,hq}
    local recruit=unit(50002,a.bp,-80)
    local roster={a}
    local foe=unit(50003,"grenadier_squad_mp",120)
    function World_GetPlayerCount() return 2 end
    World_GetPlayerAt=identity
    function Player_GetRaceName(i) return i==1 and "soviet" or "german" end
    function Player_GetTeam(i) return i-1 end
    function Player_IsHuman(i) return i==1 end
    function AI_IsAIPlayer(i) return i==2 end
    AI_IsEnabled=AI_IsAIPlayer
    function AI_GetDifficulty(i) return i==1 and 0 or 3 end
    function Player_GetResourceRate() return 4/60 end
    function Player_GetCurrentPopulation() return 12 end
    function Player_GetMaxPopulation() return 100 end
    function World_GetStrategyPoints(g) EGroup_Add(g,pts[40]) end
    function Player_GetSquads(i) return i==1 and roster or {foe} end
    SGroup_CountSpawned=EGroup_CountSpawned
    SGroup_GetSpawnedSquadAt=EGroup_GetSpawnedEntityAt
    Rule_AddInterval=identity; Gym_Log=echo; Gym_Tactical=wire
    local frames,casting={},false
    function Gym_Step(s)
        frames[#frames+1]=s
        if t==28.4 then
            casting=true
            return "SNARE|1|50003;MOVE|1|50|0;"
        end
        return ""
    end
    local active,position,bp=Squad_GetActiveCommand,Squad_GetPosition,Entity_GetBlueprint
    function Squad_GetActiveCommand(s)
        if s==recruit and t==26.9 then error(err) end
        return active(s)
    end
    function Squad_GetPosition(s)
        if s==foe and t==26.9 then error(err) end
        if s==foe and casting then casting=false; error(err) end
        return position(s)
    end
    function Entity_GetBlueprint(e) if e==stale then error(err) end; return bp(e) end
    Gym_Init(); Gym_TickSafe()
    own[50002]=recruit; roster={recruit,a}
    t=26.9; Gym_TickSafe()
    t=28.4; Gym_TickSafe()
    assert(not casting and call=="move") -- stale ability target must not cancel the next order
    recruit.n=0; t=29.9; Gym_TickSafe()
    recruit.n=6; t=31.4; Gym_TickSafe()
    local log=table.concat(logs," ")
    assert(#frames==5 and not string.find(log," ERR:",1,true),log)
    return frames
    ''',INACTIVE)
    for i in range(1,6):
        frame=frames[i]
        expected={"1","50002"} if i>=2 else {"1"}
        assert ("V|50002|0|0|0|-1|" in frame)==(i in (2,4))
        assert set(re.findall(r"^S\|(\d+)\|",frame,re.M))==expected
        assert set(re.findall(r"^V\|(\d+)\|",frame,re.M))==expected
        assert ("E|50003|" in frame)==(i!=2)
        assert frame.splitlines()[0].split("|")[35]=="0"  # no false squad loss
    assert frames[4].splitlines()[0].split("|")[-2:]==["1","1"]  # dispatched, rejected
    src=tmp_path/ppo.NAME
    ppo.initialize(src,0)
    native(tmp_path,src,frames[2]+"\n\n"+frames[3]+"\n\n")


@pytest.mark.parametrize("bp,body,kind",[
    ("t_34_76_squad_mp","t_34_76_mp","reverse"),("t_34_85_squad_mp","t_34_85_mp","reverse"),
    ("t-70m_mp","t_70m_mp","reverse"),("su-76m_mp","su_76m_mp","reverse"),("su-85_mp","su_85_mp","reverse"),
    ("panzer_iv_squad_mp","panzer_iv_sdkfz_161_mp","reverse"),
    ("stug_iii_squad_mp","stug_iii_g_sdkfz_141_1_mp","reverse"),
    ("ostwind_squad_mp","ostwind_flak_panzer_mp","reverse"),
    ("m1942_zis-3_76mm_at_gun_squad_mp","m1942_76mm_divisional_gun_zis-3_mp","gun"),
    ("pak40_75mm_at_gun_squad_mp","pak40_75mm_at_gun_mp","gun")])
def test_reverse_across_ticks(lua,bp,body,kind):
    lua('''
    setup(1)
    local bp,ebp,kind=...
    a=unit(1,bp,0,1,ebp); own[1]=a
    enemy("pioneer_squad_mp",15); b.p.z=4; a.hit=true
    assert(tick("MOVE|1|-20|0")=="TTC2|1" and call==kind)
    assertRead(1)
    for _,op in ipairs({"MOVE|1|-80|0","AMOVE|1|50|0","ATK|1|2|15|10"}) do
        a.p=p(a.p.x-2); a.e.p=a.p
        assert(tick(op,1.5)=="")
        assertRead(1)
        assert(acks[#acks][4]=="9")
    end
    a.p=p(-11); a.e.p=a.p
    assert(tick("MOVE|1|30|0",1.5)=="MOVE|1|30|0")
    assertRead(1,2)
    ''',bp,body,kind)


def test_reverse_stall_or_emergency(lua):
    lua('''
    setup(1); tank(); a.hit=true; enemy("pioneer_squad_mp",14)
    tick(""); tick("",4.5); assertRead(1,5)
    setup(1); tank(); a.hit=true; enemy("pioneer_squad_mp",14)
    tick(""); assert(tick("RET|1",1.5)=="RET|1"); assertRead(1,5)
    setup(1); tank(); a.hit=true; enemy("pioneer_squad_mp",14)
    tick(""); a.e.h=p(-1); a.p=p(-10); a.e.p=a.p; tick("",1.5); assertRead(1,5)
    ''')


def test_reverse_requires_a_real_withdrawal_or_damaged_vehicle_under_fire(lua):
    lua('''
    setup(0); tank(); enemy("grenadier_squad_mp",15)
    a.hp=1; a.hit=true
    tick("ATK|1|2|15|0"); tick("AMOVE|1|20|0",1.5); tick("",1.5)
    a.hp=.6; a.hit=false
    tick("",1.5); tick("MOVE|1|20|0",1.5); tick("MOVE|1|-4|0",1.5)
    assert(#requests==0)
    a.hit=true; b.p.z=10; tick("",1.5); assert(#requests==0)
    b.p.z=0; tick("",1.5); assert(#requests==1)
    for i=1,6 do tick("",1.5) end
    assert(#requests==1)
    tick("",1.5); assert(#requests==2)
    setup(1)
    a=unit(1,"pak40_75mm_at_gun_squad_mp",0,4,"pak40_75mm_at_gun_mp")
    a.hit=true; a.hp=.6; own[1]=a; enemy("conscript_squad_mp",14)
    tick(""); tick("ATK|1|2|14|0"); tick("MOVE|1|-100|0")
    assert(#requests==0)
    assert(tick("MOVE|1|-20|0")=="TTC2|1" and call=="gun")
    ''')


def test_evade_rejects_ordinary_fire_and_checks_matchup(lua):
    lua('''
    setup(2); enemy("grenadier_squad_mp",8); a.hit=true
    for i=1,20 do assert(tick("ATK|1|2|8|0",1.5)=="ATK|1|2|8|0") end
    assert(#requests==0)
    a.supp=.55; assert(tick("")=="TTC2|1")
    assert(string.find(logs[1],"reason=suppressed",1,true))
    setup(0); enemy("pioneer_squad_mp",14); tick(""); assert(#requests==0)
    b.p.x=10; a.e.weapon="ppsh_41_mp"; tick(""); assert(#requests==0)
    a.e.weapon=nil; a.cover=2; tick(""); assert(#requests==0)
    a.cover=0; tick(""); assert(#requests==1)
    for i=1,6 do tick("",1.5) end
    assert(#requests==1)
    tick("",1.5); assert(#requests==2)
    setup(2); enemy("mg42_heavy_machine_gun_squad_mp",20,"mg42_hmg_mp")
    b.moving=true; tick(""); assert(#requests==0)
    b.moving=false; assert(tick("")=="TTC2|1")
    ''')


def test_evade_heavy_armor_and_high_value_opportunities(lua):
    lua('''
    setup(0); enemy("t-70m_mp",10); b.target=a; tick(""); assert(#requests==0)
    enemy("panzer_iv_squad_mp",20); b.target=a; tick(""); assert(#requests==0)
    b.p.x=15; b.target=nil; tick(""); assert(#requests==0)
    b.target=a; a.e.weapon="ptrs"; tick(""); assert(#requests==0)
    a.e.weapon=nil; Squad_HasAbility=function() return true end
    tick(""); assert(#requests==0) -- legal snare against this target
    b.illegal=true; tick(""); assert(#requests==1)
    assert(string.find(logs[1],"reason=armor",1,true))
    foes={}; point(3); take=5; weapons={{id=80,bp="team_weapon",p=p(4),sync=true}}
    assert(tick("",1.5)=="" and requests[2][4]=="17") -- first offer is sandbags
    assert(tick("",1.5)=="TTC2|1" and call=="recrew")
    assert(requests[3][4]=="33")
    ''')


def test_no_leak_and_mg_geometry(lua):
    lua('''
    setup(0); enemy("mg42_heavy_machine_gun_squad_mp",20,"mg42_hmg_mp")
    b.hidden=true; tick(""); assert(#requests==0)
    b.hidden=false; b.e.hidden=true; tick(""); assert(#branch.view.arcs==0)
    b.e.hidden=false; tick("AMOVE|1|10|0")
    local V=branch.view
    assert(V.sector(p(-25)) and not V.sector(p(-25.1)))
    assert(V.sector(p(10,16)) and not V.sector(p(10,18)))
    local f=requests[#requests]
    assert(f[14]=="1" and f[15]=="1" and f[16]=="1")
    b.e.bp="m1910_maxim_heavy_machine_gun_mp"; tick("")
    assert(V.sector(p(10,10)) and not V.sector(p(10,10.1)))
    local n=#requests
    a.p=p(10,-26); tick("AMOVE|1|10|26",12)
    assert(V.path(a.p,p(10,26),V.sector) and not V.sector(a.p) and #requests==n)
    a.pinned=true; a.suppressed=true; a.supp=.67
    local n=#requests
    tick("RET|1"); assert(#requests==n and string.find(parts[#parts],"V|1|1|1|",1,true))
    ''')


@pytest.mark.parametrize("enemy_bp,weapon",[
    ("pioneer_squad_mp",None),("panzer_grenadier_squad_mp",None),("assault_grenadier_squad_mp",None),
    ("conscript_squad_mp","ppsh_41_mp"),("panzer_iv_squad_mp",None)])
def test_evade(lua,enemy_bp,weapon):
    lua('''
    setup(2)
    local bp,w=...
    enemy(bp,10); b.e.weapon=w; b.target=a; point(8)
    assert(tick("CAP|1|40")== "TTC2|1" and call=="face")
    assertRead(1)
    a.p=dest; tick("",1.5); assertRead(1,2)
    ''',enemy_bp,weapon)


@pytest.mark.parametrize("bp",["machine_gun_nest_mp","axis_bunker_starting_position_mp","bunker_mp"])
def test_fort_only_proposes_evasion_and_never_overwrites_keep(lua,bp):
    lua('''
    setup(0)
    local bp=...
    local fort={bp=bp,p=p(20),id=99,h=p(1),hidden=true}
    theirs={fort}
    assert(tick("AMOVE|1|20|0")=="AMOVE|1|20|0")
    fort.hidden=false
    assert(tick("AMOVE|1|20|0")=="AMOVE|1|20|0" and call==nil)
    assert(#requests==1 and requests[1][4]=="5") -- KEEP or EVADE_THREAT
    assert((#branch.view.arcs==0)==(bp=="bunker_mp"))
    a.attacking=true
    assert(tick("",1.5)=="" and call==nil)
    a.e.weapon="flamethrower_mp"; a.e.canFire=true
    assert(tick("AMOVE|1|20|0",1.5)=="AMOVE|1|20|0" and call==nil)
    assert(tick("",1.5)=="" and call==nil and #acks==0)
    a.e.weapon=nil; take=2
    assert(tick("AMOVE|1|20|0",12)=="TTC2|1" and call=="face")
    assertRead(1)
    ''',bp)


def test_native_cover_and_budget(lua):
    lua('''
    setup(3)
    point(4); found=p(2); wall={id=66,bp="rough_m_01",p=p(3),h=p(1)}
    enemy("grenadier_squad_mp",22); a.hit=true
    assert(tick("ATK|1|2|22|0")=="TTC2|1" and call=="face")
    assert(acks[1][4]=="9")
    a.p=dest; a.cover=1; tick("",1.5); assertRead(1)
    a.cover=2; tick("",1.5); assertRead(1)
    tick("",1.5); assertRead(1,2)
    pts[40].progress=.8; tick("",16); assert(#outcomes==1 and tonumber(outcomes[1][7])<0)
    setup(3); point(4); found=p(3); wall={id=66,bp="rough_m_01",p=p(2),h=p(1)}
    tick(""); assert(#requests==0); tick("",1.5); assert(searches==1)
    setup(0); point(4)
    for j=2,7 do own[j]=unit(j,a.bp,0) end
    tick(""); assert(searches==2); tick("",1.5); assert(searches==4)
    ''')


def test_cover_grade_and_finite_wall(lua):
    lua('''
    setup(3); point(4); found=p(2)
    enemy("grenadier_squad_mp",22); a.hit=true
    -- The actual 60285 fence is directional but tp_light. A rejected native
    -- result must not open the construction mask either.
    wall={id=60285,bp="fieldfence_01",p=p(3),h=p(1)}
    tick(""); tick("",1.5); assert(searches==1 and #requests==0)
    wall.bp="rough_m_01"; wall.h=p(0,1) -- parallel to the incoming ray
    tick("",1.5); assert(#requests==0)
    wall.h=p(1); wall.p=p(3,2.2) -- beyond the end of the segment
    tick("",3); assert(#requests==0)
    wall.p=p(3,1.8); tick("",3); assertRead(1)
    a.p=dest; a.cover=2; tick("",1.5); tick(""); assertRead(1)
    a.moving=true; tick("",1.5); a.moving=false
    tick("",1.5); assertRead(1)
    a.p=p(3.2); tick("",1.5); assertRead(1)
    a.p=dest; tick("",1.5); assertRead(1)
    tick("",1.5); assertRead(1,2)
    ''')


def test_cover_unconfirmed_and_lost_wall(lua):
    lua('''
    for _,lost in ipairs({true,false}) do
        setup(3); point(4); found=p(2)
        enemy("grenadier_squad_mp",22); a.hit=true
        wall={id=66,bp="rough_m_01",p=p(3),h=p(1)}
        Entity_IsValid=function(id) return not lost end
        tick(""); assertRead(1)
        a.p=dest; a.cover=lost and 2 or 1
        tick("",12); assertRead(1,5)
        assert(string.find(table.concat(logs),"TTC2_COVER",1,true))
    end
    ''')


@pytest.mark.parametrize("action",[3,5])
def test_capture_precedes_cover_and_recrew_even_between_base_orders(lua,action):
    lua('''
    local k=...
    setup(k); point(4); pts[40].progress=.25
    if k==3 then
        found=p(2); wall={id=66,bp="rough_m_01",p=p(3),h=p(1)}
        enemy("grenadier_squad_mp",22); a.hit=true
    else
        weapons={{id=80,bp="team_weapon",p=p(7),sync=true}}
    end
    local cap="CAP|1|40;"
    assert(tick(cap)==cap and #requests==0)
    branch.dispatched({"CAP","1","40"},true)
    a.moving=true; tick("",1.5); assert(#requests==0)
    a.moving=false; a.active=SQUADSTATEID_Capture
    tick("",51); assert(#requests==0)
    a.active=SQUADSTATEID_Idle
    Squad_IsCapturingStrategicPoint=function() return true end
    tick("",1.5); assert(#requests==0)
    Squad_IsCapturingStrategicPoint=function() return false end
    assert(tick("",1.5)=="TTC2|1"); assertRead(1)
    assert(tick(cap,1.5)==cap); assertRead(1,5)
    assert(#acks==1 and not string.find(table.concat(logs),"TTC2_LOCK",1,true))
    assert(string.find(table.concat(logs),"capture_priority",1,true))
    ''',action)


def test_cover_fire_range_and_stalled_readback(lua):
    lua('''
    setup(3); point(4); found=p(2); wall={id=66,bp="rough_m_01",p=p(3),h=p(1)}
    tick(""); assert(#requests==0) -- no foe, even at a point
    enemy("grenadier_squad_mp",22); tick("",3); assert(#requests==0)
    b.p.x=40; a.hit=true; tick("",3); assert(#requests==0)
    b.p.x=22; a.hit=false; a.e.canFire=true
    tick("",3); assertRead(1)
    a.p=dest; a.cover=1
    for i=1,4 do tick("",1.5); assertRead(1) end
    assert(tick("AMOVE|1|20|0",1.5)=="AMOVE|1|20|0"); assertRead(1,5)
    assert(string.find(table.concat(logs),"cover_stalled",1,true))
    a.p=p(0); tick("",3); assertRead(1,5,1)
    foes={}
    assert(tick("AMOVE|1|20|0",1.5)=="AMOVE|1|20|0"); assertRead(1,5,1,5)
    ''')


def test_sandbag_no_legal_wall_and_cached_retry(lua):
    lua('''
    -- Probe 185342 logged the squad and flag, but not the shifted FindCover result.
    setup(4); point(65.22,-118.96); home=p(157.5,-103.5)
    a.p=p(61.83,-129.67); t=128.875
    found=p(62,-130)
    local checks=0
    Player_CanConstructOnPosition=function()
        checks=checks+1
        return t>=130.375
    end
    tick("")
    assert(checks==3 and #requests==0)
    assert(tick("",1.5)=="TTC2|1" and call=="bag" and searches==1)
    assert(tonumber(requests[1][4])==17)
    assertRead(1)
    ''')


def test_sandbag_empty_search_ownership_and_alternate_site(lua):
    lua('''
    setup(4); point(8); pts[40].owner=2; tick(""); assertRead()
    pts[40].owner=1; pts[40].progress=.98; tick("",3); assertRead()
    pts[40].progress=1; wall={id=60285,bp="fieldfence_01",p=p(3),h=p(1)}
    tick("",3); assertRead()
    wall=nil
    local find=Squad_FindCover
    Squad_FindCover=function() return nil end
    tick("",3); assertRead()
    Squad_FindCover=find
    Player_CanConstructOnPosition=function(pl,g,bp,site) return site.z~=0 end
    tick("",3); assertRead(1)
    assert(call=="bag" and left.z==2 and right.z==2 and right.x-left.x==8)
    pts[40].owner=2; tick("",1.5); assertRead(1,5)
    ''')


@pytest.mark.parametrize("side",sp.SIDES)
def test_early_oriented_sandbag(lua,side):
    lua('''
    local faction=...
    setup(4,faction); point(4)
    if side=="german" then a.bp="pioneer_squad_mp" end
    t=34.999; tick(""); assert(#requests==0)
    t=35; assert(tick("")=="TTC2|1"); assertRead(1)
    if side=="soviet" then assert(call=="bag" and right.x-left.x==8 and left.z==right.z)
    else assert(call=="fence" and math.abs(right.z-left.z)==8 and left.x==right.x) end
    mine={{id=77,bp=side=="soviet" and "sand_bag_soviet__construction__mp" or "german_sandbag_fence__construction__",p=p(2)}}
    tick("",1.5); mine={}
    products={{id=78,bp=side=="soviet" and "sand_bag_soviet_mp" or "german_sandbag_fence",p=p(2),h=p(1)}}
    tick("",18); assertRead(1,4); assert(call=="face" and dest.x<2)
    a.p=dest; a.cover=2; tick("",1.5); tick("",1.5); assertRead(1,4,2)
    setup(4); point(3); a.cover=2; tick(""); assert(#requests==0)
    a.cover=0; a.hit=true; tick(""); assert(#requests==0)
    ''',side)


def test_site_and_weapon_cooldowns_follow_targets_even_on_keep(lua):
    lua('''
    setup(0); point(4)
    own[3]=unit(3,a.bp,1)
    weapons={{id=80,bp="team_weapon",p=p(5),sync=true}}
    local function proposals(k)
        local n=0
        for _,r in ipairs(requests) do
            if math.floor(tonumber(r[4])/2^k)%2==1 then n=n+1 end
        end
        return n
    end
    tick("")
    assert(proposals(4)==1 and proposals(5)==1)
    assert(string.find(logs[1],"sandPoint=40",1,true) and string.find(logs[2],"weaponId=80",1,true))
    assert(requests[1][4]=="17" and requests[2][4]=="33")
    -- The same targets stay throttled across squad changes and skipped ticks.
    own[1]=nil
    for j=1,7 do tick("",1.5) end
    assert(proposals(4)==1 and proposals(5)==1)
    tick("",1.5); assert(proposals(4)==1 and proposals(5)==2)
    tick("",3); assert(proposals(4)==2 and proposals(5)==2)
    assert(#acks==0 and call==nil)
    -- A different weapon and a distant site are not starved.
    weapons[2]={id=81,bp="team_weapon",p=p(8),sync=true}
    tick("",1.5); assert(proposals(5)==3 and string.find(logs[#logs],"weaponId=81",1,true))
    pts[41]={id=41,p=p(3),progress=1,owner=1,strategic=true}
    pts[40]=nil; tick("",1.5); assert(proposals(4)==2) -- overlapping site
    -- The builder is 13 m from the old site but every footprint is inside 12 m.
    own[3].p=p(-10); pts[41].p=p(-9)
    tick("",1.5); assert(proposals(4)==2)
    own[3].p=p(40); pts[41].p=p(44)
    tick("",1.5); assert(proposals(4)==3)
    ''')


def test_recrew_visible_safe_and_exact_weapon(lua):
    lua('''
    setup(5)
    local w={id=80,bp="team_weapon",p=p(12),sync=true,hidden=true}
    weapons={w}; tick(""); assert(#requests==0)
    w.hidden=false; w.illegal=true; tick(""); assert(#requests==0)
    w.illegal=false; enemy("grenadier_squad_mp",41); tick(""); assert(#requests==0)
    foes={}; tick(""); assert(call=="recrew"); assertRead(1)
    weapons={}; tick("",1.5); assertRead(1)
    team(); tick("",1.5); assertRead(1)
    c.e=w; tick("",1.5); assertRead(1,2)
    ''')


def test_recrew_changed_squad_id_never_fabricates_death_or_hp_reward(lua):
    lua('''
    for _,splitDonor in ipairs({true,false}) do
        setup(5)
        local w={id=80,bp="team_weapon",p=p(7),sync=true}
        weapons={w}; tick(""); assertRead(1)
        weapons={}; team(); c.e=w
        if splitDonor then a.n=3; a.hp=.45 else own[1]=nil end
        tick("",1.5); assertRead(1,2)
        tick("",20)
        local outcome=outcomes[1]
        if splitDonor then
            assert(outcome[5]=="1" and tonumber(outcome[6])==.9)
        else
            assert(outcome[5]=="-1")
        end
    end
    ''')


def test_field_repair_and_interruption(lua):
    lua('''
    setup(6); tank(); tick(""); assert(#requests==0)
    local eng=unit(3,"combat_engineer_squad_mp",-25,4)
    own[3]=eng; eng.hit=true; tick(""); assert(#requests==0)
    eng.hit=false; tick(""); assertRead(1); assert(call=="move" and dest.x<=-26 and dest.x>=-34)
    a.p=dest; eng.p=dest
    local lines=tick("MOVE|1|-100|0;AMOVE|3|10|15",4.5)
    assert(lines==";" and call=="repair"); assertRead(1)
    a.hp=.75; tick("",4.5); assertRead(1)
    a.hp=.91; tick("",6); assertRead(1,2)
    setup(6); tank(); own[3]=eng
    tick(""); eng.hit=true; tick("",1.5); assertRead(1,5)
    setup(6); tank(); a.hp=.21; eng.hit=false; own[3]=eng; tick(""); assertRead()
    ''')


def test_builder_and_urgent_construction_keep_priority(lua):
    lua('''
    setup(5); a.bp="combat_engineer_squad_mp"
    weapons={{id=80,bp="team_weapon",p=p(7),sync=true}}
    a.active=SQUADSTATEID_Construction; tick(""); assert(#requests==0)
    a.active=SQUADSTATEID_Idle
    assert(tick("BUILD|1|2;")=="BUILD|1|2;" and #requests==0)
    tick(""); assertRead(1)
    assert(tick("BUILD|1|3;",1.5)=="BUILD|1|3;"); assertRead(1,5)
    setup(6); tank()
    local eng=unit(3,"combat_engineer_squad_mp",-25,4)
    own[3]=eng; eng.active=SQUADSTATEID_Construction
    tick(""); assert(#requests==0)
    eng.active=SQUADSTATEID_Idle
    assert(tick("BUILD|3|3;")=="BUILD|3|3;" and #requests==0)
    tick(""); assertRead(1)
    assert(tick("BUILD|3|4;",1.5)=="BUILD|3|4;"); assertRead(1,5)
    assert(not string.find(table.concat(logs),"blocked=BUILD",1,true))
    ''')


def test_merge_and_paired_readback(lua):
    lua('''
    setup(7); team()
    c.illegal=true; tick(""); assertRead()
    c.illegal=false; a.n=4; tick(""); assertRead()
    a.n=6; c.owner=2; tick(""); assertRead()
    c.owner=1; tick(""); assertRead(1); assert(call=="merge")
    c.n=6; tick("",1.5); assertRead(1)
    a.n=4; tick("",1.5); assertRead(1,2)
    setup(7,"german"); team(); tick(""); assertRead()
    ''')


def test_serialization_policy_and_illegal_mask(tmp_path):
    path=tmp_path/ppo.NAME
    ppo.initialize(path,0)
    assert path.read_bytes()[:4]==b"TTC2" and path.stat().st_size==5668
    gen,w = ppo.load(path,0)
    assert gen==0 and not w[0].any() and np.count_nonzero(w)==7
    np.testing.assert_allclose(w[1:8,-1],ppo.PRIOR)
    with pytest.raises(ValueError):
        ppo.load(path,1)
    x = np.ones((4,ppo.DIM))
    masks = np.array([1,255,3,161])
    p,_ = ppo.policy(w,x,masks)
    assert not p.argmax(axis=1).any()
    assert p[1,0]==pytest.approx(1/(1+np.exp(ppo.PRIOR).sum()))
    assert p[2,0]==pytest.approx(1/(1+np.exp(ppo.PRIOR[0])))
    w[7,-1]=100
    p,_ = ppo.policy(w,x,masks)
    assert np.array_equal(p.argmax(axis=1),[0,7,0,7]) and not p[2,7]
    for bad in (0,2,257,-1):
        with pytest.raises(ValueError):
            ppo.policy(w,x,np.full(4,bad))
    with pytest.raises(FileExistsError):
        ppo.initialize(path,0)
    raw = path.read_bytes()
    for bad in (raw[:-1],b"TTC1"+raw[4:],raw+b"a",raw[:-4]+b"\0\0\xc0\x7f"):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            ppo.load(path,0)


def test_zero_click_or_construction_reward():
    r=np.zeros(8,ppo.ROW)
    r["action"]=np.arange(8)
    r["status"]=[0,1,2,3,4,5,2,1]
    r["hp0"]=r["hp1"]=.75
    r["alive"]=1
    r["end_sec"]=20
    assert not ppo.delayed(r,0,0,0,0).any()
    r["hp1"][0]=.5
    r["alive"][1]=0
    r["progress"][2]=.75
    r["hp1"][6]=.9
    r["alive"][7]=-1
    r["hp1"][7]=0
    y=ppo.delayed(r,0,0,0,0)
    assert y[1]<y[0]<0<y[2] and y[6]>0 and y[7]==0
    r["status"]=2
    r["action"]=4
    np.testing.assert_array_equal(y,ppo.delayed(r,0,0,0,0))
    assert np.all(ppo.delayed(r,1,300,0,.2)>ppo.delayed(r,-1,0,300,-.2))


def test_family_balanced_clipped_update(tmp_path):
    w=np.zeros((9,ppo.DIM))
    r=np.zeros(80,ppo.ROW)
    r["x"][:,-1]=1
    r["mask"][:76]=3
    r["mask"][76:]=129
    r["sec"]=np.arange(80)*1.5
    r["action"][1:76:2]=1
    r["action"][77::2]=7
    r["logp"]=-np.log(2)
    e=ppo.Episode(0,True,1.,r,np.where(r["action"]>0,1.,-.5))
    mass=ppo.family_weights([e])
    assert mass[:76].sum()==pytest.approx(.5) and mass[76:].sum()==pytest.approx(.5)
    new,stats=ppo.update(w,0,[e],lr=.08,epochs=6)
    assert 0<stats["kl"]<=.02 and not w.any()
    assert new[1,-1]>new[0,-1] and new[7,-1]>new[0,-1] and not new[2:7].any()
    assert new[8,-8]!=0 and new[8,-2]!=0 and not new[8,-1]
    with pytest.raises(ValueError):
        ppo.update(w,1,[e])
    r["logp"][0]=0
    with pytest.raises(ValueError):
        ppo.update(w,0,[e])


def binary_episode(w,k,generation=0,n=8,sign=0,temp=1.,rich=False):
    r=np.zeros(n,ppo.ROW)
    r["sid"]=np.arange(n)+1
    r["mask"]=1+(1<<k)
    r["action"][::2]=k
    if rich:
        r["x"][:,:108]=np.random.default_rng(k).uniform(.2,1.,(n,108))
    r["x"][:,ppo.DIM-9+k]=1.
    r["x"][:,-1]=1.
    _,lp=ppo.policy(w,r["x"],r["mask"],temp)
    r["logp"]=lp[np.arange(n),r["action"]]
    return ppo.Episode(generation,True,temp,r,np.where(r["action"]==k,1.,-1.),sign)


def test_all_seven_heads_independent_with_different_exposures_and_kl(tmp_path):
    w=ppo.initial_weights()
    eps=[binary_episode(w,k,n=(200 if k==2 else 4),temp=.8,rich=k==2) for k in range(1,8)]
    eps[1].returns *= -1000  # make gradients, normalization and line searches very different
    full,stats=ppo.update(w,0,eps,epochs=7,lr=.025,kl_limit=.007)
    assert not full[0].any() and not w[0].any() and stats["kl"]<=.007
    for k,e in enumerate(eps,1):
        isolated,s=ppo.update(w,0,[e],epochs=7,lr=.025,kl_limit=.007)
        np.testing.assert_array_equal(isolated[k],full[k])
        np.testing.assert_array_equal(np.delete(isolated[:8],k,0),np.delete(w[:8],k,0))
        assert isolated[8,ppo.DIM-9+k]==full[8,ppo.DIM-9+k]
        detail=stats["by_family"][ppo.ACTIONS[k]]
        assert detail==s["by_family"][ppo.ACTIONS[k]]
        x,m=e.rows["x"].astype(float),e.rows["mask"]
        prob,lp=ppo.policy(w,x,m,e.temp)
        new,new_lp=ppo.policy(full,x,m,e.temp)
        kl=np.mean(np.sum(prob*(lp-new_lp),axis=1))
        assert 0<kl<=.007 and kl==pytest.approx(detail["kl"],abs=1e-12)
        np.testing.assert_allclose(new[:,k],1/(1+np.exp(-x@full[k]/e.temp)))
    assert full[2,-1]<w[2,-1] and full[7,-1]>w[7,-1]
    path=tmp_path/ppo.NAME
    ppo.save(path,0,1,full)
    np.testing.assert_array_equal(ppo.load(path,0)[1][0],np.zeros(ppo.DIM))
    # The value slots are independent even on the next generation.
    other=full.copy()
    other[8,-7]=-100.
    ep=binary_episode(full,5,1)
    np.testing.assert_array_equal(ppo.update(full,1,[ep])[0][5],ppo.update(other,1,[ep])[0][5])


def test_sparse_consistent_gain_can_cross_threshold_without_forcing_other_heads():
    w=ppo.initial_weights()
    for i in range(8):
        episodes=[binary_episode(w,k,i,n=2) for k in range(1,8)]
        w,stats=ppo.update(w,i,episodes)
        assert not w[0].any() and stats["kl"]<=.02
        if i==3:
            assert all(stats["by_family"][ppo.ACTIONS[k]]["greedy_after"]==2 for k in (1,3,4,5,6,7))
    assert all(d["greedy_after"]==2 for d in stats["by_family"].values())


@pytest.mark.parametrize("temp,lr,epochs",[(1.,.002,4),(.4,.08,12),(2.,.1,1)])
def test_single_lucky_batch_cannot_switch_dense_heads(temp,lr,epochs):
    w=ppo.initial_weights()
    episodes=[]
    for game in range(8):
        sign=1 if game<7 else -1
        rows=np.concatenate([binary_episode(w,k,n=4,temp=temp,rich=True).rows for k in range(1,8)])
        # Deliberately correlate ACT with winning in every family.
        if sign<0:
            rows["action"]=0
            rows["logp"]=ppo.policy(w,rows["x"],rows["mask"],temp)[1][:,0]
        episodes.append(ppo.Episode(0,True,temp,rows,np.full(len(rows),3.*sign),sign))
    new,stats=ppo.update(w,0,episodes,lr=lr,epochs=epochs)
    for k,name in enumerate(ppo.ACTIONS[1:],1):
        detail=stats["by_family"][name]
        assert detail["greedy_after"]==0 and detail["max_abs_logit_step"]<=ppo.MAX_LOGIT_STEP
        # Includes the worst possible unseen alignment of hidden features.
        assert 0<np.abs(new[k]-w[k]).sum()<=ppo.MAX_LOGIT_STEP
        assert detail["delta_bound"]==pytest.approx(np.abs(new[k]-w[k]).sum())


def test_legacy_and_multi_candidate_trajectories_are_never_binary_ppo(tmp_path):
    w=ppo.initial_weights()
    e=binary_episode(w,1)
    e.rows["mask"][0]=7
    with pytest.raises(ValueError,match="exactly one"):
        ppo.update(w,0,[e])
    w[0,-1]=1.
    with pytest.raises(ValueError,match="zero KEEP"):
        ppo.update(w,0,[binary_episode(w,1)])
    with pytest.raises(ValueError):
        ppo.save(tmp_path/ppo.NAME,0,1,w)


def test_lost_point_no_positive_evade_even_when_better_than_critic():
    w=ppo.initial_weights()
    e=binary_episode(w,2,sign=-1)
    r=e.rows
    r["margin"]=-100
    r["end_sec"]=20
    r["alive"]=1
    r["hp0"]=r["hp1"]=.75
    r["progress"]=-1.
    r["alive"][1::2]=0
    e.returns=ppo.delayed(r,-1,0.,100.,0.)
    # The previous formula with identical team return, V=0 and other
    # windows ending in death: the lost-point survivor used to flip positive.
    assert (-.875-.24)-.75*(-.875-.85)>0
    assert e.returns[0]==pytest.approx(-2.7) and e.returns[1]==pytest.approx(-2.8)
    r["hp1"][::2]=1.
    np.testing.assert_array_equal(ppo.delayed(r,-1,0.,100.,0.),e.returns)
    w[8,-7]=-2.75
    raw,_=ppo.actor_advantages(e.returns,ppo.family_weights([e]),w[8,-7],1)
    assert raw[0]>0>raw[1]
    after,stats=ppo.update(w,0,[e])
    detail=stats["by_family"]["EVADE_THREAT"]
    assert detail["losing_acts"]==4 and detail["positive_losing_acts"]==0
    assert detail["vetoed_act"]==detail["vetoed_keep"]==4
    assert detail["act_advantage"]==detail["keep_advantage"]==0.
    np.testing.assert_array_equal(after[2],w[2])
    w[8,-7]=0.
    assert ppo.update(w,0,[e])[0][2,-1]<w[2,-1]
    # Even maximally favourable valid shaping cannot reverse a loss.
    r["margin"]=-500
    r["hold"]=-.45
    r["progress"]=1.
    assert np.all(ppo.delayed(r,-1,0.,1.,.45)<0)


def test_evade_cone_range_repeat_and_visible_point_credit(lua):
    lua('''
    setup(2); enemy("mg42_heavy_machine_gun_squad_mp",36,"mg42_hmg_mp")
    tick(""); assert(#requests==0 and branch.view.own[1].arc)
    a.hit=true; tick("",1.5); assert(#requests==1)
    setup(2); enemy("pioneer_squad_mp",10); point(3)
    tick("CAP|1|40"); assertRead(1)
    a.p=dest; tick("",1.5); assertRead(1,2)
    assert(math.abs(a.p.x-pts[40].p.x)>10)
    pts[40].progress=.2; tick("",9)
    a.p=p(0); tick("",1.5); assert(#requests==1)
    a.p=dest; tick("",9)
    assert(tonumber(outcomes[1][7])==-.8)
    a.p=p(0); tick("",1.5); assert(#requests==2)
    ''')


def historical_frame(pinned=0):
    # PID 11488, 1930.4 s, original M1128 had only ATK (16). V2-only flags are synthetic.
    frame=(ROOT/"hook/tactical_v2/m1128.txt").read_text("utf8")
    for sid in re.findall(r"^S\|(\d+)\|",frame,re.M):
        pin=pinned if sid=="50009" else 0
        frame+=f"V|{sid}|0|{pin}|0|0|0|0|0|0|0\n"
    return frame


def native_env(tmp_path,source,side,sample,backbone="champion"):
    env={k:v for k,v in os.environ.items() if not k.startswith(("COH2_","PROMOTER_"))}
    env.update(COH2_GYM_MODEL_PATH=str(ppo.backbone(side,backbone).path),COH2_GYM_FACTION=sp.SIDES[side],
               COH2_GYM_DIFF="3",COH2_GYM_EXPLORE="0",COH2_GYM_TRAJ_DIR=str(tmp_path),
               COH2_GYM_MAP_IDX="7",COH2_TACTICAL_TEMP="1",COH2_TACTICAL_SAMPLE=str(int(sample)))
    env["COH2_TACTICAL_"+sp.SIDES[side].upper()]=str(source)
    return env


def native(tmp_path,source,payload,side=0,sample=False,backbone="champion"):
    return subprocess.run([BUILD/"Release/ttc2_test.exe"],cwd=tmp_path,
                          env=native_env(tmp_path,source,side,sample,backbone),input=payload,
                          capture_output=True,text=True,check=True).stdout


@pytest.mark.parametrize("missing",["HQ","POINTS"])
def test_init_rejects_empty_world_before_policy(tmp_path,missing):
    path=tmp_path/"opening.scar"
    scar.build_gym_scar(path,"soviet",3)
    vm=LuaRuntime()
    vm.execute("function Scar_AddInit() end\n"+path.read_text("utf8")+"\n"+
               (ROOT/"hook/tactical_v2/test_world.lua").read_text("utf8"))
    vm.execute('''
    local missing=...
    setup(0)
    function World_GetPlayerCount() return 2 end
    World_GetPlayerAt=identity
    function Player_GetRaceName(i) return i==1 and "soviet" or "german" end
    function Player_GetTeam(i) return i-1 end
    function Player_GetStartingPosition() return p(102,3) end
    if missing=="POINTS" then mine={{id=40254,bp="hq_mp",p=home}} end
    function World_GetStrategyPoints(g) end
    local ok,err=pcall(Gym_Init)
    assert(not ok and string.find(err,"FATAL_TTC2_"..missing,1,true),tostring(err))
    ''',missing)


@pytest.mark.parametrize("side",sp.SIDES)
def test_p4_fog_and_dispatch_survive_optional_member_failures(tmp_path,side):
    folder=ROOT/"hook/tactical_v2"
    scene=(folder/"test_duel.lua").read_text("utf8").split("\nGym_Init()")[0]+'''
    t=100
    local s=roster[1]
    s.supp,s.cover,s.hit=.67,2,true
    foes={unit(52001,GYM_UNITS[other][1],80),unit(52002,GYM_UNITS[other][1],50),
          unit(52003,GYM_UNITS[other][1],90)}
    foes[1].supp=.34
    foes[2].hidden=true
    foes[3].p.hidden=true
    local first,second
    function Gym_Step(raw)
        if first then second=raw; return "" end
        first=raw
        return "ATK|50001|52001|80|0;CAP|50001|12500;MOVE|50001|-12|3;"
    end
    function Gym_Tactical() error("no proposal permitted") end
    function Squad_EntityAt() error("optional member unavailable") end
    Gym_Init()
    pts[12495].owner,pts[12495].p.hidden=2,true -- hidden fuel
    pts[10006].owner,pts[10006].p.hidden=2,true -- public victory point
    Gym_TickSafe()
    assert(caps==1 and call=="move" and dest.x==-12 and dest.z==3,table.concat(logs," "))
    t=t+1.5; Gym_TickSafe()
    assert(not string.find(table.concat(logs," ")," ERR:",1,true),table.concat(logs," "))
    return first,second
    '''
    def run(p4):
        path=tmp_path/"fog.scar"
        builder=rt.smoke_gym if p4 else scar
        options=dict(tactical_branch=True,tactical_r3=True) if p4 else {}
        builder.build_gym_scar(path,side,3,german_1v1=side=="german",**options)
        vm=LuaRuntime(unpack_returned_tuples=True)
        vm.execute("function Scar_AddInit() end\n"+path.read_text("utf8")+"\n"+
                   (folder/"test_world.lua").read_text("utf8"))
        return vm.execute(scene,side,p4)
    reference,actual=run(True),run(False)
    for ref,raw in zip(reference,actual,strict=True):
        assert ref=="\n".join(l for l in raw.splitlines() if l[0] in "HXBPSE")
        assert "V|50001|0|0|0|-1|" in raw
        assert "Q|12495|" not in raw and "Q|10006|" not in raw
        assert re.findall(r"^E\|(\d+)\|",ref,re.M)==["52001"]
        assert re.search(r"^P\|1\|-1\|.*\|12495\|0$",ref,re.M)
        assert re.search(r"^P\|3\|1\|.*\|10006\|0$",ref,re.M)
        assert "|0.67|0|1|1|" in ref and "|0.34" in ref
    assert actual[1].splitlines()[0].endswith("|3|0")


@pytest.mark.parametrize("side",range(2))
@pytest.mark.parametrize("variant,sample",[("tactical_v2",False),("realtime_tactical_v2",False),
                                           ("tactical_v2",True)])
def test_generated_duel_through_release_and_v4(tmp_path,side,variant,sample):
    """Run the generated SCAR and the actual frozen policy in a synchronous loop."""
    faction = sp.SIDES[side]
    src = tmp_path/ppo.NAME
    ppo.initialize(src,side)
    env = native_env(tmp_path,src,side,sample)
    env["COH2_GYM_MAP_IDX"] = "4"
    log = tmp_path/"native.log"
    folder = ROOT/"hook/tactical_v2"
    path = tmp_path/"duel.scar"
    frames,orders,ends = [],[],[]

    def duel(legacy,step,tactic,finish):
        builder = rt.smoke_gym if legacy else scar
        flags = dict(tactical_branch=True,tactical_r3=True) if legacy else {}
        builder.build_gym_scar(path,faction,3,german_1v1=bool(side),**flags)
        vm = LuaRuntime()
        vm.execute("function Scar_AddInit() end\n"+path.read_text("utf8")+"\n"+
                   (folder/"test_world.lua").read_text("utf8"))
        g = vm.globals()
        g.Gym_Step,g.Gym_Tactical,g.Gym_End = step,tactic,finish
        return vm.execute((folder/"test_duel.lua").read_text("utf8"),faction,legacy)

    exe = ROOT/"hook/build"/variant/"Release/ttc2_test.exe"
    with log.open("wb") as err, subprocess.Popen([exe,"--wire"],cwd=tmp_path,env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True) as proc:
        def request(msg):
            proc.stdin.write(msg+"\n")
            proc.stdin.flush()
            response = proc.stdout.readline()
            assert response,log.read_text("utf8")
            return response.rstrip("\n")

        def step(frame):
            frames.append(frame)
            orders.append(request(frame+"\n"))
            return orders[-1]

        def tactic(msg):
            assert msg.startswith(f"{side}|")
            return request(msg[2:])

        def finish(payload):
            ends.append(payload)
            return request("END|"+payload)

        lua_log = duel(False,step,tactic,finish)
        proc.stdin.close()
        assert proc.wait(timeout=10)==0,log.read_text("utf8")

    assert len(frames)==57 and len(ends)==1
    assert orders[0]==f"PROD|40254|{1-side};CAP|50001|12500;"
    assert orders[1]==("PROD|40254|0;" if not side else "BUILD|50001|1;")
    assert "BUILD|" in "".join(orders)
    # Replay identical orders through the actual P4 R3 SCAR. Check every base row,
    # including the queue masks, producer IDs and cumulative completion counts.
    base,base_ends=[],[]
    def replay(frame):
        base.append(frame)
        return orders[len(base)-1]
    ids = iter(range(1,10000))
    def p4_keep(msg):
        assert msg.startswith(f"{side}|D|")
        return f"{next(ids)}|0|0"
    duel(True,replay,p4_keep,base_ends.append)
    if not sample:
        assert ends==base_ends
    for i,(raw,reference) in enumerate(zip(frames,base,strict=True)):
        # Sampled alternatives in the final scenes change dispatch counters.
        if not sample or i<40:
            assert "\n".join(s for s in raw.splitlines() if s[0] in "HXBPSE")==reference
        assert raw.count("\nP|")==raw.count("\nQ|")==19
        assert raw.count("\nS|")==raw.count("\nV|")>0
        fields=raw.splitlines()[0].split("|")
        assert int(fields[17])&1 and fields[19]=="40254"
    assert any("\nB|" in f for f in frames) and len(frames[39])>1024
    v4,=tmp_path.glob("*.traj")
    row,_=sp.read_v4(v4,side,ppo.backbone(side,"champion").gen,3)
    content=lua_log+"\n"+log.read_text("utf8")
    assert "TTC2_POINT_META point=10006 kind=3 " in lua_log
    ppo.verify_observations(content,row)
    samples=[line for line in content.splitlines() if line.startswith("GYM_STEP #")]
    assert len(samples)==30
    for line,raw in zip(samples,frames[:30],strict=True):
        fields=raw.splitlines()[0].split("|")
        assert f" bDone=0x{int(fields[17]):x} " in line
        assert f" hq={fields[19]} bldg={fields[37]} units={fields[38]} " in line
    assert int(frames[29].split("|")[38])>0
    assert row["mac"]==len(frames) and row["mic"]>0 and row["pt"]>0 and row["points"]==19
    assert row["buildings"]>=2 and row["units"]>=10 and row["mt"]>=2
    assert row["cmd_ok"]>0 and row["cmd_fail"]==0, [s for s in lua_log.splitlines() if "TTC2_CMD_FAIL" in s]
    assert "GYM_STEP #30 " in content and "FATAL_" not in content
    trace,=tmp_path.glob("*.ttraj")
    pid=int(re.search(r"_p(\d+)_",trace.name)[1])
    episode=ppo.consume(trace,src,side,row,pid,sample,1.)
    families=row["tactical"]["opportunities"][1:]
    if sample:
        assert any(row["tactical"]["choices"][1:])
        _,stats=ppo.update(ppo.load(src,side)[1],0,[episode])
        assert stats["families"]==families and 0<stats["kl"]<=.02
    else:
        assert all(families[:6]) and bool(families[6])==(side==0),families
    for bad in (content.replace("pts=19(","pts=0("),content.replace("bDone=0x1 ","bDone=0x0 "),
                content.replace("UNIT_SEEN ","MISSING "),content.replace("GYM_STEP #30 ","MISSING ")):
        with pytest.raises(ValueError):
            ppo.verify_observations(bad,row)


def test_empty_map_not_published_or_auto_selected(tmp_path,monkeypatch):
    monkeypatch.setattr(ppo,"RUNS",tmp_path)
    rd=tmp_path/"bad_batch/round_00001"
    job=rd/"soviet/game_000"
    job.mkdir(parents=True)
    actor=rd/"soviet"/ppo.NAME
    ppo.initialize(actor,0)
    (rd/"complete.json").write_text(json.dumps({"soviet":{"sha256":sp.digest(actor)}}),"utf8")
    bad=dict(mac=1,pt=0,buildings=0,units=0)
    (job/"verified.json").write_text(json.dumps(bad),"utf8")
    with pytest.raises(ValueError):
        ppo.verify_observations("Gym_Init OK fac=soviet pts=19 hq=(102.5,3.5)\n"
                                "GYM_STEP #1 t=2.9 pts=19(own=0 vp=0/3) bDone=0x1 bldr=50001",bad)
    with pytest.raises(FileNotFoundError):
        ppo.latest("soviet")
    assert actor.is_file()


@pytest.mark.parametrize("pinned",[0,1])
def test_native_real_m1128_retained(tmp_path,pinned):
    src=tmp_path/ppo.NAME
    ppo.initialize(src,0)
    out=native(tmp_path,src,historical_frame(pinned)+"\n")
    m=int(re.search(r"mask 50009 (\d+)",out)[1])
    assert m==1040  # Preserve RET and ATK. A V flag may not force the head.
    below=historical_frame(pinned).replace("|0.67|0|1|","|0.64|0|1|")
    assert "mask 50009 16\n" in native(tmp_path,src,below+"\n")
    boundary=below.replace("|0.64|0|1|","|0.65|0|1|")
    assert "mask 50009 1040\n" in native(tmp_path,src,boundary+"\n")
    assert "RET|50009;" in out


@pytest.mark.parametrize("side",[0,1])
def test_isolated_actor_with_native_5b_argmax(tmp_path,side):
    src=tmp_path/ppo.NAME
    w=ppo.initial_weights()
    w[1:8,-1]=1
    ppo.save(src,side,1,w)
    dest=ppo.ablate(src,side,tmp_path/"private"/ppo.NAME,["SAFE_REVERSE"])
    # Two independent decisions with a new frame, hence the same squad is legal.
    def frame(k,t):
        feat="|".join(["0"]*41+[str(int(k==i)) for i in range(1,8)])
        return historical_frame().replace("1930.4",t)+f"\nD|50009|{1+2**k}|0|0.55|{feat}\n"
    out=native(tmp_path,dest,frame(5,"1930.4")+frame(1,"1931.9"),side,backbone="5b")
    assert re.search(r"^1\|0\|",out,re.M) and re.search(r"^2\|1\|",out,re.M)
    np.testing.assert_array_equal(ppo.load(src,side)[1],w)


@pytest.mark.parametrize("side",[0,1])
def test_native_ttr2_hidden_states_and_ppo_parity(tmp_path,side):
    src=tmp_path/ppo.NAME
    w=np.zeros((9,ppo.DIM))
    w[:8]=np.random.default_rng(7).normal(0,.02,(8,ppo.DIM))
    w[2,-1]=4
    # Read-only parity for historical actors with a nonzero KEEP row and
    # multiple alternatives. The new binary trainer never publishes one.
    src.write_bytes(ppo.MODEL.pack(ppo.MAGIC,side,3,ppo.DIM)+w.astype("<f4").tobytes())
    feat="|".join([str(i/48) for i in range(41)]+["1"]*6+["0"])
    d=f"D|50009|127|11168|0.55|{feat}\n"
    msg=historical_frame()+"\n"+d+"R|1|50009|1|50044\nA|50009|9|50044\nR|1|50009|2|50044\n"
    msg+=historical_frame().replace("1930.4","1951.4")+"\nW|1|50009|1|0.4|0.25|1951.4\nEND\n"
    out=native(tmp_path,src,msg,side)
    assert "1|2|" in out
    trace,=tmp_path.glob("*.ttraj")
    v4,=tmp_path.glob("*.traj")
    row,_=sp.read_v4(v4,side,ppo.backbone(side,"champion").gen,3)
    pid=int(re.search(r"_p(\d+)_",trace.name)[1])
    e=ppo.consume(trace,src,side,row,pid,False,1.)
    x=e.rows["x"][0]
    assert np.linalg.norm(x[:64])>0 and np.linalg.norm(x[64:108])>0
    assert row["tactical"]["effective"][2]==1 and row["map_idx"]==7
    assert e.rows["progress"][0]==pytest.approx(.25) and e.returns[0]>0
    with pytest.raises(ValueError):
        ppo.consume(trace,src,side,row,pid+1,False,1.)
    bad=bytearray(trace.read_bytes())
    bad[ppo.HEADER.size+ppo.ROW.fields["logp"][1]+3]^=255
    trace.write_bytes(bad)
    with pytest.raises(ValueError):
        ppo.consume(trace,src,side,row,pid,False,1.)


@pytest.mark.parametrize("action",range(1,8))
def test_scripted_probe_loop_and_log_verifier(action):
    lua=LuaRuntime()
    folder=ROOT/"hook/tactical_v2"
    lua.execute(scar.library()+"\n"+(folder/"test_world.lua").read_text("utf8"))
    _,script=probe.prepare('local enabled = requested.controller == "computer"',action)
    lua.execute(script)
    log=lua.execute((folder/"test_probe_world.lua").read_text("utf8"),action)
    assert "PROBE_ERROR" not in log and "status=2 " in log,log
    assert probe.verify(log,action)["sid"]==1


@pytest.mark.parametrize("action",range(1,8))
def test_probe_script_and_proof(tmp_path,action):
    path=tmp_path/"fixture.scar"
    rt.smoke_gym.build_gym_scar(path,"soviet",1)
    base=path.read_text("utf8").removesuffix(rt.smoke_gym.GYM_EXT_SCAR.read_text("utf8"))
    script="".join(probe.prepare(base,action))
    LuaRuntime().execute("assert(loadstring(...))",script)
    assert "TTC2_SCRIPT AI=false,false" in script and "pcall(Gym_Step," not in script
    key=f"side=soviet t=43.000 id=1 sid=42 act={action} "
    header=f"TTC2_SCRIPT AI=false,false\nTTC2_FIXTURE act={action} sid=42 scripted=1\n"
    if action==4:
        header+="TTC2_POINT id=7 x=65.22 z=-118.96 distance=59.02\n"
    extra=""
    if action in (3,4):
        extra=" target=7 before=0 x=2.00 z=0.00 source="+("rough_m_01" if action==3 else "bag")
    header+=f"TTC2_PICK {key}bp=unit mask={1+2**action} base=existing{extra}\n"
    header+=f"TTC2_READ {key}status=1 target=7 call=true\n"
    end=f"PROBE_DONE act={action} selected=1\n"
    with pytest.raises(ValueError):
        probe.verify(header+end,action)
    if action==1:
        header+=f"TTC2_LOCK {key}blocked=MOVE actor=42\n"
    elif action in (3,4):
        header+="TTC2_SENT t=43.000 sid=42 op=TTC2 target=7 sent=1\n"
        wall="7 bp=rough_m_01"
        if action==4:
            wall="101 bp=sand_bag_soviet_mp"
            header+=f"TTC2_READ {key.replace('43.', '61.')}status=4 target=7 old=99 product=101\n"
        for t in ("62.500","64.000"):
            sample=key.replace("43.000",t)
            header+=f"TTC2_COVER {sample}wall={wall} cover=2 distance=0.600 moving=0 protected=1 valid=1 x=2 z=0\n"
        key=sample
    elif action==6:
        header+=f"TTC2_REPAIR {key}helper=7 hp0=0.60 hq=90\n"
    evidence=["","gain=9 dot=0.95 front=1","arc=0 d0=14 d1=25","cover=2 samples=2 side=protected",
              "cover=2 samples=2 side=protected product=101","crew=42 weapon=7",
              "hp0=0.60 hp1=0.92 hq=90 helper=7","before=3 after=5 donor0=6 donor1=4"][action]
    log=header+f"TTC2_READ {key}status=2 target=7 "+evidence+"\n"+end
    assert probe.verify(log,action)["sid"]==42
    with pytest.raises(ValueError):
        probe.verify(log.replace("status=2","status=5"),action)
    if action in (3,4):
        for orig,bad in [("wall=","wall=9"),("moving=0","moving=1"),("valid=1","valid=0"),
                         ("cover=2","cover=1"),("protected=1","protected=0"),("distance=0.600","distance=3.000"),
                         ("62.500","64.000"),("sent=1","sent=0"),("before=0","before=2")]:
            with pytest.raises(ValueError):
                probe.verify(log.replace(orig,bad,1),action)
    if action==4:
        for orig,bad in [("old=99","old=101"),("product=101","product=1011"),("POINT id=7","POINT id=8"),
                         ("43.000","34.999")]:
            with pytest.raises(ValueError):
                probe.verify(log.replace(orig,bad),action)
        assert probe.verify(log.replace("43.000","35.000"),4)["sid"]==42


def test_native_vp_wait_contact_and_dispatch(tmp_path):
    src=tmp_path/ppo.NAME
    ppo.initialize(src,0)
    frame="\n".join(z for z in historical_frame().splitlines()
                    if z[0] in "HXB" or z.startswith(("P|3|1|-4","S|50009|","V|50009|")))+"\n"
    frame=frame.replace("17.4|41.1|0.55|5|7|0.67|0|1","-4.5|-8.0|1.00|7|7|0.00|0|0")
    second=frame.replace("1930.4","1931.9")
    third=frame.replace("1930.4","1933.4")+"E|50044|0|-1.0|-8.0|1.0|0|0|0|0|0.00\n"
    accepted=native(tmp_path,src,frame+"\nA|50009|1|11318\n"+second+"\n"+third+"\n")
    assert accepted.count("CAP|50009|11318;")==1
    assert accepted.count("mask 50009 ")==1 and "AMOVE|50009|" not in accepted
    for code in range(2,9):
        # Successful base receipts including builder RET cannot rewrite CAP history.
        extra=f"A|50009|{code}|0\n"
        out=native(tmp_path,src,frame+"\n"+extra+second+"\n"+third+"\n")
        assert out==accepted
    for ack in ("0","9"):
        replaced=native(tmp_path,src,frame+"\nA|50009|"+ack+"|0\n"+second+"\n")
        assert replaced.count("mask 50009 ")==2
    # Visible contact and Q updates do not interrupt the frozen VP wait.
    for distance in (24,6):
        msg=frame+"\nA|50009|1|11318\n"
        for i in range(1,15):
            msg+=frame.replace("1930.4",f"{1930.4+i*1.5:.1f}")
            msg+=f"E|50044|0|{distance-4.5}|-8.0|1.0|0|0|0|0|0.00\nQ|11318|{i/20}\n\n"
        result=native(tmp_path,ppo.CONTROL,msg)
        assert result.count("CAP|50009|11318;")==1
        assert "AMOVE|50009|" not in result
        assert result.count("mask 50009 ")==1


@pytest.mark.parametrize("side,pattern",keep_replay.CASES)
def test_all_keep_historical_orders(side,pattern):
    """Compare all V4 inputs, hidden states, masks, choices and command bytes."""
    files=sorted(ROOT.glob(pattern))
    if not files:
        pytest.skip("local historical trace archived")
    for trace in files:
        frames,recorded=keep_replay.observations(trace)
        ref=keep_replay.replay(BUILD/"Release/p4_reference.exe",side,frames,True)
        actual=keep_replay.replay(BUILD/"Release/ttc2_test.exe",side,list(map(keep_replay.extend,frames)))
        if trace.name in ("w00_p11488_e1.trace","w00_p74228_e1.trace","w00_p25244_e1.trace"):
            assert ref["commands"]==recorded
        keep_replay.verify(trace,ref,actual)


def test_rally_is_a_candidate_only_and_never_redirects_base_withdrawal(tmp_path):
    src=tmp_path/ppo.NAME
    ppo.initialize(src,0)
    frame=historical_frame()
    assert "MOVE|50046|157.5|-103.5;" in native(tmp_path,src,frame+"\n")
    frame=frame.replace("V|50046|0|0|0|0|0|0|0|0|0","V|50046|0|0|0|0|0|0|50053|72|-44")
    assert "MOVE|50046|157.5|-103.5;" in native(tmp_path,src,frame+"\n")
    def repeat(frame):
        return "".join(frame.replace("1930.4",str(1930.4+1.5*k))+"\n" for k in range(10))
    neutral=native(tmp_path,src,repeat(historical_frame()))
    assert native(tmp_path,src,repeat(frame))==neutral
    assert native(tmp_path,ppo.CONTROL,repeat(frame))==neutral


@pytest.mark.parametrize("side,expected",[(0,[5,6,7]),(1,[2,3,6])])
def test_recrewed_foreign_guns_have_real_team_roles(tmp_path,side,expected):
    faction=sp.SIDES[side]
    path=tmp_path/"foreign.scar"
    scar.build_gym_scar(path,faction,3,german_1v1=bool(side))
    vm=LuaRuntime()
    folder=ROOT/"hook/tactical_v2"
    vm.execute("function Scar_AddInit() end\n"+path.read_text("utf8")+"\n"+(folder/"test_world.lua").read_text("utf8"))
    scene=(folder/"test_duel.lua").read_text("utf8").split("\nGym_Init()")[0]
    frame=vm.execute(scene+'''
    roster,own={},{}
    for _,k in ipairs(sov and {2,3,6} or {5,6,7}) do recruit(GYM_UNITS[other][k]) end
    bank={200,0,0}
    local frame
    function Gym_Step(s) frame=s; return "" end
    Gym_Tactical=wire
    Gym_Init(); Gym_TickSafe(); return frame
    ''',faction,False)
    assert list(map(int,re.findall(r"^S\|\d+\|(\d+)\|",frame,re.M)))==expected
    header,*rest=frame.splitlines()
    fields=header.split("|")
    fields[24]="4" # allow the German grenadier upgrade
    fields[1]="1700.0"
    payload="\n".join(["|".join(fields),*rest])+"\n\n"
    out=native(tmp_path,ppo.CONTROL,payload,side)
    assert all(op not in out for op in ("SQUPG|","ABIL|","SNARE|"))
    if side:
        bad=payload.replace("S|50001|2|","S|50001|1|")
        assert "SQUPG|50001|1;" in native(tmp_path,ppo.CONTROL,bad,side)


def test_delayed_outcome_includes_keep_and_rejected(lua):
    lua('''
    setup(0); enemy("pioneer_squad_mp",10)
    tick(""); assert(#requests==1); assertRead()
    a.hp=.63; foes={}; tick("",21)
    assert(#outcomes==1 and outcomes[1][5]=="1" and tonumber(outcomes[1][6])==.63)
    setup(0); enemy("pioneer_squad_mp",10)
    tick(""); own={}; tick("",21)
    assert(#outcomes==1 and outcomes[1][5]=="0")
    setup(0); point(4); weapons={{id=80,bp="team_weapon",p=p(4),sync=true}}
    found=p(2); wall={id=66,bp="rough_m_01",p=p(3),h=p(1)}
    enemy("grenadier_squad_mp",22); a.attacking=true
    tick(""); assert(tonumber(requests[1][4])==1+8)
    foes={}; a.attacking=false
    tick("",1.5); assert(tonumber(requests[2][4])==1+32)
    branch.finish(); assert(#outcomes==2)
    ''')


def test_v2_no_false_success_after_losing_sight(lua):
    lua('''
    setup(2); enemy("pioneer_squad_mp",10)
    tick(""); assertRead(1)
    b.hidden=true; a.p=dest
    tick("",1.5); assertRead(1); tick("",11); assertRead(1,5)
    setup(5)
    weapons={{id=80,bp="team_weapon",p=p(12),sync=true,occupied=true}}
    tick(""); assertRead()
    ''')


@pytest.mark.parametrize("name",["5b","champion"])
def test_worker_plan_and_fake_two_round_publication(tmp_path,monkeypatch,name):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from argparse import Namespace
    import worker_loop
    monkeypatch.setattr(ppo,"RUNS",tmp_path)
    monkeypatch.setattr(ppo.isolated_stage,"private_archive_pool",lambda **_:nullcontext())
    base=[ppo.backbone(side,name) for side in range(2)]
    def simulated(job,*,base_backbone):
        assert base_backbone==name
        side,source,folder,wid,map_id,seed=job
        folder.mkdir(parents=True)
        flags=ppo.worker_args(*job,base_backbone=name)
        assert flags[flags.index("--model")+1]==str(base[side].path) and "--tactical-v2" in flags
        assert "--archive-replays" not in flags and ("--german-1v1" in flags)==bool(side)
        gen,w=ppo.load(source,side)
        r=np.zeros(4,ppo.ROW)
        r["mask"]=3
        r["sec"]=[2,4,6,8]
        r["action"]=[1,0,1,0]
        r["x"][:,-1]=1
        _,lp=ppo.policy(w,r["x"],r["mask"])
        r["logp"]=lp[np.arange(4),r["action"]]
        return ppo.Episode(gen,True,1.,r,np.array([.6,-.2,.3,-.7]))
    monkeypatch.setattr(ppo,"rollout",simulated)
    ppo.train(Namespace(faction="both",maps="crossroads,novgorod_outskirts",rounds=2,batch=2,
                        workers=2,epochs=2,lr=.002,seed=42,base_backbone=name))
    for side,faction in enumerate(sp.SIDES):
        latest=ppo.latest(faction,name)
        gen,w=ppo.load(latest,side)
        assert gen==2 and w.any() and not w[0].any() and sp.digest(base[side].path)==base[side].sha256
        args=ppo.worker_args(side,latest,tmp_path/"worker",side,"crossroads",12,base_backbone=name)
        # Stop at the worker's staging boundary, before ANY staging or launch.
        class ConfigChecked(Exception):
            pass
        def before_stage(folder,scar_file,**kw):
            assert "Gym_TTC2(" in scar_file.read_text("utf8")
            assert os.getenv("COH2_TACTICAL_"+faction.upper())==str(latest)
            assert os.getenv("COH2_TACTICAL_SAMPLE")=="1"
            raise ConfigChecked
        with patch.object(sys,"argv",args[2:]),patch.object(worker_loop.signal,"signal"), \
             patch.object(worker_loop.tempfile,"tempdir",None),patch.object(worker_loop,"stage_worker_safe",before_stage), \
             patch.dict(os.environ,COH2_GYM_ARCHIVES=str(tmp_path/"Archives")), \
             patch.object(worker_loop,"PinnedNativeRuntimeAdapter",side_effect=AssertionError("no runtime")):
            with pytest.raises(ConfigChecked):
                worker_loop.main()
        with pytest.raises(ValueError):
            ppo.worker_config(SimpleNamespace(faction=faction,archive_replays=True))
        for m in ("crossroads","novgorod_outskirts","angoville","arnhem_checkpoint"):
            request=ppo.training_request(m,faction)
            assert not request.validate() and request.runtime.suppress_present
            assert request.runtime.disable_rendering and not request.runtime.save_replays
        latest.write_bytes(b"bad")
        with pytest.raises(ValueError):
            ppo.latest(faction,name)


def test_v2_opening_native_path_map_and_generation(tmp_path):
    src=tmp_path/ppo.NAME
    ppo.initialize(src,0)
    model=ppo.champion(0)
    result=dict(model_path=str(model),map_idx=7,faction="soviet",tactical=rt.tactical_weights("soviet",src,True))
    log=f"hot-loaded model={model} fac=0 gen=1587\nTTC2_MODEL path={src} dim=157 map=7"
    with patch.dict(os.environ,COH2_TACTICAL_SOVIET=str(src)):
        rt.verify_assets(result,log)
        for bad in (log.replace("map=7","map=0"),log.replace(str(model),"wrong"),log+"\n"+log):
            with pytest.raises(RuntimeError):
                rt.verify_assets(result,bad)


@pytest.mark.parametrize("side,version,gen,prefix",[
    (0,"53981b4b0955452bb372d97ef73d24ce",1591,"ff48f37a"),
    (1,"31681f9fa85c4b6186bc6a3c96a1c594",1599,"1632e331")])
def test_visible_5b_release_and_commit(tmp_path,side,version,gen,prefix):
    fac=sp.SIDES[side]
    base=ppo.backbone(side)
    assert base.path==ROOT/"checkpoints_p5/p5_main"/fac/"versions"/version/"model.bin"
    assert base.gen==gen and sp.generation(base.path,side)==gen
    assert base.sha256.startswith(prefix) and sp.digest(base.path)==base.sha256
    before=(base.path.stat().st_mtime_ns,sp.digest(base.path))
    demo=visible.visible_adapter({fac:base})
    assert demo.V2_BRIDGE==ROOT/"hook/build/realtime_tactical_v2/bin/Release/coh2_fastsim_bridge.dll"
    actor=tmp_path/ppo.NAME
    ppo.save(actor,side,8,ppo.initial_weights())
    env=native_env(tmp_path,actor,side,False,"5b")
    features="|".join(["0"]*41+["1"]+["0"]*6)
    payload=(historical_frame()+f"\nD|50009|3|0|0.55|{features}\n"
             "W|1|50009|1|0.55|0|1930.4\nEND|0|0|200|0|1931.4|0|1|1|0\n")
    out=subprocess.run([demo.V2_BRIDGE.parents[2]/"Release/ttc2_test.exe","--wire"],
        cwd=tmp_path,env=env,input=payload,capture_output=True,text=True,check=True)
    trace,=tmp_path.glob("*.ttraj")
    pid=int(re.search(r"_p(\d+)_",trace.name)[1])
    log=tmp_path/"native.log"
    log.write_text(out.stderr,"utf8")
    assert f"TACTICAL_LOAD ep=1 fac={side} base={gen} gen=8 sample=0 temp=1.000000" in out.stderr
    info=demo.tactical_weights(fac,actor,True)
    result=dict(model_path=str(base.path),map_idx=7,faction=fac,tactical=info,gen=gen,log=str(log),
                winner_team=1,tickers=[200,0],pid=pid)
    with patch.dict(os.environ,env):
        demo.verify_assets(result,out.stderr)
        demo.consume_tactical_demo(result,tmp_path,0)
    assert info["logp_verified"] and info["choices"]==[1]+[0]*7
    assert info["trajectory_sha256"]==sp.digest(trace)
    assert before==(base.path.stat().st_mtime_ns,sp.digest(base.path))
    row,_=sp.read_v4(next(tmp_path.glob("*.traj")),side,gen,3)
    with pytest.raises(ValueError,match="Mispaired"):
        ppo.consume(trace,actor,side,row,pid,False,1.,base_backbone="champion")


@pytest.mark.parametrize("name",["5b","champion"])
def test_visible_cli_validates_both_models_and_preserves_p4(tmp_path,monkeypatch,name):
    monkeypatch.setattr(ppo,"RUNS",tmp_path)
    original=dict(rt.CHAMPIONS),dict(rt.CHAMPION_SHA256)
    rd=tmp_path/"run/round_00008"
    pins={}
    receipt={}
    for side,fac in enumerate(sp.SIDES):
        base=pins[fac]=ppo.backbone(side,name)
        src=rd/fac/ppo.NAME
        src.parent.mkdir(parents=True)
        ppo.save(src,side,8,ppo.initial_weights())
        receipt[fac]=dict(sha256=sp.digest(src),base_backbone=name,**base.metadata())
    marker=rd/"complete.json"
    marker.write_text(json.dumps(receipt),"utf8")
    demo=visible.visible_adapter(pins)
    assert demo.CHAMPIONS=={k:v.path for k,v in pins.items()}
    assert demo.CHAMPION_SHA256=={k:v.sha256 for k,v in pins.items()}
    argv=["ttc2/realtime_duel.py","--tactical-v2","--map","crossroads","--with-sound","--export-playback"]
    if name!="5b":
        argv+=["--base-backbone",name]
    monkeypatch.setattr(sys,"argv",argv)
    with patch.object(visible,"visible_adapter",return_value=demo),patch.object(demo,"run_one_realtime") as run:
        visible.main()
        assert run.call_count==2
        for c in run.call_args_list:
            fac,model,_=c.args
            assert model==pins[fac].path
            assert c.kwargs["tactical_v2_model"]==rd/fac/ppo.NAME
            assert c.kwargs["tactical_v2"] and not c.kwargs["tactical_branch"]
            assert c.kwargs["map_id"]=="crossroads" and c.kwargs["with_sound"] and not c.kwargs["windowed"]
            assert c.kwargs["duplex"] and c.kwargs["export_playback"]
        receipt["german"]["base_gen"]+=1
        marker.write_text(json.dumps(receipt),"utf8")
        with pytest.raises(ValueError,match="base mismatch"):
            visible.main()
        assert run.call_count==2  # no first launch on partial validation
    other="5b" if name=="champion" else "champion"
    with pytest.raises(ValueError,match="backbone"):
        ppo.eval_sources(range(2),rd,other)
    with pytest.raises(FileNotFoundError):
        ppo.eval_sources(range(2),None,other)
    assert original==(rt.CHAMPIONS,rt.CHAMPION_SHA256)
    with patch.object(rt,"run_one_realtime") as run:
        monkeypatch.setattr(sys,"argv",["ttc2/realtime_duel.py"])
        visible.main()
        assert [c.args[1] for c in run.call_args_list]==[ppo.champion(i) for i in range(2)]


def test_rejects_incorrect_base_fingerprint(monkeypatch):
    sov,ger=ppo.BACKBONES["5b"]
    monkeypatch.setitem(ppo.BACKBONES,"5b",(ppo.replace(sov,sha256=ger.sha256),ger))
    with pytest.raises(ValueError,match="Wrong frozen"):
        ppo.backbone(0)


@pytest.mark.parametrize("side",range(2))
def test_visible_5b_display_and_adapter_configuration_before_launch(tmp_path,side):
    from contextlib import nullcontext
    fac=sp.SIDES[side]
    base=ppo.backbone(side)
    actor=tmp_path/ppo.NAME
    ppo.initialize(actor,side)
    demo=visible.visible_adapter({fac:base})
    manifest=dict(authorization=actor,scar=actor,scar_sha256=sp.digest(actor),user_data=tmp_path)
    class Checked(Exception):
        pass
    def inspect(cfg):
        assert cfg.hook_dll==rt.V2_BRIDGE and cfg.expected_hook_sha256==sp.digest(rt.V2_BRIDGE)
        assert not {"-nosound","-nospeech","-window"}.intersection(cfg.arguments)
        assert cfg.replay_root==tmp_path/"playback"
        assert os.environ["COH2_GYM_MODEL_PATH"]==str(base.path)
        assert os.environ["COH2_TACTICAL_"+fac.upper()]==str(actor)
        assert os.environ["COH2_TACTICAL_SAMPLE"]=="0"
        raise Checked
    with (patch.dict(os.environ,COH2_GYM_ARCHIVES=str(tmp_path/"Archives")),
          patch.object(demo.isolated_stage,"private_archive_pool",return_value=nullcontext()),
          patch.object(demo.isolated_stage,"stage_private",return_value=manifest),
          patch.object(demo.isolated_stage,"select_duel_faction"),
          patch.object(demo.smoke_gym,"register_battle_build"),
          patch.object(demo,"demo_display",return_value=({"windowed":False},())),
          patch.object(demo,"VisibleAdapter",side_effect=inspect),
          pytest.raises(Checked)):
        demo.run_one_realtime(fac,base.path,tmp_path/"out",map_id="crossroads",with_sound=True,
                              tactical_branch=False,tactical_v2=True,tactical_v2_model=actor)


def failed_worker_log(folder,dll):
    path=folder/"bridge_w11_58600/coh2_frame_bridge_47388.log"
    return (f"[W11] pid=47388 burst=8 threads=2 initial_gen=1599 diff=3\n"
            f"[TTC2] pid=47388 private=True exited=1 rec=0 bridge={dll}\n"
            'Traceback (most recent call last):\n  File "worker_loop.py", line 286, in main\n'
            '    with bridge_log.open("rb") as log:\n'
            f"OSError: [Errno 22] Invalid argument: {str(path)!r}\n")


@pytest.mark.parametrize("outcome",["ok","again","different_error","dirty","wrong_pid","fatal","commit"])
def test_worker_retries_only_clean_bridge_open_once(tmp_path,outcome):
    folder=tmp_path/"game_005"
    dll=sp.digest(ppo.BRIDGE)
    args=ppo.worker_args(1,None,folder,11,"caen",50053,sample=False)
    calls=[]
    def fake(argv,*,stdout,**kwargs):
        assert argv==args and not (folder/"trajs").exists()
        calls.append(argv.copy())
        if len(calls)==2 and outcome=="ok":
            stdout.write(b"second worker")
            return
        (folder/"trajs").mkdir()
        (folder/"trajs/partial").write_bytes(b"incomplete")
        log=failed_worker_log(folder,dll)
        if outcome=="different_error":
            log=log.replace("bridge_log.open","some_file.open")
        if outcome=="dirty":
            log=log.replace("exited=1","exited=0")
        if outcome=="wrong_pid":
            log=log.replace("bridge_47388","bridge_99999")
        if outcome=="fatal":
            archived=folder/"job_w11/native_logs/coh2_frame_bridge_47388.log"
            archived.parent.mkdir(parents=True)
            archived.write_text("FATAL_TTC2_OBS","utf8")
        if outcome=="commit":
            (folder/"summary.json").write_text("{}","utf8")
        stdout.write(log.encode())
        raise subprocess.CalledProcessError(1,argv)
    with patch.object(ppo.subprocess,"run",fake),patch.object(ppo.time,"sleep") as sleep:
        if outcome=="ok":
            assert ppo._run_worker(args,folder,11,dll)==2
            assert (folder/"worker.log").read_text()=="second worker"
        else:
            with pytest.raises(subprocess.CalledProcessError):
                ppo._run_worker(args,folder,11,dll)
    if outcome in ("ok","again"):
        assert len(calls)==2 and sleep.call_count==1
        assert (tmp_path/"_failed_game_005_01/trajs/partial").read_bytes()==b"incomplete"
    else:
        assert len(calls)==1 and sleep.call_count==0


@pytest.mark.parametrize("case",["retry","twice","dirty","stop","terminal","fatal","pid","seed",
                                 "trajectory","summary","wrong_code","evaluation"])
def test_clean_timeout_retry_and_quarantine(tmp_path,case):
    folder=tmp_path/"game_005"
    dll=sp.digest(ppo.BRIDGE)
    base=ppo.backbone(0)
    src=tmp_path/ppo.NAME
    ppo.save(src,0,5,ppo.initial_weights())
    sample=case!="evaluation"
    args=ppo.worker_args(0,src,folder,10,"caen",60052,sample=sample)
    calls=[]
    def fake(argv,*,stdout,**kwargs):
        calls.append(argv)
        second=len(calls)==2
        assert argv==args+(["--ep-timeout","600"] if second else [])
        if second and case=="retry":
            return
        pid=8500+len(calls)-1
        assert not (folder/"trajs").exists()
        (folder/"trajs").mkdir()
        worker=(f"[W10] pid={pid} burst=8 threads=2 initial_gen=1591 diff=3\n"
                f"[W10 WARN] ep=1 timeout after {600 if second else 300}s; recycling worker\n"
                f"[TTC2] pid={pid} private=True exited=1 rec=0 bridge={dll}\n")
        if case=="dirty": worker=worker.replace("exited=1","exited=0")
        stdout.write(worker.encode())
        native=folder/f"job_w10/native_logs/coh2_frame_bridge_{pid}.log"
        native.parent.mkdir(parents=True)
        text="\n".join([
            f"DLL control thread started. pid={pid}",
            "DUEL_ROSTER players=2 ownHuman=true oppHuman=false oppIsAI=true",
            "isAI=true aiEnabled=true reqDiff=3 actualDiff=3",
            "team=0 race=soviet aiEnabled=false oppRace=german",
            "Gym_Init OK fac=soviet diff=3 ownTeam=0 pts=17","SLOT_RATES ownDiff=0 ownFuel=4.00",
            f"hot-loaded model={base.path} fac=0 gen=1591","GYM_POLICY explore=0",
            "TTC2_POLICY_SEED seed=60052 worker=10",
            f"TTC2_MODEL path={src} dim=157 map={rt.map_index('caen')}",
            f"TACTICAL_LOAD ep=1 fac=0 base=1591 gen=5 sample={int(sample)} temp=1.000000",
            "GYM_STEP #1 t=2.9 pts=17","control_receipt_v2 applied cmd=shutdown suppress_present=1"])
        if case=="pid": text=text.replace("pid=8500","pid=12")
        if case=="seed": text=text.replace("seed=60052","seed=12")
        if case=="terminal": text+="\nGYM_EP_END ep=1"
        if case=="fatal": text+="\nFATAL_TTC2_OBS"
        if case=="stop": (folder/"stop").touch()
        if case=="summary": (folder/"summary.json").touch()
        if case=="trajectory": (folder/"trajs/x.ttraj").touch()
        native.write_text(text,"utf8")
        raise subprocess.CalledProcessError(6 if case=="wrong_code" else 4,argv)
    with patch.object(ppo.subprocess,"run",fake),patch.object(ppo.time,"sleep"):
        if case=="retry":
            assert ppo._run_worker(args,folder,10,dll)==2
        else:
            with pytest.raises(ppo.TrainingTimeout if case=="twice" else subprocess.CalledProcessError):
                ppo._run_worker(args,folder,10,dll)
    assert len(calls)==(2 if case in ("retry","twice","evaluation") else 1)
    assert (tmp_path/"_failed_game_005_01/worker.log").exists()==(len(calls)==2)
    assert (tmp_path/"_failed_game_005_02/worker.log").exists()==(case=="twice")


@pytest.mark.parametrize("batch,misses",[(8,1),(8,2),(4,1)])
def test_timeout_skip_is_bounded_and_never_teaches_a_fake_loss(tmp_path,monkeypatch,batch,misses):
    from contextlib import nullcontext
    from argparse import Namespace
    monkeypatch.setattr(ppo,"RUNS",tmp_path)
    monkeypatch.setattr(ppo.isolated_stage,"private_archive_pool",lambda **_:nullcontext())
    def fake(job,*,base_backbone):
        side,src,folder,wid,m,seed=job
        gen,w=ppo.load(src,side)
        if gen==0 and wid<2*misses:
            raise ppo.TrainingTimeout()
        folder.mkdir(parents=True)
        return binary_episode(w,1,gen)
    monkeypatch.setattr(ppo,"rollout",fake)
    a=Namespace(faction="soviet",maps="caen",rounds=2,batch=batch,workers=2,epochs=2,
                lr=.002,seed=42,base_backbone="5b")
    if batch<8 or misses>1:
        with pytest.raises(ppo.TrainingTimeout):
            ppo.train(a)
        assert not list(tmp_path.glob("*/round_*/complete.json"))
    else:
        rd=ppo.train(a)
        first,second=[json.loads(f.read_text("utf8"))["soviet"] for f in sorted(rd.parent.glob("*/complete.json"))]
        assert first["games"]==7 and first["decisions"]==56 and first["skipped"][0]["map_id"]=="caen"
        assert second["games"]==8 and second["skipped"]==[] and second["parent"]==first["sha256"]


@pytest.mark.parametrize("side",range(2))
@pytest.mark.parametrize("mode",["train","B","C"])
@pytest.mark.parametrize("name",["5b","champion"])
def test_sampled_release_pair_through_worker_collector(tmp_path,side,mode,name):
    """Exercise the real training collector. Substitute only the game's files and worker process."""
    sample,control=mode=="train",mode=="B"
    src=None if control else tmp_path/ppo.NAME
    if not control:
        w=np.zeros((9,ppo.DIM))
        w[1,-1]=100
        ppo.save(src,side,0,w)
    actor=ppo.CONTROL if control else src
    features="|".join(["0"]*41+["1"]+["0"]*6)
    msg=historical_frame()+f"\nD|50009|3|0|0.55|{features}\n"
    if not control:
        msg+="R|1|50009|1|50044\nR|1|50009|5|50044\n"
    msg+="W|1|50009|1|0.55|0|1930.4\nEND\n"
    native(tmp_path,actor,msg,side,sample,name)
    trace,=tmp_path.glob("*.ttraj")
    v4,=tmp_path.glob("*.traj")
    pid=int(re.search(r"_p(\d+)_",trace.name)[1])
    base=ppo.backbone(side,name)
    fac,gen=sp.SIDES[side],base.gen
    row,_=sp.read_v4(v4,side,gen,3)
    folder=tmp_path/"synthetic"
    def no_worker(args,*,stdout,**kwargs):
        assert "--tactical-v2" in args
        assert args[args.index("--model")+1]==str(base.path)
        assert ("--tactical-sample" in args)==sample and str(actor) in args
        stdout.write(f"rec=0 bridge={sp.digest(ppo.BRIDGE)}\n".encode())
        record=dict(worker=0,pid=pid,ep=1,map="novgorod_outskirts",faction=fac,diff=3,own_team=1,
                    winner_team=1 if row["sign"]>0 else 2,tickers=row["vp"])
        (folder/"summary.json").write_text(json.dumps(dict(episodes=[record])),"utf8")
        dest=folder/"trajs"
        dest.mkdir()
        for file in (trace,v4):
            file.rename(dest/file.name)
        logs=folder/"job_w00/native_logs"
        logs.mkdir(parents=True)
        (logs/f"coh2_frame_bridge_{pid}.log").write_text("\n".join([
            "GERMAN_DUEL roster_default=allies","GERMAN_DUEL roster_default=restored",
            "DUEL_ROSTER players=2 ownHuman=true oppHuman=false oppIsAI=true",
            "isAI=true aiEnabled=true reqDiff=3 actualDiff=3",
            f"team=0 race={fac} aiEnabled=false oppRace={sp.SIDES[1-side]}",
            f"Gym_Init OK fac={fac} diff=3 ownTeam=0 pts=17 hq=(157.5,-103.5)","SLOT_RATES ownDiff=0 ownFuel=4.00",
            f"hot-loaded model={base.path} fac={side} gen={gen}","GYM_POLICY explore=0",
            "TTC2_POLICY_SEED seed=42 worker=0",
            f"TTC2_MODEL path={actor} dim=157 map=7","GYM_STEP #1 t=1930.4 pts=17(own=2 vp=1/3) bDone=0x1d bldr=0",
            "UNIT_SEEN t=1930.4 sid=50009 bp=conscript_squad_mp pop=43",
            f"TACTICAL_LOAD ep=1 fac={side} base={gen} gen=0 sample={int(sample)} temp=1.000000",
            f"TACTICAL_COMMIT ep=1 fac={side} gen=0 decisions=1"]),"utf8")
    with patch.object(ppo.subprocess,"run",no_worker):
        e=ppo.rollout((side,src,folder,0,"novgorod_outskirts",42),sample=sample,base_backbone=name)
    assert not list((folder/"trajs").iterdir())
    proof=json.loads((folder/"verified.json").read_text("utf8"))
    assert proof["base_backbone"]==name and proof["model_sha256"]==base.sha256
    assert proof["attempts"]==1 and proof["gen"]==base.gen
    if sample:
        assert e.sample and len(e.rows)==1
        assert sp.digest(folder/"training.ttraj")==proof["tactical"]["sha256"]
    else:
        assert not e["tactical"]["sample"] and e["tactical"]["choices"][0]==int(control)
        assert sp.digest(folder/"evaluation.ttraj")==proof["tactical"]["sha256"]
        assert not (folder/"training.ttraj").exists()
    assert proof["tactical"]["effective"]==[0]*8 and proof["tactical"]["statuses"][5]==int(not control)
    assert proof["actor_sha256"]==(None if control else sp.digest(src)) and proof["map_idx"]==7


def test_zero_choices_are_insufficient_for_a_keep_control():
    row={"tactical":{"choices":[1]+[0]*7}}
    ppo.verify_keep("TTC2_PICK side=soviet act=0\nTTC2_SENT t=7 op=CAP sent=0",row)
    for line in ("TTC2_SENT t=10 op=FLANK", "TTC2_SENT t=12 op=FORT",
                 "TTC2_REVIEW t=5", "TTC2_LOCK blocked=CAP", "TTC2_READ act=4"):
        with pytest.raises(ValueError,match="all-KEEP"):
            ppo.verify_keep(line,row)
    row["tactical"]["choices"][1]=1
    with pytest.raises(ValueError,match="all-KEEP"):
        ppo.verify_keep("",row)


def test_episode_exposure_and_family_normalization():
    def episode(n):
        r=np.zeros(n,ppo.ROW)
        r["mask"]=5
        r["sid"]=np.arange(n)+1
        return ppo.Episode(0,True,1.,r,np.ones(n))
    episodes=[episode(16),episode(4)]
    m=ppo.family_weights(episodes)
    assert m[:16].sum()==pytest.approx(2/3)
    adv,_=ppo.actor_advantages(np.array([-1.]*16+[1.]*4),m,0.,2)
    assert np.all(adv[:16]<0) and np.all(adv[16:]>0)
    assert m@(adv**2)==pytest.approx(1.)


@pytest.mark.parametrize("control_only,selected",[(False,None),(True,None),(False,["SAFE_REVERSE"])])
def test_eval_pairs_read_only(tmp_path,monkeypatch,control_only,selected):
    from contextlib import nullcontext
    from argparse import Namespace
    monkeypatch.setattr(ppo,"EVALS",tmp_path/"eval")
    monkeypatch.setattr(ppo,"RUNS",tmp_path/"training")
    monkeypatch.setattr(ppo.isolated_stage,"private_archive_pool",lambda **_:nullcontext())
    rd=ppo.RUNS/"run/round_00002"
    receipt={}
    if not control_only:
        for j,fac in enumerate(sp.SIDES):
            (rd/fac).mkdir(parents=True)
            src=rd/fac/ppo.NAME
            weights=ppo.initial_weights()
            weights[1:8,-1]=1
            ppo.save(src,j,2,weights)
            receipt[fac]=dict(sha256=sp.digest(src),base_backbone="5b",**ppo.backbone(j).metadata())
        (rd/"complete.json").write_text(json.dumps(receipt),"utf8")
    def snapshot():
        return {p:(p.stat().st_mtime_ns,sp.digest(p)) for p in tmp_path.rglob("*.bin")}
    before=snapshot()
    seen=[]
    def fake(job,*,sample,base_backbone):
        j,src,folder,wid,m,seed=job
        assert base_backbone=="5b"
        assert not sample and ("--tactical-sample" not in ppo.worker_args(*job,sample=False))
        seen.append((j,src is None,wid,m,seed))
        fac=sp.SIDES[j]
        assert (src is None)==(folder.name=="B")
        if src and selected:
            gen,w=ppo.load(src,j)
            assert src.is_relative_to(ppo.EVALS) and gen==2
            np.testing.assert_array_equal(w[1:8,-1],[1,-1,-1,-1,-1,-1,-1])
        alt=int(src is not None)
        return dict(faction=fac,worker=wid,map_id=m,seed=seed,bridge_sha256=sp.digest(ppo.BRIDGE),
                    actor_sha256=sp.digest(src) if alt else None,model_sha256=ppo.backbone(j).sha256,
                    tactical=dict(sample=False,opportunities=[3]*8,choices=[3-alt,alt]+[0]*6,
                                  effective=[0,alt]+[0]*6),sign=2*alt-1,vp=[10*alt,20*(1-alt)],
                    seconds=120,mic=3,pt=2,cmd_ok=4,cmd_fail=0,repeats={},reviews=2,reasons={},failures={})
    monkeypatch.setattr(ppo,"rollout",fake)
    def forbidden(*args,**kwargs):
        pytest.fail("unexpected evaluation write or training")
    for name in (("initialize","train","update") if selected else ("initialize","save","train","update")):
        monkeypatch.setattr(ppo,name,forbidden)
    a=Namespace(faction="both",maps="crossroads,angoville",seed=17,all_keep=control_only,
                batch=4,workers=2,eval_run=None,base_backbone="5b",eval_actions=selected)
    dest=ppo.evaluate(a)
    result=json.loads(dest.read_text("utf8"))
    if selected:
        settings=json.loads((dest.parent/"settings.json").read_text("utf8"))
        assert settings["eval_actions"]==selected and len(settings["original_actors"])==2
        assert all(f.is_relative_to(ppo.EVALS) for f in snapshot().keys()-before.keys())
    else:
        assert snapshot()==before
    assert all(snapshot()[f]==v for f,v in before.items()) and len(seen)==(8 if control_only else 16)
    for j,fac in enumerate(sp.SIDES):
        assert result[fac]["B"]["games"]==4 and result[fac]["B"]["keep"]==12
        assert result[fac]["B"]["mic_per_min"]==1.5 and result[fac]["B"]["pt_per_min"]==1
        if control_only:
            assert set(result[fac])=={"B"} and not ppo.RUNS.exists()
        else:
            assert result[fac]["C"]["actions"]["SAFE_REVERSE"]==dict(opportunities=12,choices=4,effective=4)
            assert result[fac]["paired"]["mean_dvp_delta"]==30
            for k in range(4):
                wid=2*k+j
                for keep in (True,False):
                    assert (j,keep,wid,a.maps.split(",")[k%2],17+wid) in seen
    if not control_only:
        (rd/"german"/ppo.NAME).write_bytes(b"changed")
        with pytest.raises(ValueError):
            ppo.eval_sources(range(2),rd)


def test_eval_cli_reads_only_and_pins_last_training_round(monkeypatch):
    with patch.object(ppo,"train") as train, patch.object(ppo,"evaluate") as evaluate:
        monkeypatch.setattr(sys,"argv",["ppo","--live","--eval","--all-keep","--batch","8"])
        ppo.main()
        assert evaluate.call_args.args[0].all_keep and train.call_count==0
        monkeypatch.setattr(sys,"argv",["ppo","--live","--eval","--eval-run","folder"])
        ppo.main()
        assert evaluate.call_args.args[0].eval_run=="folder" and train.call_count==0
        monkeypatch.setattr(sys,"argv",["ppo","--live","--eval-after"])
        ppo.main()
        assert train.call_count==1 and evaluate.call_args.args[1] is train.return_value
        assert train.call_args.args[0].base_backbone=="5b"
        for args in (["--eval"],["--live","--all-keep"],["--live","--eval","--eval-after"],
                     ["--live","--eval-actions","SAFE_REVERSE"],
                     ["--live","--eval","--all-keep","--eval-actions","SAFE_REVERSE"]):
            monkeypatch.setattr(sys,"argv",["ppo",*args])
            with pytest.raises(SystemExit):
                ppo.main()
        assert train.call_count==1 and evaluate.call_count==3


def test_eight_map_train_and_paired_evaluation_schedule(tmp_path,monkeypatch):
    """Use the real CLI and publication code. No worker, archives or game runtime."""
    from contextlib import nullcontext
    maps=("crossroads,novgorod_outskirts,angoville,arnhem_checkpoint,bayeux,caen,"
          "across_the_rhine_2v2,crossing_in_the_woods")
    monkeypatch.setattr(ppo,"RUNS",tmp_path/"training")
    monkeypatch.setattr(ppo,"EVALS",tmp_path/"eval")
    monkeypatch.setattr(ppo.isolated_stage,"private_archive_pool",lambda **_:nullcontext())
    monkeypatch.setattr(sys,"argv",["ppo","--live","--base-backbone","5b","--faction","both",
                        "--rounds","8","--batch","8","--workers","4","--maps",maps,"--eval-after"])
    training=[]
    arms=[]
    dll=sp.digest(ppo.BRIDGE)
    def fake(job,*,sample=True,base_backbone):
        side,src,folder,wid,m,seed=job
        assert base_backbone=="5b"
        if sample:
            folder.mkdir(parents=True)
            gen,w=ppo.load(src,side)
            training.append((gen,side,m))
            return binary_episode(w,1,gen)
        if src is not None:
            assert src.parent.parent.name=="round_00008" and ppo.load(src,side)[0]==8
        arms.append((side,m,wid,seed,folder.name))
        return dict(faction=sp.SIDES[side],worker=wid,map_id=m,seed=seed,bridge_sha256=dll,
                    actor_sha256=sp.digest(src) if src else None,model_sha256=ppo.BACKBONES["5b"][side].sha256,
                    tactical=dict(sample=False,opportunities=[1,1]+[0]*6,choices=[1]+[0]*7,effective=[0]*8),
                    sign=1,vp=[100,0],seconds=100,mic=1,pt=1,cmd_ok=1,cmd_fail=0,repeats={},reviews=0,
                    reasons={},failures={})
    monkeypatch.setattr(ppo,"rollout",fake)
    ppo.main()
    assert len(training)==128 and len(arms)==32
    assert set(training)=={(i,j,m) for i in range(8) for j in range(2) for m in maps.split(",")}
    for j in (0,1):
        for k,m in enumerate(maps.split(",")):
            wid=2*k+j
            assert all((j,m,wid,42+wid,arm) in arms for arm in ("B","C"))
    dest,=ppo.EVALS.glob("*/summary.json")
    settings=json.loads((dest.parent/"settings.json").read_text("utf8"))
    assert settings["base_backbone"]=="5b" and not settings["sample"] and not settings["world_seed_verified"]
    for j,fac in enumerate(sp.SIDES):
        assert settings["bases"][fac]==ppo.backbone(j).metadata()
        assert settings["actors"][fac]["sha256"]==sp.digest(ppo.latest(fac,"5b"))
