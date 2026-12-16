"""Lua 5.1 tests of the same command filter and public field executor as the private game."""
import unittest
from pathlib import Path
import fieldcraft_exec
from test_tactical_exec import LuaRuntime, STUB

ROOT=Path(__file__).resolve().parent

COMMON="""
money=25;item=nil;can=true;pinned=false;hurt=true
function BP_GetName(x) return x end
function BP_GetAbilityBlueprint(x) return x end
function BP_GetEntityBlueprint(x) return x end
function BP_GetUpgradeBlueprint(x) return x end
function Squad_GetSlotItemCount(s) return item and 1 or 0 end
function Squad_GetSlotItemAt(s,i) assert(i==1);return item end
function Squad_IsDoingAbility() return false end
function Squad_CanCastAbilityOnSquad(s,ab,target) return can end
function Player_GetResource() return money end
function Squad_IsPinned() return pinned end
function Squad_IsInHoldSquad() return false end
function Squad_IsInHoldEntity() return false end
function Squad_IsRetreating() return false end
function Squad_IsUnderAttack() return hurt end
function Squad_GetHealthPercentage() return 0.67 end
function Squad_GetCoverLevel() return 0 end
function Player_CanSeePosition() return true end
function Player_GetStrategicPointCaptureProgress() return progress end
function split(s,sep)
 local out={}
 for f in string.gmatch(s,"[^"..sep.."]+") do out[#out+1]=f end
 return out
end
function echo(x) table.insert(log,x) end
"""


@unittest.skipUnless(LuaRuntime,"requires lupa")
class Armor(unittest.TestCase):
    def setUp(self):
        self.vm=LuaRuntime()
        src="\n".join((ROOT/n).read_text("utf8") for n in
                      ("anti_armor.scar","anti_armor_guard.scar","tactical_exec.scar"))
        self.vm.execute(src+STUB+COMMON+"""
        a.bp="conscript_squad_mp"
        ctx=Gym_NewTactics(false,false,function(x) return x end,echo,"",Gym_ATContext).at
        guard=Gym_ATGuard(ctx,echo,split,"")
        function tech(t,m) ctx.context(1,own,clock,{},t,m) end
        function act(str,pts) return guard(str,1,own,visible,pts or {},hq) end
        function q(d) return ctx.qualify(1,a,b,d or 15) end
        """)

    def test_held_only_until_item_is_lost(self):
        self.vm.execute("""
        a.bp="panzer_grenadier_squad_mp"
        for _,v in ipairs({"panzershreck_slot1_mp","ptrs_41_anti_tank_rifle_penal_mp"}) do
            item=v;assert(q()=="HELD");assert(act("ATK|1|2|15|0")=="ATK|1|2|15|0")
        end
        item="bazooka_dummy_slot_mp";assert(q()=="NONE")
        item="flamethrower_mp";assert(q()=="NONE")
        item=nil;assert(q()=="NONE")
        """)

    def test_tech_budget_pin_range_recharge(self):
        self.vm.execute("""
        tech(0,0);assert(q()=="NONE");tech(1,0);assert(q()=="READY" and q(15.1)=="NONE")
        money=24.99;assert(q()=="NONE");money=25;pinned=true;assert(q()=="NONE")
        pinned=false;can=false;assert(q()=="NONE");can=true
        a.bp="grenadier_squad_mp";assert(q()=="NONE")
        for _,mask in ipairs({3,5,7}) do
            tech(0,mask);assert(q(18)=="READY" and q(18.1)=="NONE")
        end
        Squad_IsDoingAbility=function() return true end;assert(q()=="CASTING")
        """)

    def test_lost_target_never_falls_back_and_no_fog_lookups(self):
        self.vm.execute("""
        hurt=false;assert(act("ATK|1|2|20|0;RET|7;")=="RET|7")
        assert(string.find(log[1],"action=block"))
        hidden=true;b.bp="pioneer_squad_mp"
        assert(act("ATK|1|2|20|0;")=="");assert(string.find(log[2],"action=lost"))
        hidden=false;b.bp="scoutcar_sdkfz222_mp"
        assert(act("ATK|1|2|20|0;")=="ATK|1|2|20|0")
        """)

    def test_capture_hq_and_support_exemptions(self):
        self.vm.execute("""
        local cap="CAP|1|88";local points={[88]={x=1,z=1}}
        progress=0.9;assert(act(cap,points)==cap and string.find(log[1],"why=capture"))
        hq.x=-25;progress=0;assert(act(cap,points)==cap and string.find(log[2],"why=hq"))
        hq.x=-65;own[4]={id=4,bp="t_34_76_squad_mp",e={x=-10,z=0}}
        assert(act(cap,points)==cap and string.find(log[3],"why=support"))
        own[4]=nil;assert(act(cap,points)==cap and string.find(log[4],"why=no_lock"))
        Squad_GetAttackTargets=function(s,g) if s==a then g[1]=b else g[1]=a end end
        assert(string.find(act(cap,points),"MOVE|1|%-7.00|0.00"))
        assert(act(cap,points)==cap)
        """)

    def test_protect_priority_retask_only_close_and_no_inactive_squad(self):
        self.vm.execute("""
        assert(act("RET|1;")=="RET|1")
        assert(act("SNARE|1|2;")=="SNARE|1|2")
        assert(act("BUILD|1|2;")=="BUILD|1|2")
        b.e.x=22;assert(act("AMOVE|1|2|3")=="AMOVE|1|2|3")
        b.e.x=13;visible[3]={id=3,bp="pioneer_squad_mp",e={x=5,z=3}}
        assert(act("AMOVE|1|2|3")=="ATK|1|3")
        clock=20;Squad_GetActiveCommand=function() error("inactive") end
        assert(act("")=="" and #log==1 and string.find(log[1],"action=escort"))
        """)


@unittest.skipUnless(LuaRuntime,"requires lupa")
class Field(unittest.TestCase):
    def setUp(self):
        self.vm=LuaRuntime()
        self.vm.execute(fieldcraft_exec.source(True)+STUB.split("function layer(")[0]+COMMON+"""
        hurt=false;money=100
        function Player_GetID(p) return p end
        function Player_GetRaceName(p) return side end
        function PromoterCapability_NormalizeRace(x) return x end
        function World_OwnsSquad() return false end
        function Squad_GetPlayerOwner() return 1 end
        function Squad_IsMoving() return false end
        function Squad_IsReinforcing() return false end
        function Squad_IsUpgradingAny() return false end
        function Squad_CanCastAbilityOnPosition() return can end
        function Player_HasUpgrade() return locked or false end
        function Player_CanConstructOnPosition(p,g,eb,p1,p2) return p1.x~=4 or can end
        function Command_PlayerSquadConstructBuilding(p,g,eb,x,y,q) assert(not q);calls[#calls+1]=eb end
        function Command_PlayerSquadConstructFence(p,g,eb,x,y,q) assert(not q);calls[#calls+1]=eb end
        function Command_SquadPosAbility(p,g,x,ab,skip,q) assert(not skip and not q);calls[#calls+1]=ab end
        function init(fac,s,allowNativeDemo)
            side=fac;a.bp=s;fc=Fieldcraft_New(1,side,allowNativeDemo)
        end
        function send(k,res) return fc.submit(a,k,{x=0,z=0},{x=8,z=0},res) end
        init("soviet","conscript_squad_mp")
        """)

    def test_disabled_and_no_resource_mutation(self):
        self.assertEqual(fieldcraft_exec.source(),"")
        code=fieldcraft_exec.source(True)+(ROOT/"fieldcraft_probe.scar").read_text("utf8")
        for token in ("Player_AddResource","Player_SetResource","Entity_Create","Entity_ForceConstruct","Gym_Step("):
            self.assertNotIn(token,code)

    def test_locked_busy_wrong_builder_and_pending(self):
        self.vm.execute("""
        locked=true;assert(not send("bag"));locked=false;cmd=1;assert(not send("bag"))
        cmd=0;assert(not send("demo"));assert(not send("fence"));assert(#calls==0)
        assert(send("bag"));assert(not send("bag"))
        assert(calls[1]=="sand_bag_soviet__construction__mp" and #calls==1)
        """)

    def test_charge_budget_and_no_free_mines(self):
        self.vm.execute("""
        init("soviet","combat_engineer_squad_mp")
        local ok,why=send("demo")
        assert(not ok and why=="native_ability_only" and #calls==0)
        init("soviet","combat_engineer_squad_mp",true)
        money=64;assert(not send("demo"));money=65;assert(not send("demo",1))
        can=false;assert(not send("demo"));can=true;assert(not send("mine"))
        assert(send("demo"));assert(calls[1]=="engineer_demo_mp")
        init("german","pioneer_squad_mp")
        money=100;assert(not send("teller") and not send("field"))
        can=false;assert(not send("fence"));can=true;assert(send("fence"))
        assert(calls[2]=="german_sandbag_fence__construction__" and #calls==2)
        """)


class Outcomes(unittest.TestCase):
    def test_no_cost_receipt_without_replacement_or_same_site(self):
        from fieldcraft_metrics import cover
        from collections import defaultdict
        idle=defaultdict(list,request=[{"why":"matched_idle"}])
        case=defaultdict(list,request=[{"ok":"true","owner":"1"}],same_tick=[{"why":"pending"}])
        for row in (case,idle):
            row["scan"]=[dict(tag=t) for t in ("pre","persist","post")]
            row["cover"]=[dict(tag=tag,dir=d,x=d,z=0,level=2 if row is case and tag=="post" else 0)
                           for tag in ("pre","post") for d in range(4)]
            row["fund"]=[dict(t=0,mu=0,rate=1,mp=400,fuel=20),dict(t=10,mu=10,rate=1,mp=420,fuel=21)]
        with self.assertRaises(ValueError):
            cover(case,idle,"pending","final",1)
        coords=dict(x=3,z=4,hx=1,hz=0)
        case["entity"]=[dict(id=1,owner="1",bp="pending",prog=.75,**coords)]
        case["gone"]=[dict(id=1)]
        case["world"]=[dict(id=2,owner="-1",bp="final",prog=1,tag=tag,t=t,**coords)
                       for t,tag in [(2,"persist"),(10,"post")]]
        self.assertEqual(cover(case,idle,"pending","final",1)["net_against_idle"],0)
        case["cover"][-1]["x"]+=1
        with self.assertRaises(ValueError):
            cover(case,idle,"pending","final",1)

    def test_inferred_ledger_drift_rejected(self):
        from fieldcraft_metrics import funds
        row=dict(fund=[dict(tag="pre",mu=50,t=0,rate=.1),dict(tag="post",mu=51,t=10,rate=.1,net=50)])
        with self.assertRaises(ValueError):
            funds(row)
