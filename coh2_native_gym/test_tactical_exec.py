"""Lua 5.1 side-effect guards. Run the dynamic cases with lupa installed."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import smoke_gym
from reverse_metrics import Sample, summarize
from tactical_exec import instrument
try:
    from lupa.lua51 import LuaRuntime
except ImportError:
    LuaRuntime = None

ROOT=Path(__file__).resolve().parent
EXT=(ROOT/"rl_gym_ext.scar").read_text("utf8")


class Generation(unittest.TestCase):
    def test_no_flags_byte_identical(self):
        self.assertEqual(instrument(EXT,False,False),EXT)
        self.assertEqual(hashlib.sha256((ROOT/"rl_gym_ext.scar").read_bytes()).hexdigest(),
                         "8801d2d084b1922c92addbe64c0f02ac173760fffe80df9a0df7188683630f89")
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,COH2_GYM_TRACE_DIR=tmp):
            for side in ("soviet","german"):
                def render():
                    return smoke_gym.build_gym_scar(Path(tmp)/"test.scar",side,3,german_1v1=side=="german").read_bytes()
                os.environ.pop("COH2_GYM_SAFE_REVERSE",None)
                os.environ.pop("COH2_GYM_AT_AUDIT",None)
                os.environ.pop("COH2_GYM_SAFE_ANTI_ARMOR",None)
                baseline=render()
                self.assertNotIn(b"Gym_NewTactics",baseline)
                path=ROOT/f"realtime_tactics_audit/phase2_evidence/demo/rt_{side}_d3/rl_gym_{side}_d3.scar"
                if path.is_file():
                    self.assertEqual(baseline,path.read_bytes())
                os.environ.update(COH2_GYM_SAFE_REVERSE="0",COH2_GYM_AT_AUDIT="0",COH2_GYM_SAFE_ANTI_ARMOR="0")
                self.assertEqual(baseline,render())
                with patch.dict(os.environ,COH2_GYM_TRACE_DIR=""):
                    expected=baseline.replace(b"GYM_AUDIT = true\r\n",b"",1)
                    self.assertEqual(expected,render())
                    digest=hashlib.sha256(expected).hexdigest()
                    self.assertEqual(digest,{"soviet":"8f7b59eaca175dd4322ae9e901a27924f9f7e8bd0764fdfab2a20b4bfe23320f",
                                             "german":"0684836e9d2a409d621c9b5a27699ce5a828ecbb4ab161272cb7490b61299f0a"}[side])
                    print("SCAR_OFF",side,len(expected),digest)
                os.environ["COH2_GYM_SAFE_ANTI_ARMOR"]="1"
                self.assertIn(b"Gym_ATGuard",render())
                self.assertNotIn(b"Fieldcraft_New",render())
                os.environ["COH2_GYM_SAFE_ANTI_ARMOR"]="0"
                os.environ["COH2_GYM_AT_AUDIT"]="1"
                self.assertNotIn(b"ok = tactics.reverse",render())
                os.environ["COH2_GYM_SAFE_REVERSE"]="1"
                self.assertIn(b"ok = tactics.reverse",render())

    def test_guard_unknown_source(self):
        with self.assertRaises(ValueError):
            instrument(EXT.replace("local function Gym_ExecCommands(","bad"),True,False)


    def test_engine_gate_requires_continuity_heading_setup_and_lock(self):
        from dataclasses import replace
        def sample(i):
            return Sample(i/8,1,-min(i,10),0,1,0,0<i<=10,0<i<=10,15,0,1,1,1,0,i>=20,2)
        rows=[sample(i) for i in range(129)]
        def evaluate(data):
            return summarize(6,"test_gun","reverse",data)
        self.assertEqual(evaluate(rows)["ready_s"],2.5)
        self.assertTrue(evaluate(rows)["passed"])
        for key in ("setup","target","can_attack","moving"):
            self.assertFalse(evaluate([replace(r,**{key:0}) for r in rows])["passed"])
        self.assertFalse(evaluate([rows[0],replace(rows[1],hx=-1),*rows[2:]])["passed"])
        with self.assertRaises(ValueError):
            evaluate(rows[1:])
        with self.assertRaises(ValueError):
            evaluate([replace(rows[0],eid=3),*rows[1:]])


STUB=r"""
clock=0; calls={}; log={}
a={id=1,bp="t_34_76_squad_mp",e={bp="t_34_76_mp",x=0,z=0}}
b={id=2,bp="panzer_iv_squad_mp",e={bp="panzer_iv_sdkfz_161_mp",x=15,z=0}}
own={[1]=a}; visible={[2]=b}; hq={x=-50,z=0}; hidden=false
function World_GetGameTime() return clock end
function World_Pos(x,y,z) return {x=x,z=z} end
function Squad_Count() return 1 end
function Squad_EntityAt(s,i) return s.e end
function Squad_GetBlueprint(s) return s.bp end
function Squad_GetGameID(s) return s.id end
function Squad_GetPosition(s) return s.e end
function Entity_GetGameID(e) return 10 end
function Entity_GetPosition(e) return e end
function Entity_GetBlueprint(e) return e.bp end
function Entity_GetHeading(e) return {x=1,z=0} end
function Entity_IsSpawned(e) return true end
function Entity_IsMoving(e) return false end
function Player_CanSeeSquad() return not hidden end
function Player_CanSeeEntity() return not hidden end
function SGroup_CreateIfNotFound() return {} end
function SGroup_Clear(g) g[1]=nil end
function SGroup_Add(g,s) g[1]=s end
function SGroup_CountSpawned(g) return #g end
function SGroup_GetSpawnedSquadAt(g,i) return g[i] end
function Squad_GetAttackTargets(s,g) g[1]=b end
function Squad_GetActiveCommand(s) return cmd or 0 end
function Squad_IsAttacking() return true end
SQUADSTATEID_AttackMove=1; SQUADSTATEID_Capture=2; SQUADSTATEID_Idle=0; SQUADSTATEID_Combat=3
function Command_SquadMovePos(p,g,d,queued,rev)
  assert(not queued and rev and d.x==-10); table.insert(calls,"reverse")
end
function Command_SquadMovePosFacing(p,g,d,q,queued,rev)
  assert(not queued and rev and q==b.e); table.insert(calls,"facing")
end
function Cmd_Move(g,d,queued) assert(not queued); table.insert(calls,d.x) end
function layer(reverse,audit)
  return Gym_NewTactics(reverse,audit,function(x) return x end,function(x) table.insert(log,x) end,"")
end
t=layer(true,false)
function move(x) return t.reverse(1,a,{},x,0,visible,hq) end
"""


@unittest.skipUnless(LuaRuntime,"Install lupa to exercise the Lua 5.1 mocks")
class Execution(unittest.TestCase):
    def setUp(self):
        self.vm=LuaRuntime()
        self.script=(ROOT/"tactical_exec.scar").read_text("utf8")
        self.vm.execute(self.script+"\n"+STUB)

    def test_compile_all(self):
        for r in (True,False):
            for a in (True,False):
                for p in (True,False):
                    self.vm.compile(instrument(EXT,r,a,p))

    def test_intent_visibility_and_type(self):
        self.vm.execute("""
        assert(not move(20) and not move(-14))
        hidden=true;assert(not move(-20));hidden=false
        b.e.x=-5;assert(not move(-20));b.e.x=15
        a.bp="t_34_85_squad_mp";assert(not move(-20))
        a.bp="t_34_76_squad_mp";a.e.bp="crew";assert(not move(-20))
        assert(#calls==0)
        """)

    def test_stall_and_cooldown(self):
        self.vm.execute("""
        assert(move(-50));clock=1.5;t.finish(own);assert(#calls==1)
        assert(move(-50));clock=3;t.finish(own);assert(#calls==2 and calls[2]==-50)
        assert(not move(-50));assert(string.find(log[2],"stalled"))
        clock=12;assert(move(-20));a.e.x=-10;clock=15;t.finish(own)
        assert(calls[4]==-20);t.finish(own);assert(#calls==4)
        """)

    def test_new_command_and_lost_squad_cancel(self):
        self.vm.execute("""
        assert(move(-20));t.issued({"ATK","1","2"},own,visible);clock=4;t.finish(own)
        assert(#calls==1);clock=12;assert(move(-20));t.finish({});clock=16;t.finish(own)
        assert(#calls==2)
        """)

    def test_gun_facing_and_call_failure(self):
        self.vm.execute("""
        a.bp="pak40_75mm_at_gun_squad_mp";a.e.bp="pak40_75mm_at_gun_mp"
        assert(move(-20));assert(calls[1]=="facing")
        t=layer(true,false);Command_SquadMovePosFacing=function() error("reject") end
        assert(not move(-20));assert(#calls==1)
        """)

    def test_read_only_attribution(self):
        self.vm.execute("""
        t=layer(false,true);a.bp="conscript_squad_mp"
        t.observe(1,own,visible);assert(string.find(log[1],"source=AUTO"))
        t.issued({"ATK",1,2},own,visible);t.observe(1,own,visible)
        assert(string.find(log[2],"source=ATK"))
        t.issued({"ATK",1,3},own,visible);t.observe(1,own,visible)
        assert(string.find(log[3],"source=AMOVE"))
        t.issued({"CAP",1,4},own,visible);cmd=2;t.observe(1,own,visible)
        assert(string.find(log[4],"source=CAP"))
        hidden=true;clock=20;t.observe(1,own,visible)
        assert(#log==4 and #calls==0)
        hidden=false;b.bp="panzer_grenadier_squad_mp";t.observe(1,own,visible)
        assert(#log==4)
        """)

    def test_gun_hq_moves_remain_unsplit(self):
        self.vm.execute("""
        a.bp="m1942_zis-3_76mm_at_gun_squad_mp";a.e.bp="m1942_76mm_divisional_gun_zis-3_mp"
        assert(not move(-50) and string.find(log[1],"gun_hq"))
        a.bp="pak40_75mm_at_gun_squad_mp";a.e.bp="pak40_75mm_at_gun_mp"
        assert(not move(-50));clock=3;t.finish(own);assert(#calls==0)
        assert(move(-20));assert(calls[1]=="facing")
        """)
