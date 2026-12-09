"""Lua5.1 synthetic callback tests; no game, native pipe, NumPy or Torch."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experimental/lua_test_runtime_20260922"))
from lupa.lua51 import LuaRuntime

SOURCE = Path(__file__).with_name("promoter_trial_observer_extension.scar")
BASE = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain/game_overlay/CoH2/Data/scar/promoter_capability_command_bridge.scar")


def runtime():
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute('''
      RT_Manpower=1;RT_Munition=2;RT_Fuel=3;CT_Personnel=1
      model={id=1003,race='soviet',ai=false,enabled=false,human=true,team=7}
      enemy={id=1001,race='german',ai=true,enabled=true,human=false,team=9}
      players={model,enemy};clock_calls=0;reads={};forced_observer=nil;throw_base=false
      PROMOTER_CAPABILITY_SESSION_CONFIG={token='episode-token-exact',
        read_only_observer=false,trial_resource_owner_mode='trial_model_controlled'}
      ownmember={id=7001};seen={id=8001};hidden={id=8002}
      own={id=5001,members={ownmember}};foreign={id=6001,members={seen,hidden}}
      function PromoterCapability_Execute(fields)
        if throw_base then error('mock dispatch') end
        if fields[2]~='GET_VISIBILITY' then return true,'original-'..fields[2] end
        local observer=forced_observer or model
        return true,'observer_id='..observer.id..';census=1003:2/3,1001:3/3'..
          PromoterCapability_ObserverAux(observer)
      end
      function Player_GetID(p) return p.id end
      function Player_GetRaceName(p) return p.race end
      function AI_IsAIPlayer(p) return p.ai end
      function AI_IsEnabled(p) return p.enabled end
      function Player_IsHuman(p) return p.human end
      function Player_GetTeam(p) return p.team end
      function World_GetTeamVictoryTicker(team)
        assert(team==7 or team==9,'guessed team index');return team==7 and 480 or 475
      end
      function World_GetGameTime() clock_calls=clock_calls+1;return 12.5 end
      function Player_GetResource(p,r)
        assert(p==model,'foreign stock');table.insert(reads,p.id)
        return ({315.65625,17.25,5.5})[r]
      end
      function Player_GetResourceRate(p,r)
        assert(p==model,'foreign rate');table.insert(reads,p.id)
        return ({4.875,-0.01,0.06666667})[r]
      end
      function Player_GetCurrentPopulation(p,c) assert(p==model);return 5 end
      function Player_GetMaxPopulation(p,c) assert(p==model);return 100 end
      function Player_GetSquads(p) if p==model then return {own} else return {foreign} end end
      function SGroup_CountSpawned(g) return #g end
      function SGroup_GetSpawnedSquadAt(g,i) return g[i] end
      function Squad_Count(s) return #s.members end
      function Squad_EntityAt(s,i) return s.members[i+1] end
      function Squad_GetGameID(s) return s.id end
      function Squad_GetPosition(s) return {x=1,y=2,z=3} end
      function Squad_HasDestination(s) return false end
      function Squad_GetDestination(s) return nil end
      function Entity_IsAlive(e) return true end
      function Entity_GetGameID(e) return e.id end
      function World_GetNumEntities() return 3 end
      function World_GetEntity(i) return ({ownmember,seen,hidden})[i+1] end
      function Player_CanSeeEntity(p,e) return e~=hidden end
      function World_GetPlayerCount() return #players end
      function World_GetPlayerAt(i) return players[i] end
    ''')
    lua.execute(SOURCE.read_text(encoding="utf-8"))
    return lua


def request(lua, owner=1003):
    return lua.globals().PromoterCapability_Execute(
        lua.table_from([42, "GET_VISIBILITY", 1, 0, 0, 0, 0, owner, 0, "", 0, 0, 0]))


def fields(message):
    pairs = [part.split("=", 1) for part in message.split(";") if "=" in part]
    result = dict(pairs)
    assert len(pairs) == len(result)
    return result


class TrialTests(unittest.TestCase):
    def test_human_controlled_owner_clock_rates_fow_and_public_vp(self):
        lua=runtime(); ok,msg=request(lua); p=fields(msg)
        self.assertTrue(ok); self.assertEqual(p["aux_available"], "1")
        self.assertEqual(p["aux_resource_owner_mode"], "trial_model_controlled")
        self.assertEqual(p["aux_resource_producer_version"], "controlled_soviet_resource_owner_v5")
        self.assertEqual(p["aux_resource_player_is_human"], "1")
        self.assertEqual(p["aux_resource_player_is_ai"], "0")
        self.assertEqual(p["aux_resource_player_ai_enabled"], "0")
        self.assertEqual(p["aux_resource_player_id"], "1003")
        self.assertEqual(p["aux_resource_callback_sequence"], "42")
        self.assertEqual(p["aux_resource_callback_token"], "episode-token-exact")
        self.assertEqual(len(lua.globals().reads), 6)
        self.assertEqual(lua.globals().clock_calls, 1)
        self.assertEqual(p["census"], "1003:2/3")
        self.assertEqual(p["aux_squads"], "5001:7001")
        self.assertEqual(p["aux_visible_squads"], "6001:1001:8001")
        self.assertNotIn("8002", p["aux_visible_entities"])
        info=json.loads(bytes.fromhex(p["aux_information_hex"]).decode())
        self.assertEqual(info["schema"], "controlled_player_information_v1")
        self.assertEqual(info["player_id"], 1003)
        self.assertEqual(info["game_time"], float(p["aux_game_time"]))
        self.assertEqual(info["domains"]["public_vp"]["teams"], [
            {"team_id":7,"available":True,"tickets":480},
            {"team_id":9,"available":True,"tickets":475}])
        self.assertFalse(info["domains"]["extended_information"]["available"])

    def test_disabled_nonhuman_ai_slot_allowed(self):
        lua=runtime();lua.execute("model.ai=true;model.human=false")
        ok,msg=request(lua);self.assertTrue(ok)
        self.assertEqual(fields(msg)["aux_resource_player_is_ai"], "1")
        self.assertEqual(fields(msg)["aux_resource_player_is_human"], "0")

    def test_native_ai_enabled_wrong_role_config_and_request_rejected(self):
        for change in ("model.enabled=true", "model.race='german'", "model.ai=false;model.human=false",
                       "model.enabled=0", "model.human=nil", "PROMOTER_CAPABILITY_SESSION_CONFIG.read_only_observer=true",
                       "PROMOTER_CAPABILITY_SESSION_CONFIG.trial_resource_owner_mode=nil",
                       "PROMOTER_CAPABILITY_SESSION_CONFIG.trial_model_player_id=1004",
                       "PROMOTER_CAPABILITY_SESSION_CONFIG.trial_model_player_index=2"):
            with self.subTest(change=change):
                lua=runtime();lua.execute(change);ok,msg=request(lua)
                self.assertFalse(ok);self.assertEqual(len(lua.globals().reads),0)
        lua=runtime();self.assertFalse(request(lua,1004)[0])

    def test_dynamic_index_and_worldid_must_match_same_roster_player(self):
        lua=runtime();lua.execute("model.id=1234;PROMOTER_CAPABILITY_SESSION_CONFIG.trial_model_player_index=1")
        self.assertTrue(request(lua,1234)[0])
        lua=runtime();lua.execute("PROMOTER_CAPABILITY_SESSION_CONFIG.trial_model_player_index=1;"
                                  "PROMOTER_CAPABILITY_SESSION_CONFIG.trial_model_player_id=1003")
        self.assertTrue(request(lua)[0])
        lua=runtime();lua.execute("players[3]={id=1005,race='soviet',ai=false,enabled=false,human=true,team=7}")
        self.assertFalse(request(lua)[0])

    def test_optional_vp_population_unavailable_not_zero(self):
        lua=runtime();lua.execute("World_GetTeamVictoryTicker=nil;Player_GetCurrentPopulation=nil")
        ok,msg=request(lua);p=fields(msg);self.assertTrue(ok)
        self.assertEqual(p["aux_resource_population_available"], "0")
        self.assertNotIn("aux_resource_population_used",p)
        vp=json.loads(bytes.fromhex(p["aux_information_hex"]))["domains"]["public_vp"]
        self.assertFalse(vp["available"])
        self.assertTrue(all(x["tickets"] is None for x in vp["teams"]))

    def test_nonfinite_stock_or_rate_and_wrong_observer_fail_without_stock(self):
        for change in ("Player_GetResource=function() return 0/0 end",
                       "Player_GetResourceRate=function() return math.huge end", "forced_observer=enemy"):
            lua=runtime();lua.execute(change);p=fields(request(lua)[1])
            self.assertEqual(p["aux_available"],"0");self.assertNotIn("aux_manpower",p)

    def test_request_token_required_and_scope_restored(self):
        lua=runtime();lua.execute("PROMOTER_CAPABILITY_SESSION_CONFIG.token='x|y'")
        self.assertFalse(request(lua)[0])
        lua=runtime();lua.execute("throw_base=true")
        with self.assertRaises(Exception):request(lua)
        lua.execute("throw_base=false");self.assertTrue(request(lua)[0])
        self.assertEqual(fields(lua.globals().PromoterCapability_ObserverAux(lua.globals().model))["aux_available"],"0")

    def test_other_dispatch_and_combined_lua51_syntax(self):
        lua=runtime();self.assertEqual(lua.globals().PromoterCapability_Execute(lua.table_from([1,"PING"])),(True,"original-PING"))
        check=lua.eval("function(s) local f,e=loadstring(s);return f~=nil,e end")
        self.assertTrue(check(BASE.read_text(encoding="utf-8")+"\n"+SOURCE.read_text(encoding="utf-8"))[0])
        for mutation in ("AI_Enable(","Player_AddResource(","Player_SetResource(","Cmd_","io.open("):
            self.assertNotIn(mutation,SOURCE.read_text(encoding="utf-8"))

    def test_trial_renderer_preserves_retained_config_and_dynamic_binding(self):
        path=SOURCE.with_name("render_trial_config.py")
        spec=importlib.util.spec_from_file_location("trial_config_pure",path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        lua=LuaRuntime(unpack_returned_tuples=True)
        output=module.render_trial_session_config_lua('return {token="t", read_only_observer=true, players={}}\n',model_player_index=1)
        config=lua.execute(output)
        self.assertFalse(config["read_only_observer"])
        self.assertEqual(config["trial_model_player_index"],1)
        self.assertEqual(config["token"],"t")
        for value in (False,0,-1,1.5,"1003"):
            with self.assertRaises(ValueError):module.render_trial_session_config_lua("return {}",model_player_id=value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
