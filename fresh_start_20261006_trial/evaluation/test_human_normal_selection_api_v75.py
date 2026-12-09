"""Selection dispatch/control QA. Actual game ACK is a separate runtime gate."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .human_normal_selection_api_v75 import NormalSelectionApi, normal_selection_scar
from . import test_human_normal_menu_sweep_v70 as sweep_tests
Scene = sweep_tests.Scene

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experimental/lua_test_runtime_20260922'))
from lupa.lua51 import LuaRuntime


class LuaSelectionTests(unittest.TestCase):
    def setUp(self):
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self.lua.execute('''
          owner={id=1003}; squad={id=7,bp='combat_engineer_squad_mp'}
          nest={id=70,bp='machine_gun_nest_mp'}; hiddenhelper={id=71,bp='map_entry_point'}
          PROMOTER_CAPABILITY_SESSION_CONFIG={token='e',trial_model_player_id=1003}
          actions={}; selection={}; own_reads=0
          function PromoterCapability_Execute(fields) return true,'base' end
          function Game_GetLocalPlayer() return owner end
          function Player_GetID(p) return p.id end
          function Player_GetEntities(p) assert(p==owner);own_reads=own_reads+1;return {nest,hiddenhelper} end
          function Player_GetSquads(p) assert(p==owner);own_reads=own_reads+1;return {squad} end
          function EGroup_CountSpawned(g) return #g end
          SGroup_CountSpawned=EGroup_CountSpawned
          function EGroup_GetSpawnedEntityAt(g,i) return g[i] end
          SGroup_GetSpawnedSquadAt=EGroup_GetSpawnedEntityAt
          function Entity_GetGameID(e) return e.id end
          Squad_GetGameID=Entity_GetGameID
          function Entity_GetBlueprint(e) return e.bp end
          Squad_GetBlueprint=Entity_GetBlueprint
          function BP_GetName(b) return b end
          function Misc_SelectEntity(e,clear)
            assert(clear==nil,'Entity second argument is not proved')
            table.insert(actions,e.id);table.insert(selection,e.id)
          end
          function Misc_SelectSquad(e,clear)
            table.insert(actions,e.id);if clear then selection={} end;table.insert(selection,e.id)
          end
          function Misc_ClearSelection() table.insert(actions,'clear');selection={} end
        ''')
        self.lua.execute(normal_selection_scar())

    def request(self, command, actor=0, observer=1003, blueprint='-', additive=False):
        return self.lua.globals().PromoterCapability_Execute(self.lua.table_from(
            [1, command, 1, actor, 0, 0, 0, observer, int(additive), blueprint, 0, 0, 0]))

    def test_own_selection_then_add_and_clear(self):
        self.assertTrue(self.request('UI_SELECTION_CAPABILITY_V75')[0])
        self.assertTrue(self.request('UI_SELECT_ENTITY_V75',70,blueprint='machine_gun_nest_mp')[0])
        self.assertEqual(list(self.lua.globals().selection.values()), [70])
        self.assertTrue(self.request('UI_SELECT_SQUAD_V75',7,blueprint='combat_engineer_squad_mp',additive=True)[0])
        self.assertEqual(list(self.lua.globals().selection.values()), [70,7])
        self.assertTrue(self.request('UI_CLEAR_SELECTION_V75')[0])
        self.assertEqual(list(self.lua.globals().selection.values()), [])

    def test_entity_additive_signature_is_not_guessed(self):
        ok,message=self.request('UI_SELECT_ENTITY_V75',70,blueprint='machine_gun_nest_mp',additive=True)
        self.assertFalse(ok);self.assertIn('signature_unproved',message)
        self.assertEqual(len(self.lua.globals().actions),0)

    def test_foreign_or_missing_actor_never_selected(self):
        ok, message = self.request('UI_SELECT_ENTITY_V75',9000,blueprint='machine_gun_nest_mp')
        self.assertFalse(ok); self.assertIn('not_current_own',message)
        self.assertEqual(len(self.lua.globals().actions),0)

    def test_helper_and_changed_blueprint_rejected(self):
        self.assertFalse(self.request('UI_SELECT_ENTITY_V75',71,blueprint='map_entry_point')[0])
        self.assertFalse(self.request('UI_SELECT_ENTITY_V75',70,blueprint='soviet_hq_mp')[0])
        self.assertEqual(len(self.lua.globals().actions),0)

    def test_wrong_local_owner_rejected_before_census(self):
        self.assertFalse(self.request('UI_SELECT_ENTITY_V75',70,observer=1001,blueprint='machine_gun_nest_mp')[0])
        self.assertEqual(self.lua.globals().own_reads,0)

    def test_missing_api_is_explicit_and_other_commands_delegate(self):
        self.lua.execute('Misc_SelectEntity=nil')
        self.assertEqual(self.request('UI_SELECTION_CAPABILITY_V75'),(False,'ordinary_selection_API_unavailable'))
        self.assertEqual(self.request('PING'),(True,'base'))


class ApiScene(Scene):
    def selection_api_available(self): return True
    def select(self, actor, auxiliary, *, additive=False):
        current=set(self.selected) if additive else set();current.add(actor)
        self.selected=tuple(sorted(current));self.actions.append(('api',actor,additive))
        return dict(kind='normal_scar_selection',actor=list(actor),additive=additive)
    def clear_selection(self):
        self.selected=();self.actions.append(('clear_api',))
        return dict(kind='normal_scar_clear_selection')


class ApiSweepTests(unittest.TestCase):
    def run_sweep(self, scene, expected):
        with tempfile.TemporaryDirectory() as folder:
            return sweep_tests.SweepTests().run_sweep(scene,folder,expected)

    def test_direct_building_without_keys_and_restores(self):
        scene=ApiScene();rows=self.run_sweep(scene,{('entity',70)})
        self.assertEqual(scene.actions,[('api',('entity',70),False),('api',('squad',7),False)])
        self.assertTrue(rows[-1]['selection_restored'])
        self.assertEqual(rows[-1]['actual_callback_count'],6)

    def test_multi_and_empty_selection_restore(self):
        for original in ((),(('squad',7),('squad',8))):
            scene=ApiScene(original);rows=self.run_sweep(scene,{('entity',70)})
            self.assertEqual(scene.selected,original)
            self.assertTrue(rows[-1]['selection_restored'])
            self.assertFalse(any(x[0] in ('key','click') for x in scene.actions))

    def test_wrong_readback_fails_and_still_restores(self):
        scene=ApiScene()
        def no_select(actor,auxiliary,*,additive=False):
            return dict(kind='normal_scar_selection',actor=list(actor),additive=additive)
        scene.select=no_select
        with self.assertRaisesRegex(ValueError,'did not select requested actor'):
            self.run_sweep(scene,{('entity',70)})
        self.assertEqual(scene.selected,(('squad',7),))

    def test_original_disappears_during_sweep_restores_only_surviving_originals(self):
        from dataclasses import replace
        from .human_normal_menu_sweep_v70 import normal_menu_sweep
        class ChangingScene(ApiScene):
            missing_original=False
            def select(self,actor,auxiliary,*,additive=False):
                result=super().select(actor,auxiliary,additive=additive)
                if actor==('entity',70):self.missing_original=True
                return result
            def capture(self,label):
                result=super().capture(label)
                result['auxiliary']['missing_original']=self.missing_original
                return result
        def changing_decode(aux,**kwargs):
            scope,selected=sweep_tests.decode(aux,**kwargs)
            if aux.get('missing_original'):
                scope=replace(scope,own_squads=frozenset({8,9}),own_members={8:(),9:()})
            return scope,selected
        scene=ChangingScene()
        with tempfile.TemporaryDirectory() as folder, \
             patch('evaluation.human_normal_menu_sweep_v70.selection_from_auxiliary',changing_decode), \
             patch('evaluation.human_selection_restore_v76.selection_from_auxiliary',changing_decode):
            rows=list(normal_menu_sweep(None,SimpleNamespace(pid=12),scene,1003,
                capture_callback=scene.capture,next_frame=scene.frame,create_time=1,output=folder,
                expected_actors={('entity',70)},transport=scene))
        self.assertEqual(scene.selected,())
        self.assertTrue(rows[-1]['selection_restored'])
        self.assertFalse(rows[-1]['original_selection_exact_restored'])
        self.assertEqual(rows[-1]['restoration']['removed_original_actors'],[
            dict(actor=['squad',7],reason='removed_from_current_own_scope')])
        self.assertFalse(any(a[:2]==('api',('squad',7)) for a in scene.actions))


class HostTransportTests(unittest.TestCase):
    def test_current_scope_and_static_helper_gate_before_dispatch(self):
        calls=[]
        channel=SimpleNamespace(expected_session_token='e',checked=lambda *a,**k:calls.append((a,k)))
        api=NormalSelectionApi(channel,1003)
        scope=SimpleNamespace(relation=lambda kind,identity:'own' if identity in (70,71) else 'hidden')
        aux=dict(player_information=dict(domains=dict(player_view_v23=dict(own_buildings=[
            dict(actor_id=70,blueprint='machine_gun_nest_mp'),dict(actor_id=71,blueprint='map_entry_point')]))))
        with patch('evaluation.human_normal_selection_api_v75.selection_from_auxiliary',return_value=(scope,[])):
            with self.assertRaisesRegex(ValueError,'not current own'): api.select(('entity',9000),aux)
            with self.assertRaisesRegex(ValueError,'not static selectable'): api.select(('entity',71),aux)
        self.assertEqual(calls,[])

    def test_available_owner_failure_does_not_become_fallback(self):
        channel=SimpleNamespace(expected_session_token='e',checked=lambda *a,**k:None,
            send=lambda *a,**k:SimpleNamespace(ok=False,message='ordinary_selection_local_UI_owner_mismatch'))
        with self.assertRaisesRegex(ValueError,'capability rejected'):NormalSelectionApi(channel,1003).available()


if __name__=='__main__': unittest.main()
