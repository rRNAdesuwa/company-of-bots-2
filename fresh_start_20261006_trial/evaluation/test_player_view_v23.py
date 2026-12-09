"""Meaningful causal-source, map-overflow, native-scope and neural tests."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from fresh_start_20261006_trial.evaluation.player_view_v23 import PlayerView,require_complete_player_view_release
from fresh_start_20261006_trial.evaluation.player_view_features_v23 import compile_view,feature,DOMAINS
from fresh_start_20261006_trial.evaluation.player_frame_v23 import encode_frame
RAW=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/recovery_v13/rollouts/round_000054_e31ae87d43754bda8ee812c48692efb5/match_01/attempt_1791651706443776400/episode_0001/states.jsonl')


def row():
    with RAW.open('rb') as stream:return json.loads(stream.readline())


def project(r):
    aux=r['own_auxiliary']
    return PlayerView(map_name='across_the_rhine_2v2',observer=aux['observer_player_id'],episode_token=aux['resource_callback_token']).project(r)


def neural_bytes(view):
    domains,_=compile_view(view)
    return b''.join(domains[d]['features'].tobytes()+domains[d]['blueprints'].tobytes() for d in DOMAINS)


class PlayerViewTests(unittest.TestCase):
    def test_unverified_own_inventory_conditional_values_and_events_never_enter(self):
        original=row();altered=copy.deepcopy(original)
        aux=altered['own_auxiliary'];owner=aux['observer_player_id']
        squad=aux['squads'][0]
        base=dict(id=squad['id'],blueprint='conscript_squad_mp')
        domain=dict(schema='native_player_view_v23',observer_player_id=owner,
                    game_time=aux['game_time'],own_squads=[base])
        original['own_auxiliary']['player_information']['domains']['player_view_v23']=copy.deepcopy(domain)
        domain['own_squads'][0].update(slot_items=['invisible_dummy_weapon'],
            veterancy_experience=98765,unit_kills=87654,temperature=-55,
            abilities=[dict(blueprint='hidden_buff',cooldown_remaining=123)],
            upgrades=['internal_modifier'],visible_criticals=['internal_critical'])
        domain.update(own_menu=[dict(cost=999999,actor_id=squad['id'])],
                      visible_events=[dict(kind='hidden_enemy_order',position=[999,999])])
        aux['player_information']['domains']['player_view_v23']=domain
        with patch('fresh_start_20261006_trial.evaluation.player_view_v23.validate_binding'):
            self.assertEqual(neural_bytes(project(original)),neural_bytes(project(altered)))

    def test_empty_visible_location_keeps_history_without_inventing_death(self):
        # Synthetic two-frame projection isolates memory semantics. Source
        # authentication is independently tested against genuine ACK bytes.
        from fresh_start_20261006_trial.evaluation.player_display_v23 import world_entity
        r=row();aux=r['own_auxiliary'];observer=aux['observer_player_id']
        entity=copy.deepcopy(next(e for e in r['entities'] if world_entity(e)))
        entity.update(id=99999990,owner_id=1001)
        r['entities'].append(entity);aux['visible_entity_ids'].append(entity['id'])
        clock=aux['game_time'];native=dict(schema='native_player_view_v23',observer_player_id=observer,game_time=clock)
        aux['player_information']['domains']['player_view_v23']=native
        p=PlayerView(map_name='across_the_rhine_2v2',observer=observer,episode_token=aux['resource_callback_token'])
        with patch('fresh_start_20261006_trial.evaluation.player_view_v23.validate_binding'):
            p.project(r)
            second=copy.deepcopy(r);second['world_ticks']+=10;second['sample_completed_world_ticks']+=10
            second['own_auxiliary']['game_time']+=1
            second['own_auxiliary']['visible_entity_ids'].remove(entity['id'])
            native=second['own_auxiliary']['player_information']['domains']['player_view_v23']
            native['game_time']=clock+1
            native['observed_position_checks']=[dict(entity_id=entity['id'],position=[entity['x'],entity['z']],
                observed_at_game_time=clock,checked_at_game_time=clock+1,
                observation='visible_location_without_exact_entity',death_proved=False)]
            result=p.project(second)
        last=next(e for e in result['last_seen'] if e['entity_id']==entity['id'])
        self.assertEqual(last['location_confirmation'],'visible_without_exact_entity')
        self.assertFalse(last['current_state_available'])
        self.assertEqual(last['observed']['x'],entity['x'])
        self.assertNotIn('dead',last)

    def test_garrison_host_identity_is_binding_and_host_geometry_is_input(self):
        view=project(row())
        view['own_ui_status']=[dict(position=[1,2],in_building=True,hold_entity_id=10001,
            holder=dict(kind='building',blueprint='building',position=[10,20]))]
        a=neural_bytes(view);view['own_ui_status'][0]['hold_entity_id']=99999
        self.assertEqual(a,neural_bytes(view))
        view['own_ui_status'][0]['holder']['position'][0]+=10
        self.assertNotEqual(a,neural_bytes(view))

    def test_hidden_individual_garrison_pose_does_not_enter_actor_frame(self):
        original=row();view=project(original);aux=original['own_auxiliary'];squad=aux['squads'][0]
        view['own_ui_status']=[dict(id=squad['id'],in_building=True,
            holder=dict(kind='building',blueprint='hq_mp',position=[10,20]))]
        altered=copy.deepcopy(original)
        for e in altered['entities']:
            if e['id'] in squad['entity_ids']:e.update(x=9999,y=8888,z=-7777)
        a=encode_frame(original,aux['observer_player_id'],192,view=view)
        b=encode_frame(altered,aux['observer_player_id'],192,view=view)
        for field in ('features','scalar','blueprints','present','actor_types'):
            self.assertTrue(np.array_equal(a[field],b[field]),field)
        self.assertIn(('squad',squad['id']),a['keys'])
    def test_authored_terrain_all_samples_and_region_geometry(self):
        from fresh_start_20261006_trial.evaluation.player_terrain_v23 import load,BINDING
        identity,encoded=load()
        manifest=json.loads(BINDING.read_bytes())
        with np.load(manifest['asset'],allow_pickle=False) as archive:
            expected=archive['height'].reshape(-1)
        data,receipt=encoded['public_height_static']
        restored=(data['features'][:,:20].reshape(-1)[:len(expected)]*128)
        self.assertTrue(np.array_equal(expected,restored))
        self.assertEqual(receipt['dropped_source_samples'],0)
        self.assertEqual(encoded['public_regions_static'][1]['encoded_source_samples'],57344)
        self.assertFalse(identity['current_dynamic_state_available'])
    def test_actual_ack_complete_public_map_and_no_editor_owner(self):
        v=project(row())
        self.assertEqual(len(v['public_map_points']),21)
        self.assertEqual(sum(p['kind']=='victory' for p in v['public_map_points']),3)
        self.assertGreater(len(v['initial_scenery']),3000)
        self.assertTrue(all(p['runtime_entity_id'] is None and not p['current_ownership_available'] for p in v['public_map_points']))
        self.assertFalse(v['coverage']['all_player_visible_information_certified'])
        self.assertNotIn('source_initial_owner_id',json.dumps(v))

    def test_hidden_truth_internal_hp_and_global_diagnostics_invariant(self):
        a=row();b=copy.deepcopy(a)
        b['winner_team']=123456;b['population']=99999;b['local_team']=12
        for e in b['entities']:e['health']=987654;e['health_max']=999999
        b['entities'].append(dict(id=99999999,owner_id=1001,blueprint='hidden_enemy_probe',x=1,y=2,z=3,health=100))
        self.assertEqual(neural_bytes(project(a)),neural_bytes(project(b)))

    def test_authentication_not_declaration(self):
        r=row();r['own_auxiliary']['resources']['manpower']+=1
        with self.assertRaisesRegex(ValueError,'actual ACK'):project(r)

    def test_bindings_are_not_numerical_neural_features(self):
        v=project(row());a=neural_bytes(v)
        v['episode_token']='unrelated-test-token';v['observer_player_id']+=10
        # Change the owner identifier coherently, preserving the public role.
        for e in v['current_entities']:
            if e.get('owner_id')==1003:e['owner_id']=1013
            e['id']+=10000000
        for s in v['own_squads']:s['id']+=10000000
        self.assertEqual(a,neural_bytes(v))

    def test_no_192_fact_limit_and_public_state_affects_input(self):
        v=project(row());domains,receipt=compile_view(v)
        self.assertGreater(len(domains['initial_scenery']['features']),192)
        self.assertTrue(all(d['encoded_leaf_count']==d['admitted_leaf_count'] and d['dropped_leaf_count']==0 for d in receipt['domains'].values()))
        a=neural_bytes(v);v['own_hud']['public_vp']['teams'][0]['tickets']-=1
        self.assertNotEqual(a,neural_bytes(v))
        a=neural_bytes(v);v['public_map_points'][6]['position'][0]+=1
        self.assertNotEqual(a,neural_bytes(v))

    def test_causal_memory_and_no_future_replay(self):
        r=row();a=r['own_auxiliary'];p=PlayerView(map_name='across_the_rhine_2v2',observer=1003,episode_token=a['resource_callback_token'])
        p.project(r)
        with self.assertRaisesRegex(ValueError,'noncausal'):p.project(r)
        with self.assertRaisesRegex(ValueError,'episode token'):PlayerView(map_name='across_the_rhine_2v2',observer=1003,episode_token='wrong').project(r)

    def test_partial_candidate_cannot_be_released(self):
        with self.assertRaisesRegex(ValueError,'not proved'):require_complete_player_view_release({})

    def test_own_invisible_helper_never_changes_semantics_or_frame(self):
        a=row();b=copy.deepcopy(a)
        # OWN is not a render permission. Appending any number or position of
        # the actual unpacked invisible helper must not change centre/counts,
        # token order, action candidates or the semantic domain lengths.
        b['entities']=[e for e in b['entities'] if 'retreat_point_actual' not in e.get('blueprint','')]
        for i in range(50):
            b['entities'].append(dict(id=90000000+i,owner_id=1003,blueprint='retreat_point_actual_mp',
                x=10000+i,y=-999,z=10000,is_building=True,health=123456,health_max=123456))
        va=project(a);vb=project(b)
        self.assertEqual(neural_bytes(va),neural_bytes(vb))
        aa=encode_frame(a,1003,192,view=va);bb=encode_frame(b,1003,192,view=vb)
        for field in ('features','blueprints','present','actor_types','scalar'):
            self.assertTrue(np.array_equal(aa[field],bb[field]),field)
        self.assertEqual(aa['keys'],bb['keys'])

    def test_minimap_only_marker_has_no_actor_or_health(self):
        a=row();b=copy.deepcopy(a)
        identity=99999998
        b['entities'].append(dict(id=identity,owner_id=1003,blueprint='map_entry_point',
            x=40,y=0,z=10,is_building=True,health=123456,health_max=123456))
        v=project(b)
        self.assertFalse(any(e['id']==identity for e in v['current_entities']))
        marker=next(e for e in v['minimap_markers'] if e['id']==identity)
        self.assertNotIn('health',marker)
        self.assertNotEqual(neural_bytes(project(a)),neural_bytes(v))
        frame=encode_frame(b,1003,192,view=v)
        self.assertNotIn(('entity',identity),frame['keys'])

    def test_full_candidate_frame_removes_internal_health(self):
        a=row();b=copy.deepcopy(a)
        for e in b['entities']:e['health']=999999;e['health_max']=1000000
        aa=encode_frame(a,1003,192,view=project(a));bb=encode_frame(b,1003,192,view=project(b))
        for field in ('features','blueprints','present','actor_types','scalar'):
            self.assertTrue(np.array_equal(aa[field],bb[field]),field)
        self.assertTrue(np.all(aa['features'][:,7:9]==0))
        self.assertTrue(np.all(aa['scalar'][14:16]==0))

    def test_public_action_block_survives_scenery_overflow(self):
        r=row();v=project(r)
        # Synthetic native bindings exercise array placement only; this is
        # not a native runtime identity or ownership certificate.
        for i,p in enumerate(v['public_map_points']):p['runtime_entity_id']=900000+i
        frame=encode_frame(r,1003,192,view=v)
        self.assertEqual(frame['public_map_action_coverage']['bound_victory_points'],3)
        self.assertEqual(frame['public_map_action_coverage']['native_bound_points_dropped'],0)
        self.assertEqual(set(frame['public_point_bindings']),set(range(900000,900021)))
        for i,key in enumerate(frame['keys']):
            if key[1] in frame['public_point_bindings']:
                self.assertTrue(frame['present'][i])
                self.assertEqual(frame['actor_types'][i],-1)
                self.assertEqual(frame['features'][i,6],0)


class NativeLuaScopeTests(unittest.TestCase):
    def test_native_ui_getters_never_query_hidden_squads(self):
        path=ROOT/'fresh_start_20261006_trial/scar/test_trial_observer_scar.py'
        spec=importlib.util.spec_from_file_location('view_lua_fixture',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        lua=m.runtime()
        lua.execute('''
          function VPTicker_GetTeamTickers(team) return team==7 and 480 or 475 end
          function Squad_GetPlayerOwner(s) return s==own and model or enemy end
          function Squad_GetBlueprint(s) return s==own and 'conscript_squad_mp' or 'enemy_seen' end
          function BP_GetName(b) return b end
          function Squad_GetHealthPercentage(s) assert(s==own or s==foreign);return .75 end
          function Squad_GetVeterancyRank(s) return 1 end
          function SGroup_CreateIfNotFound(n) return {} end
          function SGroup_Clear(g) for k in pairs(g) do g[k]=nil end end
          function SGroup_Add(g,s) table.insert(g,s) end
          function SGroup_IsIdle(g,all) assert(all==true);return true end
          function Player_GetEntities(p) assert(p==model);return {} end
          function EGroup_CountSpawned(g) return #g end
          function EGroup_GetSpawnedEntityAt(g,i) return g[i] end
          function EGroup_CreateIfNotFound(n) return {} end
          function EGroup_Clear(g) for k in pairs(g) do g[k]=nil end end
          point_rows={{key=3,x=36.93022,z=65.3898},{key=7,x=-50.96996,z=-97.26579},{key=8,x=-4.74219,z=-7.01671}}
          function World_GetStrategyPoints(g,withvp) assert(withvp);for _,p in ipairs(point_rows) do table.insert(g,p) end end
          function Entity_GetPosition(e) return {x=e.x,y=0,z=e.z} end
          ownmember.x=0;ownmember.z=0;seen.x=7;seen.z=9
          function Entity_IsVictoryPoint(e) return true end
          function Entity_IsStrategicPointCapturedBy(e,p) return e.key==8 and p==model end
          function Player_CanSeeEntity(p,e)
            assert(p==model);if e.key then return e.key==8 end;return e~=hidden
          end
          function Player_GetStrategicPointCaptureProgress(p,e)
            assert(p==model and e.key==8,'hidden capture progress query');return .5
          end
          function World_IsInSupply(p,pos) assert(p==model);return pos.x<0 end
          function Misc_GetTerrainHeight(pos) return 22 end
          function World_GetTerritorySectorID(pos) return 42 end
          function Entity_GetGameID(e) return e.id or (11000+e.key) end
          hidden_squad={id=900000,members={hidden}}
          function Player_GetSquads(p) if p==model then return {own} else return {foreign,hidden_squad} end end
          function Squad_GetHealthPercentage(s) assert(s~=hidden_squad,'hidden squad HP query');return .75 end
          function Squad_GetVeterancyRank(s) assert(s~=hidden_squad,'hidden squad veterancy query');return 1 end
          function Squad_GetProductionQueueSize(s) assert(s==own,'foreign queue query');return 0 end
        ''')
        lua.execute((ROOT/'fresh_start_20261006_trial/scar/public_vp_probe_v2/promoter_trial_observer_extension.scar').read_text(encoding='utf8'))
        lua.execute((ROOT/'fresh_start_20261006_trial/scar/player_view_v23.scar').read_text(encoding='utf8'))
        ok,message=m.request(lua)
        self.assertTrue(ok)
        fields=m.fields(message);info=json.loads(bytes.fromhex(fields['aux_information_hex']))
        view=info['domains']['player_view_v23']
        self.assertEqual(len(view['public_points']),3)
        self.assertEqual(len(view['visible_foreign_squads']),1)
        self.assertEqual([p['capture_progress'] for p in view['public_points'] if p['capture_progress_visible']],[.5])
        self.assertEqual(len(view['diagnostic_terrain_reference_not_policy']),3)
        self.assertEqual(view['visible_foreign_squads'][0]['id'],6001)
        self.assertNotIn('queue',view['visible_foreign_squads'][0])
        self.assertEqual(view['own_squads'][0]['ui_health_fraction'],.75)
        self.assertTrue(view['own_squads'][0]['idle'])
        lua.execute('''
          function Player_CanSeeEntity(p,e)
            assert(p==model);if e.key then return e.key==8 end;return e==ownmember
          end
          -- The hidden entity moved in engine truth. Its new position must
          -- never be queried by this collector, even though its old position
          -- is now visible and contains no exact-visible copy of that ID.
          seen.x=888;seen.z=999
          function Entity_GetPosition(e)
            assert(e~=seen and e~=hidden,'hidden current position queried');return {x=e.x,y=0,z=e.z}
          end
          function Player_CanSeePosition(p,pos)
            assert(p==model and pos.x==7 and pos.z==9,'not a historical visible position');return true
          end
        ''')
        ok,message=m.request(lua);self.assertTrue(ok)
        info=json.loads(bytes.fromhex(m.fields(message)['aux_information_hex']))
        checks=info['domains']['player_view_v23']['observed_position_checks']
        self.assertEqual(len(checks),1)
        self.assertEqual(checks[0]['entity_id'],8001)
        self.assertEqual(checks[0]['position'],[7,9])
        self.assertFalse(checks[0]['death_proved'])


if __name__=='__main__':unittest.main()
