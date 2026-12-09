from copy import deepcopy
import json
from pathlib import Path
import unittest
from ..scar import test_trial_observer_scar as fixture
from . import controlled_resources as resources
from . import own_battle_metrics_v2 as metrics

SCAR = Path(__file__).parents[1]/'scar/own_battle_metrics_v2.scar'

def native_fixture():
    lua = fixture.runtime()
    lua.execute('''
      metric_reads={}
      function value(p,n,v) assert(p==model,'foreign stats');table.insert(metric_reads,n);return v end
      function Stats_SoldiersKilled(p) return value(p,'soldier_kills',20) end
      function Stats_InfantryLost(p) return value(p,'infantry_lost',10) end
      function Stats_VehiclesKilled(p) return value(p,'vehicle_kills',3) end
      function Stats_VehiclesLost(p) return value(p,'vehicle_lost',2) end
      function Stats_StructuresKilled(p) return value(p,'building_kills',1) end
      function Stats_BuildingsLost(p) return value(p,'building_lost',0) end
      function Stats_KillsTotal(p) return value(p,'kills',24) end
      function Stats_TotalSquadsLost(p) return value(p,'squads',4) end
    ''')
    lua.execute(SCAR.read_text())
    return lua

def row(lua=None):
    lua = lua or native_fixture()
    ok,msg = fixture.request(lua)
    assert ok
    aux = resources.parse_auxiliary(msg, owner=1003, expected_token='episode-token-exact',
        ack_sequence=42, ack_status='ok', request_points_payload='0,0,0', command_path='command', ack_path='ack')
    return dict(own_auxiliary=aux, world_ticks=100, sample_completed_world_ticks=102, game_state=0), dict(game_time=12.5,row_sequence=1)

class Tests(unittest.TestCase):
    def test_actual_own_getters_and_category_ratios(self):
        lua = native_fixture(); r,f = row(lua)
        x = metrics.observation(r,1003,f)
        self.assertEqual(len(lua.globals().metric_reads),8)
        self.assertEqual(x['resources'],dict(manpower=315.65625,munition=17.25,fuel=5.5))
        self.assertEqual(x['population'],dict(available=True,used=5.0,cap=100.0))
        ratios = metrics.ratios(x['counters'])
        self.assertEqual(ratios['infantry']['ratio'],2)
        self.assertEqual(ratios['vehicles']['ratio'],1.5)
        self.assertIsNone(ratios['buildings']['ratio'])
        self.assertEqual(ratios['buildings']['status'],'ZERO_DENOMINATOR')
        self.assertEqual(x['damage_attribution'],'UNKNOWN')
    def test_missing_getter_unknown_not_zero(self):
        lua=native_fixture();lua.execute('Stats_InfantryLost=nil')
        r,f=row(lua);x=metrics.observation(r,1003,f)
        self.assertFalse(x['counters']['Stats_InfantryLost']['available'])
        self.assertEqual(metrics.ratios(x['counters'])['infantry']['status'],'UNKNOWN')
    def test_throwing_invalid_or_boolean_getter(self):
        for body in ("error('bad')",'return -1','return true','return 0/0','return 1.5'):
            lua=native_fixture();lua.execute('function Stats_VehiclesLost(p) '+body+' end')
            r,f=row(lua)
            self.assertFalse(metrics.observation(r,1003,f)['counters']['Stats_VehiclesLost']['available'])
    def test_other_player_not_queried(self):
        lua=native_fixture(); ok,msg=fixture.request(lua,1001)
        self.assertEqual(len(lua.globals().metric_reads),0)
    def test_role_rejected_before_stats(self):
        lua=native_fixture();lua.execute('model.enabled=true')
        fixture.request(lua)
        self.assertEqual(len(lua.globals().metric_reads),0)
    def test_source_modification_rejected(self):
        r,f=row();r['own_auxiliary']['resources']['fuel']=500
        with self.assertRaises(ValueError):metrics.observation(r,1003,f)
    def test_future_frame_and_wrong_reference(self):
        r,f=row();r['sample_completed_world_ticks']=99
        with self.assertRaises(ValueError):metrics.observation(r,1003,f)
        r,f=row();f['game_time']=13
        with self.assertRaises(ValueError):metrics.observation(r,1003,f)
    def test_no_observations_all_unknown(self):
        s=metrics.ObservationSeries(1003).finish()
        self.assertEqual(s['latest_cumulative_native_ratios']['vehicles']['status'],'UNKNOWN')
        self.assertFalse(s['training_reward_changed'])
    def test_series_retains_full_ack_and_independent_reparse(self):
        r,f=row();s=metrics.ObservationSeries(1003);s.add(r,f);out=s.finish()
        resources.validate_binding(out['records'][0]['original_auxiliary'],1003)
        self.assertEqual(out['observed_interval_native_ratios']['infantry']['status'],'ZERO_DENOMINATOR')
        self.assertEqual(out['observed_interval_native_ratios']['infantry']['kills'],0)
        self.assertEqual(out['latest_cumulative_native_ratios']['infantry']['kills'],20)
    def test_same_clock_duplicate_rejected(self):
        r,f=row();s=metrics.ObservationSeries(1003);s.add(r,f)
        with self.assertRaises(ValueError):s.add(r,f)
    def test_stats_reads_not_active_at_load(self):
        lua=native_fixture();self.assertEqual(len(lua.globals().metric_reads),0)
    def test_known_unknown_regression_stays_unknown(self):
        lua=native_fixture();s=metrics.ObservationSeries(1003)
        r,f=row(lua);s.add(r,f)
        lua.execute('function World_GetGameTime() return 13.5 end;Stats_InfantryLost=nil')
        r,f=row(lua);f['game_time']=13.5;s.add(r,f)
        lua.execute('function World_GetGameTime() return 14.5 end;function Stats_InfantryLost(p) return 5 end')
        r,f=row(lua);f['game_time']=14.5;s.add(r,f)
        out=s.finish()
        self.assertIn('Stats_InfantryLost',out['counter_regressions'])
        self.assertEqual(out['observed_interval_native_ratios']['infantry']['status'],'UNKNOWN')
        self.assertIsNone(out['observed_interval_native_ratios']['infantry']['losses'])

if __name__=='__main__':unittest.main()
