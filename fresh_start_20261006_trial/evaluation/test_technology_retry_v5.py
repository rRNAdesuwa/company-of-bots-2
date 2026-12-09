"""Independent cases for retry reward binding plus inherited masks/native Lua fixtures."""
import importlib.util,sys,unittest,copy
from pathlib import Path
T=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(T.parent),str(T/'learner/reward_tech_v6')]
from fresh_start_20261006_trial.evaluation.technology_v4 import CompletionReward as OldReward
from fresh_start_20261006_trial.evaluation.technology_v5 import CompletionReward,masks
sp=importlib.util.spec_from_file_location('legacy_tech_tests',T/'learner/reward_tech_v6/test_tech.py')
legacy=importlib.util.module_from_spec(sp);sp.loader.exec_module(legacy)
legacy.CompletionReward=CompletionReward
class RetryTests(unittest.TestCase):
 def domain(self,bp='motorpool_mp',progress=None,ident=10,position=None):
  return dict(buildings=[] if progress is None else [dict(id=ident,blueprint=bp,progress=progress,position=position or [40,0])])
 def request(self,r,clock=1,site=None,seq=4,decision=2,bp='motorpool_mp'):
  r.submitted(dict(blueprint=bp,position=site or [10,0]),clock,seq,decision)
 def scenario(self,cls):
  r=cls();r.step(self.domain(),0,{'game_time':0,'row_sequence':0});self.request(r)
  r.step(self.domain(),301,{'game_time':301,'row_sequence':1});self.request(r,302,[40,0],5,3)
  r.step(self.domain(progress=.5),303,{'game_time':303,'row_sequence':2})
  return r.step(self.domain(progress=1),304,{'game_time':304,'row_sequence':3})
 def test_actual_old_defect_and_retry_fixed(self):
  self.assertEqual(self.scenario(OldReward),[])
  ev=self.scenario(CompletionReward);self.assertEqual(len(ev),1);self.assertEqual(ev[0]['reward'],.075)
  self.assertEqual(ev[0]['request']['position'],[40,0]);self.assertEqual(ev[0]['request']['receipt_sequence'],5)
  self.assertEqual(ev[0]['building_ids'],[10]);self.assertEqual(ev[0]['observed_construction_start'][0]['request'],ev[0]['request'])
 def test_old_started_building_stays_bound_when_later_request_changes(self):
  r=CompletionReward();r.step(self.domain(),0,{});self.request(r)
  r.step(self.domain(progress=.2,position=[10,0]),2,{})
  self.request(r,303,[40,0],5,3)
  ev=r.step(self.domain(progress=1,position=[10,0]),304,{})
  self.assertEqual(ev[0]['request']['position'],[10,0]);self.assertEqual(ev[0]['request']['receipt_sequence'],4)
 def test_new_ack_and_completed_id_never_substitutes_observed_start(self):
  r=CompletionReward();r.step(self.domain(),0,{});self.request(r,1,[40,0])
  r.step(self.domain(progress=.2,ident=10),2,{})
  self.assertEqual(r.step(self.domain(progress=1,ident=11),3,{}),[])
 def test_ack_without_progress_is_zero(self):
  r=CompletionReward();r.step(self.domain(),0,{});self.request(r,1,[40,0])
  self.assertEqual(r.step(self.domain(progress=1),2,{}),[])
 def test_original_request_is_snapshot(self):
  r=CompletionReward();r.step(self.domain(),0,{})
  p=dict(blueprint='motorpool_mp',position=[40,0]);r.submitted(p,1,4,2);p['position'][0]=99
  r.step(self.domain(progress=.2),2,{});self.assertEqual(r.step(self.domain(progress=1),3,{})[0]['request']['position'],[40,0])
 def test_exact_stage_budget_and_rebuild_once(self):
  r=CompletionReward();r.step(self.domain(),0,{})
  rewards=[]
  for n,(bp,amount)in enumerate([('motorpool_mp',.075),('tank_depot_mp',.125)]):
   clock=1+n*5;self.request(r,clock,[40,0],4+n,2+n,bp)
   r.step(self.domain(bp,.3,10+n),clock+1,{})
   rewards+=r.step(self.domain(bp,1,10+n),clock+2,{})
   self.assertEqual(r.step(self.domain(bp,1,30+n),clock+3,{}),[])
  self.assertAlmostEqual(sum(e['reward']for e in rewards),.2)
 def test_regressing_request_is_rejected(self):
  r=CompletionReward();self.request(r)
  with self.assertRaises(ValueError):self.request(r)
 def test_masks_are_byte_equivalent(self):
  from fresh_start_20261006_trial.evaluation.technology_v4 import masks as old
  d=dict(proposals=[dict(actor_id=10)],busy_actor_ids=[],threatened_actor_ids=[],buildings=[])
  a=(d,[('squad',10)],4,{10:dict(clock=1,blueprint='motorpool_mp')},2)
  self.assertEqual(masks(*a),old(*a))

class ControlBindingTests(unittest.TestCase):
 def test_completion_event_passes_actual_service_validator(self):
  sp=importlib.util.spec_from_file_location('candidate_service_validator',T/'ops/train_reward_service_observation_v11.py');mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
  events=RetryTests().scenario(CompletionReward);self.assertTrue(mod.valid_completion(events[0]))
  wrong=copy.deepcopy(events[0]);wrong['observed_construction_start'][0]['clock']=wrong['request']['clock'];self.assertFalse(mod.valid_completion(wrong))
 def test_runtime_is_only_reward_binding_change(self):
  old=(T/'evaluation/native_match_reward_observation_v9.py').read_text();new=(T/'evaluation/native_match_reward_observation_v10.py').read_text();self.assertEqual(new.replace('technology_v5','technology_v4'),old)
 def test_wrapper_and_service_include_actual_new_reward_pin(self):
  import ast
  wp=T/'evaluation/run_trial_match_reward_observation_v11.py';tree=ast.parse(wp.read_text());assign=next(n for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='REQUIRED_NEW_SOURCES'for t in n.targets));required=ast.literal_eval(assign.value)
  for name in ['evaluation/technology_v5.py','evaluation/native_match_reward_observation_v10.py','ops/train_reward_service_observation_v11.py']:self.assertIn(name,required)
  self.assertIn("'evaluation/technology_v5.py'",(T/'ops/train_reward_service_observation_v11.py').read_text())
 def test_pruner_transaction_is_unchanged_except_exact_version_identity(self):
  a=(T/'ops/continuous_consumed_payload_pruner_v13.py').read_text();b=(T/'ops/continuous_consumed_payload_pruner_v14.py').read_text()
  b=b.replace('continuous_consumed_payload_pruner_v14','continuous_consumed_payload_pruner_v13').replace('continuous_consumed_payload_pruner_source_v14','continuous_consumed_payload_pruner_source_v13').replace('new_reward_training_service_v11_observation','new_reward_training_service_v10_observation').replace('train_reward_service_observation_v11.py','train_reward_service_observation_v10.py');self.assertEqual(a,b)
 def test_unlimited_match_and_existing_learner_unchanged(self):
  wrapper=(T/'evaluation/run_trial_match_reward_observation_v11.py').read_text();service=(T/'ops/train_reward_service_observation_v11.py').read_text()
  self.assertIn('match_time_limit_seconds=args.wall_seconds',wrapper);self.assertIn('match_time_limit_seconds=None',service)
  self.assertIn("CODE / 'learner/reward_tech_v6/train_round_tech.py'",service)

def suite():
 s=unittest.TestSuite()
 for cls in (legacy.PolicyTests,legacy.RewardTests,legacy.LuaTests,RetryTests,ControlBindingTests):s.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
 return s
if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=2).run(suite());raise SystemExit(not result.wasSuccessful())
