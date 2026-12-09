import ast, importlib.util, math, sys, types, unittest
from pathlib import Path
from unittest.mock import patch

T=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('fresh_start_20261006_trial.evaluation.startup_roles_v1',T/'evaluation/startup_roles_v1.py')
roles_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(roles_module)

class Clock:
    def __init__(self):self.tick=0.
    def monotonic(self):return self.tick
    def time(self):return 100.
    def sleep(self,d):self.tick+=d

class RolesTests(unittest.TestCase):
    def run_case(self, rows, *, initial='episode:1', accepted='episode:1', final=None, delayed=False):
        clock=Clock()
        tree=ast.parse((T/'evaluation/native_match_bc_v2_sampling.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fresh_observer')
        env={'time':clock,'math':math,'require':lambda ok,msg:None if ok else (_ for _ in ()).throw(ValueError(msg))}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'actual_frozen_fresh_observer','exec'),env)
        adapter=types.SimpleNamespace(reads=0,states=0)
        def state(s):adapter.states+=1;return adapter.states
        def token(s):return final if s>1 and final is not None else initial
        def read(s):
            adapter.reads+=1
            if delayed:clock.tick+=2.01
            return rows[min(adapter.reads-1,len(rows)-1)]
        adapter._state=state;adapter._observer_token=token;adapter.observer_status=read
        sampling=types.ModuleType('fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling');sampling.fresh_observer=env['fresh_observer']
        commands=types.ModuleType('fresh_start_20261006_trial.evaluation.predicted_commands_bc_v2')
        def verify(players):
            if players!=['SOVIET_AI_OFF','GERMAN_EASY']:raise ValueError('roles changed')
            return {'model_player_id':1003}
        commands.verify_roles=verify
        bootstrap=types.SimpleNamespace(accepted={} if accepted is None else {'session_observer':{'token':accepted}})
        with patch.dict(sys.modules,{sampling.__name__:sampling,commands.__name__:commands}):
            result=roles_module.initial_roles(adapter,object(),bootstrap)
        return result,adapter.reads,clock.tick
    def receipt(self,stamp=100.,token='episode:1',players=None):
        return types.SimpleNamespace(mtime=stamp,token=token,players=players if players is not None else ['SOVIET_AI_OFF','GERMAN_EASY'])
    def test_none_then_current(self):self.assertEqual(self.run_case([None,self.receipt()])[1],2)
    def test_same_receipt_once(self):self.assertEqual(self.run_case([self.receipt()])[1],1)
    def test_stale_then_current(self):self.assertEqual(self.run_case([self.receipt(89),self.receipt()])[1],2)
    def test_future_then_current(self):self.assertEqual(self.run_case([self.receipt(101),self.receipt()])[1],2)
    def test_missing_fails(self):
        with self.assertRaisesRegex(ValueError,'two seconds'):self.run_case([None])
    def test_stale_fails(self):
        with self.assertRaisesRegex(ValueError,'two seconds'):self.run_case([self.receipt(89)])
    def test_future_fails(self):
        with self.assertRaisesRegex(ValueError,'two seconds'):self.run_case([self.receipt(101)])
    def test_nan_fails(self):
        with self.assertRaisesRegex(ValueError,'two seconds'):self.run_case([self.receipt(float('nan'))])
    def test_returned_wrong_token_fails(self):
        with self.assertRaisesRegex(ValueError,'token changed'):self.run_case([self.receipt(token='other')])
    def test_read_crosses_deadline(self):
        with self.assertRaisesRegex(ValueError,'after two-second'):self.run_case([self.receipt()],delayed=True)
    def test_bootstrap_token_mismatch(self):
        with self.assertRaisesRegex(RuntimeError,'bootstrap'):self.run_case([self.receipt()],accepted='other')
    def test_bootstrap_token_missing(self):
        with self.assertRaisesRegex(RuntimeError,'bootstrap'):self.run_case([self.receipt()],accepted=None)
    def test_episode_changed_during_read(self):
        with self.assertRaisesRegex(RuntimeError,'episode changed'):self.run_case([self.receipt()],final='next')
    def test_wrong_roles_fail(self):
        with self.assertRaisesRegex(ValueError,'roles changed'):self.run_case([self.receipt(players=['GERMAN_AI'])])
    def test_wrapper_same_helper_in_original_cleanup(self):
        text=(T/'evaluation/run_trial_match_reward_observation_v10.py').read_text()
        self.assertIn('roles = initial_roles(adapter, session, bootstrap)',text)
        self.assertNotIn('roles = verify_roles(adapter.observer_status(session).players)',text)
        self.assertIn('finally:',text)
        self.assertIn('wall_budget_seconds=args.wall_seconds',text)
        self.assertIn('evaluation/native_match_bc_v2_sampling.py',text)
        self.assertIn('evaluation/startup_roles_v1.py',text)
    def test_formal_algorithms_unchanged(self):
        text=(T/'ops/train_reward_service_observation_v10.py').read_text()
        self.assertIn('learner/reward_tech_v6/train_round_tech.py',text)
        self.assertIn('evaluation/native_match_reward_observation_v9.py',text)
        self.assertIn('evaluation/startup_roles_v1.py',text)

if __name__=='__main__':unittest.main()
