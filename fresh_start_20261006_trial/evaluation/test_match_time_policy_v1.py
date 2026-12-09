import ast
from pathlib import Path
import threading
import unittest

from .match_time_policy_v1 import validate_match_budget, check_match_lifetime, observation_deadline_expired

T = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def test_production_survives_long_wall_elapsed(self):
        budget = validate_match_budget(None, diagnostic_only=False)
        for now in (1801, 3601, 30721, 50001, 10**9):
            check_match_lifetime(0, now, budget, threading.Event())

    def test_finite_production_rejected(self):
        for value in (0, 1800, 3600, float('inf'), float('nan'), True):
            with self.assertRaises(ValueError):
                validate_match_budget(value, diagnostic_only=False)

    def test_diagnostic_still_bounded(self):
        budget = validate_match_budget(1800, diagnostic_only=True)
        check_match_lifetime(0, 1799, budget, threading.Event())
        with self.assertRaisesRegex(ValueError, 'diagnostic match budget'):
            check_match_lifetime(0, 1800, budget, threading.Event())

    def test_diagnostic_invalid_budget(self):
        for value in (None, 0, -1, 3601, float('inf'), float('nan'), True):
            with self.assertRaises(ValueError):
                validate_match_budget(value, diagnostic_only=True)

    def test_stop_guard_remains(self):
        stop = threading.Event(); stop.set()
        with self.assertRaisesRegex(ValueError, 'root stopped'):
            check_match_lifetime(0, 1000000, None, stop)

    def test_outer_deadline_disabled(self):
        for now in (0, 30721, 10**9):
            self.assertFalse(observation_deadline_expired(None, now))

    def test_actual_cohort_command_omits_limits(self):
        source = T/'evaluation/run_reward_cohort_observation_v7.py'
        tree = ast.parse(source.read_text())
        command = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'command')
        from types import SimpleNamespace
        namespace = dict(ENTRY=Path('matcher_v7.py'), CHECKPOINT=Path('checkpoint.pt'),
            CANDIDATE=Path('native_ready.json'), CANDIDATE_SHA='a'*64, COHORT_OUTPUT=Path('cohort'),
            sys=SimpleNamespace(executable='python'))
        exec(compile(ast.Module(body=[command], type_ignores=[]), str(source), 'exec'), namespace)
        argv = namespace['command'](1, 0, SimpleNamespace(device='cpu', seed=1))
        self.assertNotIn('--wall-seconds', argv)
        self.assertNotIn('--batch-wall-seconds', argv)

    def test_new_chain_compiles(self):
        paths = [T/'evaluation'/f'{name}_observation_v7.py' for name in
            ('native_match_reward', 'run_trial_match_reward', 'run_reward_cohort', 'trial_backend')]
        paths += [T/'ops/train_reward_service_observation_v7.py', T/'ops/get_reward_status_observation_v7.py',
                  T/'ops/continuous_consumed_payload_pruner_v10.py']
        for path in paths: compile(path.read_text(), str(path), 'exec')

    def test_journal_failure_still_awaits_all_original_children(self):
        from types import SimpleNamespace
        source = T/'evaluation/run_reward_cohort_observation_v7.py'
        main = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'main')
        final = next(n.finalbody for n in main.body if isinstance(n, ast.Try) and n.finalbody)
        order = []
        class Process:
            returncode = 2
            def __init__(self, name): self.name = name
            def wait(self): order.append('wait:'+self.name); return 2
        class Stream:
            def close(self): order.append('close')
        active = {i: dict(process=Process(str(i)), stdout=Stream(), stderr=Stream(), job={}) for i in (1, 2)}
        def reap():
            order.append('reap')
            raise OSError('injected JOURNAL write failure')
        def event(*args, **kwargs):
            order.append('publish')
            raise OSError('injected summary journal failure')
        namespace = dict(active=active, reap=reap, event=event, jobs=[], queue=[], started=0,
            status='STOPPED_NEW_STARTS_DRAINING', reason='injected', PLAN=(), MAX_NEW_ATTEMPTS=2,
            counts={}, CHECKPOINT_SHA='a'*64, COHORT_OUTPUT=Path('.'), args=SimpleNamespace(seed=1),
            helper=SimpleNamespace(aggregate=lambda *a, **kw:{}))
        with self.assertRaises(OSError):
            exec(compile(ast.Module(body=final, type_ignores=[]), str(source), 'exec'), namespace)
        self.assertEqual(order[:2], ['wait:1', 'wait:2'])
        self.assertEqual(active, {})
        self.assertTrue(namespace['closure_recording_errors'])


if __name__ == '__main__':
    unittest.main()
