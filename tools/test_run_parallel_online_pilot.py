"""Offline process mocks: no game, CUDA model or training process is launched."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).with_name('run_parallel_online_pilot.py')
spec = importlib.util.spec_from_file_location('parallel_online_under_test', SOURCE)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class Process:
    def __init__(self, harness, command, number):
        self.harness, self.command, self.number = harness, command, number
        self.pid, self.returncode = 20000 + number, None
        self.remaining = harness.delays.get(number, 2)
        self.output = Path(command[command.index('--out') + 1])
        self.checkpoint = Path(command[command.index('--checkpoint') + 1])
        self.expected_sha = pilot.sha(self.checkpoint)

    def finish(self):
        if self.returncode is not None:
            return
        h = self.harness
        self.returncode = h.exits.get(self.number, 0)
        dump(self.output / 'report.json', {'ok': h.report_ok.get(self.number, True),
            'checkpoint_sha256': self.expected_sha, 'terminal': {'team_tickers': [0, 500]}})
        dump(self.output / 'online_rollout.json', {'valid_for_update': h.rollout_valid.get(self.number, True),
            'behavior_checkpoint_sha256': self.expected_sha, 'reward_total': 10, 'steps': [{}, {}]})
        h.events.append(('finish', self.number))
        if h.on_finish:
            h.on_finish(self)

    def poll(self):
        if self.returncode is None:
            self.remaining -= 1
            if self.remaining <= 0:
                self.finish()
        return self.returncode

    def wait(self):
        self.harness.events.append(('wait', self.number))
        self.finish()
        return self.returncode

    def terminate(self):
        pytest.fail('a healthy peer must never be terminated')

    def kill(self):
        pytest.fail('a healthy peer must never be killed')


class Harness:
    def __init__(self, tmp_path):
        self.base = tmp_path
        self.out, self.instances = tmp_path / 'out', tmp_path / 'instances'
        self.inputs = tmp_path / 'inputs'; self.inputs.mkdir()
        self.exe, self.checkpoint, self.catalogue = [self.inputs / n for n in ('runtime.exe', 'source.pt', 'catalogue.json')]
        self.exe.write_bytes(b'mocked immutable runtime')
        self.checkpoint.write_bytes(b'original checkpoint must survive')
        self.catalogue.write_text('{}', encoding='utf-8')
        self.repo = tmp_path / 'mock_repo'
        self.learner_source = self.repo / 'src/promoter_coh2/online_learner.py'
        self.learner_entry = self.repo / 'tools/update_online_policy.py'
        for path in (self.learner_source, self.learner_entry):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# offline mock source identity only\n', encoding='utf-8')
        self.original = self.checkpoint.read_bytes()
        self.processes, self.events = [], []
        self.delays, self.exits, self.report_ok, self.rollout_valid = {}, {}, {}, {}
        self.launch_error_at, self.on_finish, self.on_update = None, None, None
        self.update_exit = 0

    def argv(self, *extra):
        return ['--exe', str(self.exe), '--checkpoint', str(self.checkpoint),
            '--catalogue', str(self.catalogue), '--out', str(self.out),
            '--instance-root', str(self.instances), '--iterations', '1', *extra]

    def popen(self, command, **kwargs):
        number = len(self.processes)
        if number == self.launch_error_at:
            self.events.append(('launch_error', number))
            raise OSError('mocked second launch failure')
        assert kwargs['stdin'] == pilot.subprocess.DEVNULL
        assert kwargs['env']['COH2TRAIN_PYTHON'] == pilot.sys.executable
        assert kwargs['stdout'].writable() and kwargs['stderr'].writable()
        process = Process(self, list(command), number)
        self.processes.append(process)
        self.events.append(('start', number))
        return process

    def run(self, command, **kwargs):
        # Learner must not overlap any member of its rollout batch.
        assert all(p.returncode is not None for p in self.processes)
        self.events.append(('update', len(self.processes)))
        output = Path(command[command.index('--out') + 1])
        output.mkdir(parents=True, exist_ok=False)
        (output / 'policy.pt').write_bytes(b'new independent policy')
        (output / 'critic.pt').write_bytes(b'new critic')
        dump(output / 'update_report.json', {'status': 'updated', 'optimizer_steps': 3, 'raw_reward_sum': 20})
        if self.on_update:
            self.on_update()
        return SimpleNamespace(returncode=self.update_exit)

    def status(self):
        return pilot.read(self.out / 'status.json')


@pytest.fixture
def harness(tmp_path, monkeypatch):
    h = Harness(tmp_path)
    monkeypatch.setattr(pilot, 'WS', tmp_path / 'workspace')
    monkeypatch.setattr(pilot, 'REPO', h.repo)
    monkeypatch.setattr(pilot, 'certificate_preflight', lambda: {'certificate_sha256': 'mock-only'})
    monkeypatch.setattr(pilot.subprocess, 'Popen', h.popen)
    monkeypatch.setattr(pilot.subprocess, 'run', h.run)
    monkeypatch.setattr(pilot.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    monkeypatch.setattr(pilot.time, 'sleep', lambda _: None)
    return h


@pytest.mark.parametrize('kind', ['equal', 'nested', 'nested_reverse', 'normalized_alias'])
def test_equal_nested_and_normalized_alias_paths_rejected(tmp_path, kind):
    parent = tmp_path / 'instance'
    pairs = {'equal': [parent, parent], 'nested': [parent, parent / 'child'],
        'nested_reverse': [parent / 'child', parent],
        'normalized_alias': [parent, parent / 'child' / '..']}
    with pytest.raises(ValueError, match='disjoint'):
        pilot.separate_paths(pairs[kind])


def test_separate_sibling_paths_allowed(tmp_path):
    paths = [tmp_path / 'worker_00', tmp_path / 'worker_01']
    assert pilot.separate_paths(paths) == [p.resolve() for p in paths]


@pytest.mark.parametrize('nested', [False, True])
def test_main_rejects_overlapping_roots_before_any_mutation(harness, nested):
    h = harness; instance = h.out / 'child' if nested else h.out
    with pytest.raises(ValueError, match='disjoint'):
        pilot.main(h.argv('--instance-root', str(instance)))
    assert not h.out.exists() and not h.processes


def test_existing_owner_lock_rejected_without_launch_or_removal(harness):
    h = harness; h.instances.mkdir()
    owner = {'pid': 999, 'token': 'existing-owner', 'out': 'different experiment'}
    dump(h.instances / 'ONLINE_OWNER.lock', owner)
    with pytest.raises(FileExistsError):
        pilot.main(h.argv())
    assert not h.processes
    assert pilot.read(h.instances / 'ONLINE_OWNER.lock') == owner


def test_peer_failure_waits_for_healthy_game_and_never_updates(harness):
    h = harness; h.exits[0] = 7; h.delays.update({0: 1, 1: 8})
    with pytest.raises(RuntimeError, match='worker 0'):
        pilot.main(h.argv())
    assert [e for e in h.events if e[0] == 'finish'] == [('finish', 0), ('finish', 1)]
    assert not any(e[0] == 'update' for e in h.events)
    assert h.status()['phase'] == 'failed'
    assert not (h.instances / 'ONLINE_OWNER.lock').exists()
    assert h.checkpoint.read_bytes() == h.original


def test_second_launch_exception_waits_for_first_game(harness):
    h = harness; h.launch_error_at = 1; h.delays[0] = 100
    with pytest.raises(OSError, match='second launch failure'):
        pilot.main(h.argv())
    assert h.events == [('start', 0), ('launch_error', 1), ('wait', 0), ('finish', 0)]
    assert (h.processes[0].output / 'report.json').is_file()
    assert h.status()['phase'] == 'failed'
    assert not (h.instances / 'ONLINE_OWNER.lock').exists()


def test_both_complete_then_update_then_comparison_with_private_paths(harness):
    h = harness; h.delays.update({0: 6, 1: 2})
    assert pilot.main(h.argv()) == 0
    relevant = [e for e in h.events if e[0] in ('start', 'finish', 'update')]
    update_pos = relevant.index(('update', 2))
    assert all(relevant.index(('finish', i)) < update_pos for i in (0, 1))
    assert all(relevant.index(('start', i)) > update_pos for i in (2, 3))
    assert sum(e[0] == 'update' for e in relevant) == 1
    assert h.checkpoint.read_bytes() == h.original
    assert h.status()['phase'] == 'completed'
    assert [worker['exit_code'] for worker in h.status()['active_workers']] == [0, 0]
    assert h.status()['source_sha256'] == {str(p.resolve()): pilot.sha(p)
        for p in (SOURCE, h.learner_source, h.learner_entry)}
    assert not (h.instances / 'ONLINE_OWNER.lock').exists()
    for i, proc in enumerate(h.processes):
        command = proc.command
        private_instance = Path(command[command.index('--battle-root') + 1])
        assert private_instance == h.instances / f'worker_{i % 2:02d}'
        assert command[command.index('--device') + 1] == 'cuda'
        assert command[command.index('--online-worker-id') + 1] == str(i % 2)
    assert h.processes[0].output != h.processes[1].output
    assert h.processes[2].checkpoint == h.checkpoint
    assert h.processes[3].checkpoint == h.out / 'update_01/policy.pt'
    comparison_seeds = [p.command[p.command.index('--seed') + 1] for p in h.processes[2:]]
    assert comparison_seeds[0] == comparison_seeds[1]


@pytest.mark.parametrize('invalid', ['report', 'rollout'])
def test_zero_exit_without_verified_rollout_does_not_update(harness, invalid):
    h = harness
    (h.report_ok if invalid == 'report' else h.rollout_valid)[0] = False
    with pytest.raises(RuntimeError, match='verified complete rollout'):
        pilot.main(h.argv())
    assert all(p.returncode == 0 for p in h.processes)
    assert not any(e[0] == 'update' for e in h.events)


def test_stop_during_one_game_waits_for_both_and_skips_update(harness):
    h = harness; h.delays.update({0: 1, 1: 8})
    h.on_finish = lambda process: (h.out / 'STOP').touch() if process.number == 0 else None
    assert pilot.main(h.argv()) == 0
    assert len(h.processes) == 2 and all(p.returncode == 0 for p in h.processes)
    assert not any(e[0] == 'update' for e in h.events)
    assert h.status()['phase'] == 'stopped_at_game_boundary'
    assert h.checkpoint.read_bytes() == h.original


def test_stop_during_learner_finishes_update_but_skips_comparison(harness):
    h = harness; h.on_update = lambda: (h.out / 'STOP').touch()
    assert pilot.main(h.argv()) == 0
    assert len(h.processes) == 2
    assert h.status()['phase'] == 'stopped_at_game_boundary'
    assert h.status()['updates'][0]['optimizer_steps'] == 3
    assert h.checkpoint.read_bytes() == h.original


def test_source_checkpoint_mutation_during_rollout_rejected_after_peer_finishes(harness):
    h = harness
    h.on_finish = lambda process: h.checkpoint.write_bytes(b'bad source mutation') if process.number == 0 else None
    with pytest.raises(ValueError, match='behavior checkpoint changed'):
        pilot.main(h.argv())
    assert all(p.returncode == 0 for p in h.processes)
    assert not any(e[0] == 'update' for e in h.events)
    assert h.status()['phase'] == 'failed'


def test_source_checkpoint_mutation_by_learner_rejected(harness):
    h = harness; h.on_update = lambda: h.checkpoint.write_bytes(b'bad learner mutation')
    with pytest.raises(ValueError, match='learner input checkpoint changed'):
        pilot.main(h.argv())
    assert len(h.processes) == 2
    assert h.status()['phase'] == 'failed'


def test_failed_learner_never_starts_comparison(harness):
    h = harness; h.update_exit = 9
    with pytest.raises(RuntimeError, match='learner exited 9'):
        pilot.main(h.argv())
    assert len(h.processes) == 2 and h.checkpoint.read_bytes() == h.original


def test_learner_source_mutation_during_rollout_blocks_update(harness):
    h = harness
    h.on_finish = lambda process: h.learner_source.write_text('# changed\n') if process.number == 0 else None
    with pytest.raises(ValueError, match='experiment source .* changed'):
        pilot.main(h.argv())
    assert len(h.processes) == 2 and all(p.returncode == 0 for p in h.processes)
    assert not any(e[0] == 'update' for e in h.events)
    assert h.status()['phase'] == 'failed'


def test_learner_entry_mutation_during_update_blocks_comparison(harness):
    h = harness; h.on_update = lambda: h.learner_entry.write_text('# changed\n')
    with pytest.raises(ValueError, match='experiment source .* changed'):
        pilot.main(h.argv())
    assert len(h.processes) == 2 and h.status()['phase'] == 'failed'


def test_preflight_is_read_only_and_launches_nothing(harness):
    h = harness
    assert pilot.main(h.argv('--preflight-only')) == 0
    assert not h.out.exists() and not h.instances.exists() and not h.processes


def test_changed_lock_owner_is_not_unlinked(harness):
    h = harness
    other_owner = {'pid': 777, 'token': 'replacement'}
    h.on_update = lambda: dump(h.instances / 'ONLINE_OWNER.lock', other_owner)
    assert pilot.main(h.argv()) == 0
    assert pilot.read(h.instances / 'ONLINE_OWNER.lock') == other_owner
