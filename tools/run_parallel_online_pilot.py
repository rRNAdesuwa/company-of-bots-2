"""Two isolated live rollout workers and a synchronous single-GPU PPO learner.

Uses new directories, exact packaged runtime, and bounded iterations. Existing
spectator collection is neither resumed nor modified. A STOP file is honored
between completed games; it never interrupts a healthy match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

WS = Path(__file__).absolute().parents[1]
REPO = WS / 'moved/C/Users/rRNA/Documents/ChatGPT/Promoter'
sys.path.insert(0, str(REPO / 'src'))
from promoter_coh2.atomic_json import write_json


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def certificate_preflight():
    from importlib.util import spec_from_file_location, module_from_spec
    gate_spec = spec_from_file_location('online_certificate_gate', REPO / 'tools/training_expansion_gate.py')
    gate = module_from_spec(gate_spec); gate_spec.loader.exec_module(gate)
    return gate.certificate_gate()


def require_unchanged(path, expected_sha256, description):
    if sha(path) != expected_sha256:
        raise ValueError(f'{description} changed')


def require_sources_unchanged(sources):
    for path, expected in sources.items():
        require_unchanged(path, expected, f'experiment source {path}')


def separate_paths(paths):
    paths = [Path(p).resolve() for p in paths]
    for i, left in enumerate(paths):
        for right in paths[i+1:]:
            if left == right or left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError('worker output/instance directories must be disjoint')
    return paths


def live_batch(args, root, checkpoints, iteration, seeds, status):
    root.mkdir(parents=True, exist_ok=False)
    outputs = separate_paths([root / f'worker_{i:02d}' for i in range(2)])
    instances = separate_paths([args.instance_root / f'worker_{i:02d}' for i in range(2)])
    # Freeze both behavior identities before starting either process. A later
    # mutation must fail closed, never become a new accepted baseline.
    checkpoint_specs = [{'path': Path(path).resolve(), 'sha256': sha(path)} for path in checkpoints]
    processes, streams, specs = [], [], []
    for volume in (args.out, args.instance_root):
        if shutil.disk_usage(volume).free < 12 * 1024**3:
            raise OSError('12 GiB disk reserve reached before starting a new game')
    if sha(args.exe) != status['exe_sha256']:
        raise ValueError('runtime EXE changed')
    try:
        for worker in range(2):
            checkpoint = checkpoint_specs[worker]['path']
            require_unchanged(checkpoint, checkpoint_specs[worker]['sha256'], 'behavior checkpoint')
            command = [str(args.exe), '--evaluate-model', '--checkpoint', str(checkpoint),
                '--catalogue', str(args.catalogue), '--out', str(outputs[worker]),
                '--battle-root', str(instances[worker]), '--tickets', '500', '--speed', str(args.speed),
                '--max-seconds', str(args.max_seconds), '--temperature', '1.5',
                '--ability-argument-temperature', '0', '--seed', str(seeds[worker]),
                '--command-timeout', '3', '--device', 'cuda', '--poll-interval', '0',
                '--online-rollout', '--online-iteration', str(iteration), '--online-worker-id', str(worker)]
            out = (root / f'worker_{worker:02d}.stdout.log').open('xb')
            err = (root / f'worker_{worker:02d}.stderr.log').open('xb')
            streams.extend([out, err])
            env = {**os.environ, 'COH2TRAIN_PYTHON': sys.executable}
            proc = subprocess.Popen(command, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            processes.append(proc)
            specs.append({'worker': worker, 'launcher_pid': proc.pid, 'command': command,
                          'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_specs[worker]['sha256'],
                          'out': str(outputs[worker]), 'battle_root': str(instances[worker])})
        write_json(root / 'launch.json', {'schema': 'coh2-parallel-online-launch-v1',
            'exe_sha256': status['exe_sha256'], 'workers': specs, 'started_at': time.time(),
            'policy_seed_only_engine_seed_uncontrolled': True})
        while any(p.poll() is None for p in processes):
            status.update(active_batch=str(root), active_workers=[{**s, 'exit_code': p.poll()}
                for p, s in zip(processes, specs)], updated_at=time.time())
            write_json(args.out / 'status.json', status)
            time.sleep(2)
        status.update(active_workers=[{**s, 'exit_code': p.poll()}
            for p, s in zip(processes, specs)], updated_at=time.time())
        write_json(args.out / 'status.json', status)
        result = []
        for proc, spec in zip(processes, specs):
            require_unchanged(spec['checkpoint'], spec['checkpoint_sha256'], 'behavior checkpoint')
            report = read(Path(spec['out']) / 'report.json')
            rollout = read(Path(spec['out']) / 'online_rollout.json')
            if (proc.returncode != 0 or report.get('ok') is not True
                    or rollout.get('valid_for_update') is not True
                    or report.get('checkpoint_sha256') != spec['checkpoint_sha256']
                    or rollout.get('behavior_checkpoint_sha256') != spec['checkpoint_sha256']):
                raise RuntimeError(f'worker {spec["worker"]} did not produce a verified complete rollout')
            result.append({**spec, 'exit_code': proc.returncode,
                           'rollout': str(Path(spec['out']) / 'online_rollout.json'),
                           'reward_total': rollout['reward_total'], 'steps': len(rollout['steps']),
                           'terminal_tickers': report['terminal'].get('team_tickers')})
        write_json(root / 'completed.json', {'ok': True, 'workers': result, 'finished_at': time.time()})
        return result
    finally:
        # Never abandon an already launched healthy game because its peer failed.
        for proc in processes:
            proc.wait()
        for stream in streams:
            stream.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--catalogue', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--instance-root', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=2)
    p.add_argument('--speed', type=float, default=8)
    p.add_argument('--max-seconds', type=int, default=1200)
    p.add_argument('--seed', type=int, default=20260923)
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args(argv)
    for name in ('exe', 'checkpoint', 'catalogue', 'out', 'instance_root'):
        setattr(args, name, getattr(args, name).resolve())
    if not 1 <= args.iterations <= 2:
        p.error('this bounded pilot supports one or two updates only')
    separate_paths([args.out, args.instance_root, WS / 'game'])
    if args.instance_root.drive.casefold() != (WS / 'game').drive.casefold():
        p.error('private instances must share the game asset volume for immutable SGA hardlinks')
    for path in (args.exe, args.checkpoint, args.catalogue):
        if not path.is_file():
            raise FileNotFoundError(path)
    certificate = certificate_preflight()
    initial = {'schema': 'coh2-parallel-online-pilot-v1', 'pid': os.getpid(),
        'exe': str(args.exe), 'exe_sha256': sha(args.exe), 'initial_checkpoint': str(args.checkpoint),
        'initial_checkpoint_sha256': sha(args.checkpoint), 'catalogue_sha256': sha(args.catalogue),
        'source_sha256': {str(path.resolve()): sha(path) for path in (
            Path(__file__), REPO / 'tools/update_online_policy.py',
            REPO / 'src/promoter_coh2/online_learner.py')},
        'workers': 2, 'maximum_policy_updates': args.iterations, 'certificate': certificate,
        'casualty_weight': 0, 'spectator_collection_resumed': False,
        'policy_seed_only_engine_seed_uncontrolled': True, 'phase': 'preflight', 'started_at': time.time()}
    if args.preflight_only:
        print(json.dumps(initial, ensure_ascii=False)); return 0
    args.out.mkdir(parents=True, exist_ok=False)
    args.instance_root.mkdir(parents=True, exist_ok=True)
    lock = args.instance_root / 'ONLINE_OWNER.lock'
    token = {'pid': os.getpid(), 'token': uuid.uuid4().hex, 'out': str(args.out)}
    with lock.open('x', encoding='utf-8') as stream:
        json.dump(token, stream)
    status = dict(initial)
    checkpoint, critic = args.checkpoint, None
    try:
        for iteration in range(args.iterations):
            require_unchanged(args.checkpoint, initial['initial_checkpoint_sha256'], 'initial checkpoint')
            if (args.out / 'STOP').exists():
                status['phase'] = 'stopped_at_game_boundary'; return 0
            status.update(phase='rollout', iteration=iteration)
            games = live_batch(args, args.out / f'iteration_{iteration:02d}', [checkpoint]*2,
                iteration, [args.seed+iteration*2+i for i in range(2)], status)
            if (args.out / 'STOP').exists():
                status['phase'] = 'stopped_at_game_boundary'; return 0
            status['phase'] = 'updating'; write_json(args.out / 'status.json', status)
            update_dir = args.out / f'update_{iteration+1:02d}'
            command = [sys.executable, str(REPO / 'tools/update_online_policy.py'),
                '--checkpoint', str(checkpoint), '--rollouts', *[g['rollout'] for g in games],
                '--out', str(update_dir), '--device', 'cuda', '--gamma-per-second', '.99', '--seed', str(args.seed)]
            if critic is not None:
                command += ['--critic', str(critic)]
            learner_input_sha256 = sha(checkpoint)
            require_sources_unchanged(initial['source_sha256'])
            with (args.out / f'update_{iteration+1:02d}.stdout.log').open('xb') as stdout, \
                 (args.out / f'update_{iteration+1:02d}.stderr.log').open('xb') as stderr:
                completed = subprocess.run(command, stdout=stdout, stderr=stderr,
                    stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            require_sources_unchanged(initial['source_sha256'])
            require_unchanged(checkpoint, learner_input_sha256, 'learner input checkpoint')
            require_unchanged(args.checkpoint, initial['initial_checkpoint_sha256'], 'initial checkpoint')
            if completed.returncode != 0:
                raise RuntimeError(f'learner exited {completed.returncode}')
            report = read(update_dir / 'update_report.json')
            status.setdefault('updates', []).append({'directory': str(update_dir), 'status': report['status'],
                'optimizer_steps': report['optimizer_steps'], 'raw_reward_sum': report['raw_reward_sum']})
            if report['status'] != 'updated':
                status['phase'] = report['status']; return 0
            checkpoint, critic = update_dir / 'policy.pt', update_dir / 'critic.pt'
        if (args.out / 'STOP').exists():
            status['phase'] = 'stopped_at_game_boundary'; return 0
        status['phase'] = 'comparison'
        # These two games are evaluation only, never passed to the learner.
        status['comparison'] = live_batch(args, args.out / 'comparison', [args.checkpoint, checkpoint],
            args.iterations, [args.seed+100]*2, status)
        require_unchanged(args.checkpoint, initial['initial_checkpoint_sha256'], 'initial checkpoint')
        status.update(phase='completed', final_checkpoint=str(checkpoint), final_checkpoint_sha256=sha(checkpoint))
        return 0
    except Exception as exc:
        status.update(phase='failed', failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        status.update(finished_at=time.time(), updated_at=time.time())
        write_json(args.out / 'status.json', status)
        if lock.resolve().is_relative_to(args.instance_root) and read(lock) == token:
            lock.unlink()


if __name__ == '__main__':
    raise SystemExit(main())
