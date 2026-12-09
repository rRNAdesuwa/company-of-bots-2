"""One isolated packaged-runtime validation, with reward logs but no learner."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import run_parallel_online_pilot as shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exe', 'checkpoint', 'catalogue', 'out', 'instance-root'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    for name in ('exe', 'checkpoint', 'catalogue', 'out', 'instance_root'):
        setattr(args, name, getattr(args, name).resolve())
    shared.separate_paths([args.out, args.instance_root, shared.WS/'game'])
    if args.instance_root.drive.casefold() != shared.WS.drive.casefold():
        raise ValueError('private instance must share the immutable game asset volume')
    certificate = shared.certificate_preflight()
    for parent in (args.out.parent, args.instance_root.parent):
        if shutil.disk_usage(parent).free < 12*1024**3:
            raise OSError('12 GiB disk reserve')
    identities = {str(path): shared.sha(path) for path in (args.exe, args.checkpoint, args.catalogue,
        Path(__file__).resolve(), Path(shared.__file__).resolve())}
    # Both directories are exclusive; a previous attempt is never overwritten.
    if args.out.exists() or args.instance_root.exists():
        raise FileExistsError('validation needs fresh evidence and instance directories')
    args.out.mkdir(parents=True, exist_ok=False)
    args.instance_root.mkdir(parents=True, exist_ok=False)
    output = args.out/'validation/worker_00'
    command = [str(args.exe), '--evaluate-model', '--checkpoint', str(args.checkpoint),
        '--catalogue', str(args.catalogue), '--out', str(output), '--battle-root', str(args.instance_root/'worker_00'),
        '--tickets', '500', '--speed', '8', '--max-seconds', '1200', '--temperature', '1.5',
        '--ability-argument-temperature', '0', '--seed', '20260927', '--command-timeout', '3',
        '--device', 'cuda', '--poll-interval', '0', '--online-rollout', '--online-iteration', '1',
        '--online-worker-id', '0']
    status = {'schema': 'coh2-single-packaged-validation-v1', 'purpose': 'validation_only_no_learner',
        'pid': os.getpid(), 'exe': str(args.exe), 'exe_sha256': identities[str(args.exe)],
        'initial_checkpoint': str(args.checkpoint), 'initial_checkpoint_sha256': identities[str(args.checkpoint)],
        'source_sha256': {str(p): identities[str(p)] for p in (Path(__file__).resolve(), Path(shared.__file__).resolve())},
        'workers': 1, 'maximum_policy_updates': 0, 'updates': [], 'certificate': certificate,
        'casualty_weight': 0, 'spectator_collection_resumed': False,
        'command': command, 'phase': 'validation', 'started_at': time.time()}
    shared.write_json(args.out/'status.json', status)
    proc = None
    try:
        with (args.out/'stdout.log').open('xb') as stdout, (args.out/'stderr.log').open('xb') as stderr:
            proc = subprocess.Popen(command, stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL,
                env={**os.environ, 'COH2TRAIN_PYTHON': sys.executable},
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            status['launcher_pid'] = proc.pid
            shared.write_json(args.out/'status.json', status)
            status['exit_code'] = proc.wait()
        for path, digest in identities.items():
            shared.require_unchanged(path, digest, 'validation input')
        report, rollout = shared.read(output/'report.json'), shared.read(output/'online_rollout.json')
        if (status['exit_code'] != 0 or report.get('ok') is not True or rollout.get('valid_for_update') is not True
                or report.get('checkpoint_sha256') != status['initial_checkpoint_sha256']
                or rollout.get('behavior_checkpoint_sha256') != status['initial_checkpoint_sha256']
                or rollout.get('completed_naturally') is not True or rollout.get('terminal_observed') is not True
                or report.get('terminal',{}).get('terminal_reason') != 'natural'
                or not all(report.get('shutdown',{}).get(k) is True for k in
                           ('process_exited','ports_released','loose_files_restored'))):
            raise RuntimeError('packaged validation failed; original evidence retained')
        status.update(phase='completed', report=str(output/'report.json'), reward_total=rollout['reward_total'],
                      training_performed=False)
    except Exception as exc:
        status.update(phase='failed', failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if proc is not None:
            proc.wait()
        status['finished_at'] = time.time()
        shared.write_json(args.out/'status.json', status)


if __name__ == '__main__':
    main()
