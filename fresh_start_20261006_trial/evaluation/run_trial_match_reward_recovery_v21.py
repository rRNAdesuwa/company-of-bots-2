"""New on-policy reward rollout entry; one immutable policy version per native match."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
import sys
import time
import uuid

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE.parent))
from fresh_start_20261006_trial.evaluation.trial_backend_recovery_v21 import make_backend, DATA
from fresh_start_20261006_trial.evaluation.frontend_account_gate_v17 import snapshot_log, wait_account_response
REQUIRED_NEW_SOURCES = ('evaluation/predicted_commands_recovery_v21.py','evaluation/attack_target_guard_v21.py','learner/recovery_v21/target_support.py','evaluation/frontend_account_gate_v17.py', 'evaluation/trial_backend_recovery_v21.py',
    'evaluation/native_match_reward_recovery_v21.py', 'evaluation/run_trial_match_reward_recovery_v21.py',
    'evaluation/run_reward_cohort_recovery_v21.py', 'evaluation/own_battle_metrics_v2.py',
    'scar/own_battle_metrics_v2.scar', 'ops/train_reward_service_recovery_v21.py',
    'evaluation/match_time_policy_v1.py', 'evaluation/controlled_resources.py', 'scar/tech_construction_v4.scar',
    'evaluation/startup_roles_v1.py', 'evaluation/native_match_bc_v2_sampling.py', 'evaluation/owned_commander_selection_v16.py', 'scar/recovery_commander_v16.scar',
    'evaluation/disk_trajectory_store_recovery_v20.py', 'learner/recovery_v21/disk_arrays.py',
    'learner/recovery_v21/train_round_tech.py', 'evaluation/army_composition_v20.py', 'learner/recovery_v21/policy_tech.py', 'learner/recovery_v21/encoded_tech.py', 'learner/recovery_v21/predict_tech.py', 'evaluation/technology_v6.py', 'reward/recovery_v13/runtime.py')

def check_required_pins(pins):
    if not isinstance(pins,dict) or not {str((CODE/name).resolve()) for name in REQUIRED_NEW_SOURCES} <= set(pins):
        raise RuntimeError('observation required self/dependency pins incomplete')
    for path,wanted in pins.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=wanted:
            raise RuntimeError('observation source pin changed')


def save(path, value):
    path = Path(path)
    deadline = time.monotonic() + 2.0
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    last_permission_error = None
    while True:
        if last_permission_error is not None and time.monotonic() >= deadline:
            raise last_permission_error
        temporary = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
        with temporary.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            # Preserve each failed snapshot. Retry only this replace error.
            last_permission_error = error
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(0.005, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane', type=int, choices=range(8), required=True)
    parser.add_argument('--match-id', type=int, choices=range(1,9), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reward-config', type=Path, required=True)
    parser.add_argument('--reward-config-sha256', required=True)
    parser.add_argument('--cohort-output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', choices=('cpu','cuda:0'), default='cpu')
    parser.add_argument('--wall-seconds', type=float, default=None, help='diagnostics only; production rejects a time limit')
    parser.add_argument('--bootstrap-only', action='store_true')
    parser.add_argument('--reuse-private-profile', action='store_true', help='copy only local cache/UI files from the previous owned instance, keeping backups')
    parser.add_argument('--legacy-hidden-window', action='store_true', help='use the original hidden-window launch on current desktop')
    parser.add_argument('--frontend-settle-seconds', type=float, default=30.0)
    parser.add_argument('--reuse-previous-instance', action='store_true', help='finite use of stopped physical backend, with exact restoration')
    parser.add_argument('--native-network-candidate', type=Path)
    parser.add_argument('--native-network-candidate-sha256')
    parser.add_argument('--headless-runtime', action='store_true')
    parser.add_argument('--bootstrap-attempts', type=int, choices=(1,2), default=1)
    parser.add_argument('--capability-probe',action='store_true')
    parser.add_argument('--observation-qa', type=Path)
    parser.add_argument('--observation-qa-sha256')
    args = parser.parse_args()
    from fresh_start_20261006_trial.reward.recovery_v13.runtime import validate_config
    config_raw = args.reward_config.read_bytes()
    if hashlib.sha256(config_raw).hexdigest() != args.reward_config_sha256:
        raise ValueError('reward config snapshot SHA mismatch')
    reward_config = validate_config(json.loads(config_raw))
    from fresh_start_20261006_trial.evaluation.match_time_policy_v1 import validate_match_budget
    if args.capability_probe and args.wall_seconds is None: args.wall_seconds = 1800.0
    validate_match_budget(args.wall_seconds, diagnostic_only=args.capability_probe)
    # A first native probe is source-reviewed, not falsely labelled natively
    # validated. Production additionally requires its post-probe release.
    if args.capability_probe:
        if args.observation_qa is None or not args.observation_qa_sha256:
            raise RuntimeError('observation probe needs explicit independent source QA')
        qa_raw=args.observation_qa.read_bytes()
        if hashlib.sha256(qa_raw).hexdigest()!=args.observation_qa_sha256:
            raise RuntimeError('observation QA SHA changed')
        qa=json.loads(qa_raw)
        if qa.get('status')!='PASS_INDEPENDENT_OBSERVATION_SOURCE_QA':
            raise RuntimeError('observation independent source QA not PASS')
        check_required_pins(qa['source_pins'])
    lease=None
    if not args.capability_probe:
        release_path=CODE/'reward/runtime_recovery_v21/SOURCE_READY.json'
        release=json.loads(release_path.read_bytes())
        if release.get('status')!='PASS_UNLIMITED_MATCH_SOURCE_WITH_INHERITED_NATIVE_OBSERVATIONS':
            raise RuntimeError('technology candidate is not released for production')
        check_required_pins(release['source_pins'])
    
    import msvcrt
    if args.capability_probe:
        lease=(DATA/'reward_v1/reward_service_v1.lock').open('a+b')
        lease.seek(0)
        try: msvcrt.locking(lease.fileno(),msvcrt.LK_NBLCK,1)
        except BaseException:
            lease.close();raise RuntimeError('active reward service owns canonical channel; capability probe refused')
    else:
        import psutil
        expected=json.loads((DATA/'recovery_v13/SERVICE_STATUS.json').read_bytes())
        ancestor=psutil.Process()
        chain=[]
        for _ in range(4):
            ancestor=ancestor.parent()
            if ancestor is None:break
            chain.append((ancestor.pid,ancestor.create_time()))
        if (expected['pid'],expected['create_time']) not in chain or expected['schema']!='new_reward_training_service_recovery_v21':
            raise RuntimeError('unowned technology production launch')
        proc=psutil.Process(expected['pid'])
        if proc.cmdline()!=[proc.exe(),'-B']+expected['command'] or Path(proc.cmdline()[2]).resolve()!=CODE/'ops/train_reward_service_recovery_v21.py':
            raise RuntimeError('technology service process identity changed')
    permitted_output=DATA/'recovery_v13'/('diagnostics' if args.capability_probe else 'rollouts')
    if not args.cohort_output.resolve().is_relative_to(permitted_output.resolve()):
        parser.error('cohort-output must be inside new recovery_v13/rollouts')
    output = args.cohort_output / f'match_{args.match_id:02d}' / ('attempt_' + str(time.time_ns()))
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(PROMOTER_FOW_PROBE='0', PROMOTER_FOW_OBSERVER_PLAYER_ID='auto',
        PROMOTER_FOW_OBSERVER_FACTION='soviet', COH2_NATIVE_CONTROL_RECEIPTS=str(output / 'control_receipts.jsonl'),
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    report = dict(schema='finite_soviet_reward_v1_model_trial_match_entry', match_id=args.match_id,
        lane=args.lane, checkpoint=str(args.checkpoint), started_at=time.time(), requested_speed=16,
        model_result=None, stage='staging', full_information_coverage=False)
    report.update(reward_config=reward_config, reward_config_sha256=args.reward_config_sha256)
    report.update(match_time_limit_seconds=args.wall_seconds, natural_terminal_only=not args.capability_probe, diagnostic_only=args.capability_probe, training_eligible=False if args.capability_probe else None)
    report['entry_source_files'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in (CODE / 'evaluation', CODE / 'scar', CODE / 'learner/reward_v1', CODE / 'reward/runtime_v1', CODE / 'reward/v2')
        for path in sorted(directory.glob('*.py')) if '.before_' not in path.name}
    session = adapter = None
    try:
        adapter, request, script, source = make_backend(args.lane, output, isolate_desktop=not args.legacy_hidden_window,
            previous_instance=args.reuse_previous_instance, network_candidate=args.native_network_candidate,
            network_candidate_sha256=args.native_network_candidate_sha256, headless_runtime=args.headless_runtime)
        report['source'] = source
        if args.reuse_private_profile:
            previous = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/instances') / f'lane_{args.lane:02d}' / 'user'
            target = adapter.configuration.user_data_root
            receipts = []
            for origin in [previous / 'live.dat', previous / 'configuration_user.lua', previous / 'AutomatchCache.dat', *previous.glob('*item-coh2-coh2.dat')]:
                if not origin.is_file():
                    continue
                destination = target / origin.name
                if destination.exists():
                    backup = output / 'profile_before' / origin.name
                    backup.parent.mkdir(exist_ok=True)
                    shutil.copy2(destination, backup)
                shutil.copy2(origin, destination)
                receipts.append(dict(name=origin.name, source=str(origin), source_sha256=hashlib.sha256(origin.read_bytes()).hexdigest(),
                                     copied_sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
            report['private_profile_copy'] = receipts
        account_log_baseline = snapshot_log(adapter.configuration.user_data_root / 'warnings.log')
        session = adapter.launch(request, output)
        report.update(stage='authorizing', session=asdict(session),
            process_create_time=adapter._state(session).create_time)
        save(output / 'REPORT.json', report)
        authorization = adapter.authorize(session)
        report['authorization'] = asdict(authorization)
        if not authorization.native_path_intact:
            raise RuntimeError('native authorization failed')
        if not 0 <= args.frontend_settle_seconds <= 60:
            raise ValueError('frontend startup settling must be bounded to 0..60 seconds')
        report.update(stage='frontend_initialization', frontend_settle_seconds=args.frontend_settle_seconds)
        save(output / 'REPORT.json', report)
        report['frontend_account_sync'] = wait_account_response(adapter, session, output, account_log_baseline, minimum_seconds=args.frontend_settle_seconds)
        save(output / 'REPORT.json', report)
        report.update(stage='bootstrap')
        save(output / 'REPORT.json', report)
        import psutil
        owned_process = psutil.Process(session.pid)
        if abs(owned_process.create_time() - adapter._state(session).create_time) > 0.00001:
            raise RuntimeError('frontend diagnostic owner lifetime changed')
        registration = output / 'PARTY_READ_REGISTRATION.json'
        registration.write_text(json.dumps({'pid':session.pid, 'create_time':adapter._state(session).create_time,
            'exe':str(adapter._state(session).executable), 'command':owned_process.cmdline(),
            'userdata_path':str(adapter.configuration.user_data_root)}, indent=2), encoding='utf-8')
        registration_sha = hashlib.sha256(registration.read_bytes()).hexdigest()
        party_script = CODE / 'ops/read_pause_v4.py'
        if not party_script.exists():
            party_script = CODE / 'ops/read_pause_v3.py'
        if not party_script.exists():
            party_script = CODE / 'ops/read_frontend_party_v2.py'
        if not party_script.exists():
            party_script = CODE / 'ops/read_frontend_party.py'
        report['party_diagnostic_source'] = {'path': str(party_script),
            'sha256': hashlib.sha256(party_script.read_bytes()).hexdigest()}
        with (output / 'party_read_before.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-B', str(party_script),
                '--read-only', '--registration', str(registration), '--registration-sha256', registration_sha,
                '--output', str(output / 'PARTY_READ_BEFORE.json')],
                stdout=log, stderr=subprocess.STDOUT, timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW)
        party_stop = threading.Event()
        def read_party():
            for index, delay in enumerate((10, 20, 30)):
                if party_stop.wait(delay):
                    return
                with (output / f'party_read_{index:02d}.log').open('x',encoding='utf-8') as log:
                    subprocess.run([sys.executable, '-B', str(party_script),
                        '--read-only','--registration',str(registration), '--registration-sha256',registration_sha,
                        '--output',str(output / f'PARTY_READ_{index:02d}.json')],
                        stdout=log, stderr=subprocess.STDOUT, timeout=15,
                        creationflags=subprocess.CREATE_NO_WINDOW)
        threading.Thread(target=read_party,daemon=True).start()
        for boot_attempt in range(args.bootstrap_attempts):
            bootstrap = adapter.bootstrap(session, request, script, 1)
            report.setdefault('bootstrap_attempts', []).append(asdict(bootstrap))
            report['bootstrap'] = asdict(bootstrap)
            if not bootstrap.failure and bootstrap.script_loaded and bootstrap.start_called:
                party_stop.set()
                break
            save(output / 'REPORT.json', report)
            if boot_attempt == args.bootstrap_attempts - 1:
                raise RuntimeError('native bootstrap failed: ' + bootstrap.failure)
            adapter.restart_to_frontend(session, scenario=request.lobby.map.scenario, settle_seconds=2.0)
            report['restart'] = {'native_unload_acknowledged': True, 'frontend_ready': adapter._state(session).frontend_ready}
        from fresh_start_20261006_trial.evaluation.startup_roles_v1 import initial_roles
        roles = initial_roles(adapter, session, bootstrap)
        report['roles'] = roles
        from fresh_start_20261006_trial.evaluation.owned_commander_selection_v16 import select_and_verify
        report['commander_selection'] = select_and_verify(adapter, session, roles, output)
        save(output / 'REPORT.json', report)
        if args.bootstrap_only:
            report.update(stage='bootstrap_verified', bootstrap_only=True)
        else:
            import torch
            torch.set_num_threads(1)
            sys.path[:0] = [str(CODE / 'learner/recovery_v21'),
                'E:/work/Programming/Promoter_Game_training/fresh_start_20261004/learner']
            from fresh_start_20261006_trial.learner.recovery_v21.predict_tech import make_predictor
            import prepare
            from fresh_start_20261006_trial.evaluation.controlled_resources import validate_binding
            def encode(row, owner, tokens):
                validate_binding(row['own_auxiliary'], owner)
                return prepare.encode_frame(row, owner, tokens, alignment_revision=prepare.STRICT_ALIGNMENT)
            predictor = make_predictor(args.checkpoint, encode, observer=roles['model_player_id'], device=args.device, seed=args.seed)
            state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
            vocabularies = state['vocabularies']
            report['policy_version'] = state['policy_version']
            report['rollout_seed'] = args.seed
            del state
            paths = json.loads(Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/rules/pbgid_blueprints.json').read_text(encoding='utf-8'))
            paths = {symbol: names[0] for symbol, names in paths.items() if len(names) == 1}
            report.update(stage='model_control', checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
            save(output / 'REPORT.json', report)
            from fresh_start_20261006_trial.evaluation.native_match_reward_recovery_v21 import run_match
            import fresh_start_20261006_trial.evaluation.native_match_reward_recovery_v21 as loaded_match
            import fresh_start_20261006_trial.evaluation.predicted_commands_recovery_v21 as loaded_commands
            report['match_source_files_at_import'] = {module.__file__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                for module in (loaded_match, loaded_commands)}
            report['model_result'] = run_match(adapter, session, request, predictor, output=output,
                vocabularies=vocabularies, blueprint_paths=paths,
                wall_budget_seconds=args.wall_seconds, episode=1, diagnostic_only=args.capability_probe, reward_config=reward_config)
            report['sampling_state'] = predictor.get_sampling_state()
            report['inference_mode'] = 'on_policy_neural_opcode_actor_technology_reward_v1'
            report['stage'] = 'natural_terminal'
    except Exception as exc:
        report.update(stage='failed', failure=f'{type(exc).__name__}: {exc}')
    finally:
        if 'party_stop' in locals():
            party_stop.set()
        if adapter is not None:
            diagnostic = output / 'final_user_diagnostics'
            diagnostic.mkdir(exist_ok=True)
            for path in [adapter.configuration.user_data_root / 'warnings.log',
                         *adapter.configuration.user_data_root.glob('__promoter*.txt')]:
                if path.is_file():
                    try:
                        shutil.copy2(path, diagnostic / path.name)
                    except OSError as exc:
                        report.setdefault('diagnostic_copy_failures', []).append(repr(exc))
        if session is not None:
            try:
                report['shutdown'] = asdict(adapter.shutdown(session))
            except Exception as exc:
                report['shutdown_failure'] = repr(exc)
        restoration = output / 'PHYSICAL_RESTORE.json'
        if restoration.exists():
            try:
                if session is not None and not report.get('shutdown', {}).get('process_exited'):
                    raise RuntimeError('physical backend restore blocked: owned process not verified exited')
                for item in json.loads(restoration.read_text(encoding='utf-8')):
                    original, backup = Path(item['path']), Path(item['backup'])
                    contents = backup.read_bytes()
                    if hashlib.sha256(contents).hexdigest() != item['sha256']:
                        raise RuntimeError('physical backend backup changed')
                    temporary = original.with_name(original.name + '.trial_restore.tmp')
                    temporary.write_bytes(contents)
                    os.replace(temporary, original)
                report['previous_physical_backend_restored'] = True
            except Exception as exc:
                report['physical_restore_failure'] = repr(exc)
        report['finished_at'] = time.time()
        save(output / 'REPORT.json', report)
    if lease is not None:
        while session is not None and not report.get('shutdown',{}).get('process_exited'):
            report['canonical_probe_lock_retained']='native cleanup unverified; no new games permitted'
            save(output/'REPORT.json',report)
            time.sleep(5)
            try:
                report['shutdown']=asdict(adapter.shutdown(session))
            except Exception as exc:
                report['shutdown_failure']=repr(exc)
        lease.seek(0);msvcrt.locking(lease.fileno(),msvcrt.LK_UNLCK,1);lease.close()
    print(json.dumps({'report': str(output / 'REPORT.json'), 'stage': report['stage'],
        'failure': report.get('failure'), 'model_result': report.get('model_result')}, ensure_ascii=False), flush=True)
    return 0 if report['stage'] in ('natural_terminal','bootstrap_verified') else 2


if __name__ == '__main__':
    raise SystemExit(main())
