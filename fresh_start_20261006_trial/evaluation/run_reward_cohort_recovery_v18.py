"""Finite eight-game reward rollout cohort. Default prints a plan; only --execute launches.

Eight fixed ID/lane pairs, at most two NEW invocations each. No old REPORT/ledger
is changed. Startup is serialized until model_control/terminal/failed. A failed
bootstrap/commander startup is not a model loss. Matchers alone own game shutdown;
no process kill. Only a pre-sampling commander timeout can join the existing
two-invocation limit after exact cleanup; natural games are never retried.
"""
from __future__ import annotations
try:
    from .match_time_policy_v1 import observation_deadline_expired
except ImportError:
    from match_time_policy_v1 import observation_deadline_expired
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

CODE = Path(__file__).resolve().parents[1]
DATA = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial')
OLD_DATA = DATA.parent / 'fresh_start_20261004'
ENTRY = CODE / 'evaluation/run_trial_match_reward_recovery_v18.py'
# The root completes this entry; actual SHA is recorded at cohort launch.
ENTRY_SHA = None
HELPER = CODE / 'evaluation/run_reward_helpers_v1.py'
HELPER_SHA = '04c751f741ae392e706903b6a961815034c4ffe3a864fbb147c7c0c437b71a70'
CHECKPOINT = None
CHECKPOINT_SHA = None
COHORT_OUTPUT = None
CANDIDATE = CODE / 'native_commander_candidate_v4/SOURCE_READY.json'
CANDIDATE_SHA = '405537b77d01a6783bc89c022e441fae20d2b68f7d52e5ddb54e1f4a177716b5'
PLAN = tuple((match_id, match_id - 1) for match_id in range(1, 9))
REPORT_CAP = 5 * 1024 * 1024
MAX_NEW_ATTEMPTS = 2


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def shared_json(path):
    """Read mutable REPORT from one bounded Win32 SHARE_READ|WRITE|DELETE FD."""
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k.CreateFileW.restype = wintypes.HANDLE
    k.GetFileSizeEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong)]
    k.GetFileSizeEx.restype = wintypes.BOOL
    k.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k.ReadFile.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    handle = k.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = ctypes.c_longlong()
        if not k.GetFileSizeEx(handle, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not 0 < size.value <= REPORT_CAP:
            raise ValueError('REPORT metadata cap exceeded or empty')
        buffer, done = ctypes.create_string_buffer(size.value), wintypes.DWORD()
        if not k.ReadFile(handle, buffer, size.value, ctypes.byref(done), None):
            raise ctypes.WinError(ctypes.get_last_error())
        if done.value != size.value:
            raise ValueError('REPORT short read')
        raw = buffer.raw[:done.value]
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError('REPORT is not an object')
        return value, digest(raw)
    finally:
        k.CloseHandle(handle)


def original_gone(psutil, session):
    """A reused PID is gone for this lifetime; never read its exe/CMD."""
    if not isinstance(session, dict) or type(session.get('pid')) is not int:
        return False
    expected = session.get('create_time')
    if not isinstance(expected, (float, int)) or isinstance(expected, bool):
        return False
    try:
        return abs(psutil.Process(session['pid']).create_time() - expected) > 0.00001
    except psutil.NoSuchProcess:
        return True


def native_inventory(psutil, lane):
    """Global game count, with full identity only for this physical lane."""
    names = {'coh2battle.exe', 'reliccoh2.exe'}
    targets = {(root / 'instances' / f'lane_{lane:02d}' / 'engine/Coh2Battle.exe').resolve()
               for root in (DATA, OLD_DATA)}
    games, conflicts = [], []
    for item in psutil.process_iter(['pid', 'name']):
        if (item.info.get('name') or '').casefold() not in names:
            continue
        try:
            p = psutil.Process(item.pid)
            ct = p.create_time()
            games.append({'pid': p.pid, 'create_time': ct})
            exe = Path(p.exe()).resolve()
            if exe in targets:
                cmd = p.cmdline()
                if psutil.Process(p.pid).create_time() != ct:
                    raise ValueError('lane inventory lifetime changed during identity read')
                conflicts.append({'pid': p.pid, 'create_time': ct, 'exe': str(exe), 'command': cmd})
        except psutil.NoSuchProcess:
            continue
    return games, conflicts


def closed_reward_summary(value):
    """Only final immutable metadata can skip a historical cohort's REPORTs.

    This is original producer closure evidence, not a new per-process probe.
    The global physical native inventory below is always refreshed.
    """
    if (value.get('schema') != 'finite_reward_rollout_cohort_v1'
            or value.get('status') not in ('COMPLETED_NEW_ATTEMPTS', 'CLOSED_PARTIAL')
            or value.get('active_wrapper_pids') != [] or value.get('pending_live_wrappers') != []):
        return False
    jobs = value.get('jobs', value.get('matches'))
    if not isinstance(jobs, list) or not jobs:
        return False
    if 'matches' in value and value['matches'] != jobs:
        return False
    completed = 0
    for job in jobs:
        if not isinstance(job, dict):
            return False
        if job.get('state') == 'launch_failed':
            # Popen never returned a wrapper; no game ownership was created.
            if job.get('wrapper_pid') is not None or job.get('report_path') is not None:
                return False
            continue
        qualification = job.get('qualification') or {}
        if (job.get('state') != 'completed' or type(job.get('returncode')) is not int
                or qualification.get('cleanup_complete') is not True
                or qualification.get('original_native_gone') is not True):
            return False
        completed += 1
    return value.get('completed_wrappers') == completed


def lane_guard(psutil, lane, match_id):
    reports = []
    for name in ('evaluation', 'evaluation_bc_v2', 'evaluation_bc_v2_sampling'):
        reports.extend((DATA / name).glob('match_*/attempt_*/REPORT.json'))
    closed_count = 0
    closed_digest = hashlib.sha256()
    unknown_reward_cohorts = []
    for cohort in (DATA / 'recovery_v13/rollouts').iterdir():
        if not cohort.is_dir():
            continue
        if cohort.resolve() != COHORT_OUTPUT:
            summary_path = cohort / 'SUMMARY.json'
            if summary_path.is_file():
                try:
                    summary, summary_sha = shared_json(summary_path)
                    if closed_reward_summary(summary):
                        closed_count += 1
                        closed_digest.update((str(summary_path) + '\0' + summary_sha + '\n').encode())
                        continue
                except (OSError, ValueError, TypeError):
                    pass
            unknown_reward_cohorts.append(str(cohort))
        reports.extend(cohort.glob('match_*/attempt_*/REPORT.json'))
    if len(reports) > 1024:
        raise ValueError('finite REPORT inventory cap exceeded')
    prior, active = [], []
    for path in reports:
        report, sha = shared_json(path)
        if report.get('lane') != lane:
            continue
        session, shutdown = report.get('session'), report.get('shutdown') or {}
        gone = original_gone(psutil, session) if session else None
        prior.append({'path': str(path), 'sha256_snapshot': sha, 'stage': report.get('stage'),
                      'shutdown_process_exited': shutdown.get('process_exited'), 'original_native_gone': gone})
        if session and not gone:
            active.append(str(path))
        elif not session and not report.get('finished_at'):
            active.append(str(path))
        if (path.parent.parent.parent.resolve() == COHORT_OUTPUT.resolve()
                and report.get('match_id') == match_id and report.get('stage') == 'natural_terminal'
                and report.get('checkpoint_sha256') == CHECKPOINT_SHA):
            raise ValueError('planned ID already has a natural terminal REPORT; do not duplicate it')
        # A historical model_control label with shutdown exited + original gone is inactive.
    games, conflicts = native_inventory(psutil, lane)
    if active or conflicts:
        raise ValueError('physical lane active or unknown: ' + json.dumps({'reports': active, 'native': conflicts}))
    return {'lane': lane, 'prior_report_snapshots': prior, 'native_count_at_point': len(games),
            'closed_reward_summaries_skipped': closed_count,
            'closed_reward_summary_path_sha_digest': closed_digest.hexdigest(),
            'unclosed_or_unknown_reward_cohorts': unknown_reward_cohorts,
            'native_count_scope': 'one process-name inventory point; external launches are not controlled',
            'native_game_lifetimes_at_point': games}


def command(match_id, lane, args):
    return [sys.executable, '-B', str(ENTRY), '--match-id', str(match_id), '--lane', str(lane),
        '--checkpoint', str(CHECKPOINT), '--device', args.device,
        '--reward-config', str(args.reward_config), '--reward-config-sha256', args.reward_config_sha256,
        '--headless-runtime', '--native-network-candidate', str(CANDIDATE),
        '--native-network-candidate-sha256', CANDIDATE_SHA,
        '--frontend-settle-seconds', '30', '--bootstrap-attempts', '1',
        '--cohort-output', str(COHORT_OUTPUT), '--seed', str(args.seed + match_id - 1)]


def classify_v4(helper, report, returncode, match_id, lane):
    """V4 derived natural reason, retaining raw REPORT and its original reason.

    Only the authenticated native poll + CCM/VP qualified result can supply the
    effective reason for the old pure classifier. This shallow in-memory view
    is not saved over REPORT. Any natural_terminal stage is never retried.
    """
    model = report.get('model_result') or {}
    terminal = model.get('terminal') or {}
    derived = (terminal.get('terminal_reason') == ''
        and terminal.get('effective_terminal_reason') == 'natural'
        and terminal.get('native_poll_terminal') is True
        and terminal.get('qualification_source') == 'native_poll_terminal_with_ccm_or_vp_winner'
        and terminal.get('natural_model_game_qualified') is True
        and terminal.get('winner_source') in ('scar_ccm_winning_team', 'scar_vp_tickers'))
    view = report
    if derived:
        view = dict(report, model_result=dict(model, terminal=dict(terminal, terminal_reason='natural')))
    result = helper.classify(view, returncode, match_id, lane, CHECKPOINT, CHECKPOINT_SHA)
    result.update(raw_terminal_reason=terminal.get('terminal_reason'),
                  effective_terminal_reason=terminal.get('effective_terminal_reason'),
                  derived_natural_reason_consumed=derived,
                  retry_forbidden_natural_stage=report.get('stage') == 'natural_terminal',
                  retry_bootstrap_failure=(report.get('stage') == 'failed' and report.get('model_result') is None
                      and str(report.get('failure', '')).startswith('RuntimeError: native bootstrap failed:')),
                  retry_commander_startup_failure=(report.get('stage') == 'failed'
                      and report.get('model_result') is None
                      and report.get('commander_selection') is None
                      and str(report.get('failure', '')).startswith('RuntimeError: Guards Motor native activation not proved')))
    if (report.get('model_result') is None and str(report.get('failure', '')).startswith('RuntimeError: Frontend account synchronization')):
        result['startup_failure'] = True
    if result['retry_commander_startup_failure']:
        result['startup_failure'] = True
    return result


def progress_manifest(jobs, active_pids, pending, *, output, started, checkpoint_sha, reward_sha):
    """Canonical returned-job inventory; never qualifies a still running match."""
    return dict(schema='recovery_v13_progress_jobs_v1', status='RUNNING_RETURN_MANIFEST',
        cohort_id=Path(output).name, cohort_output=str(output), started_at=started, updated_at=time.time(),
        checkpoint_sha256_expected=checkpoint_sha, reward_config_sha256=reward_sha,
        jobs=jobs, matches=jobs, active_wrapper_pids=list(active_pids), pending_match_ids=list(pending),
        trajectory_metadata_references=[dict(match_id=j['match_id'],
            new_attempt_number=j['new_attempt_number'], report_path=j.get('report_path'),
            qualification=j.get('qualification'), references=j.get('trajectory_metadata_references', {}))
            for j in jobs if j.get('retained_return') is True],
        closure_scope='individual retained child return and final REPORT binding; cohort remains open',
        training_or_policy_promotion_accepted=False)


def publish_progress_file(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as stream:
        stream.write((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def main():
    global CHECKPOINT, CHECKPOINT_SHA, COHORT_OUTPUT, ENTRY_SHA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reward-config', type=Path, required=True)
    parser.add_argument('--reward-config-sha256', required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True, help='new exclusive recovery_v13/rollouts/<cohort_id>')
    parser.add_argument('--seed', type=int, required=True, help='each ID uses root seed + ID - 1')
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    # No production match or batch time-limit CLI; wait for returned natural games.
    parser.add_argument('--startup-gate-seconds', type=float, default=600)
    args = parser.parse_args()
    if (len(args.checkpoint_sha256) != 64 or any(c not in '0123456789abcdef' for c in args.checkpoint_sha256)):
        parser.error('checkpoint SHA must be exact lowercase SHA256')
    if not 0 <= args.seed < 2**63 - 7:
        parser.error('all eight derived seeds must fit a nonnegative 63-bit integer')
    CHECKPOINT, CHECKPOINT_SHA = args.checkpoint.resolve(), args.checkpoint_sha256
    COHORT_OUTPUT = args.output.resolve()
    if COHORT_OUTPUT.parent != (DATA / 'recovery_v13/rollouts').resolve():
        parser.error('--output must be exactly one new directory under recovery_v13/rollouts')
    if not all(math.isfinite(x) and x > 0 for x in
               (args.startup_gate_seconds,)):
        parser.error('budgets must be finite and positive')
    if args.startup_gate_seconds > 900:
        parser.error('finite budget maximum exceeded')
    if not args.execute:
        print(json.dumps({'status': 'SOURCE_ONLY_NOT_EXECUTED', 'pairs': PLAN,
            'max_new_attempts_per_id': MAX_NEW_ATTEMPTS, 'checkpoint': str(CHECKPOINT),
            'checkpoint_sha256_expected_from_loaded_report': CHECKPOINT_SHA,
            'argv': [command(mid, lane, args) for mid, lane in PLAN],
            'max_native_games': 8, 'cohort_output': str(COHORT_OUTPUT),
            'policy_version_checkpoint_sha256': CHECKPOINT_SHA, 'root_seed': args.seed,
            'no_process_or_payload_reads': True}, ensure_ascii=False))
        return 0
    if os.name != 'nt':
        parser.error('Windows shared reads and hidden native matchers required')
    import psutil
    ENTRY_SHA = digest(ENTRY.read_bytes())
    for path, pin in ((ENTRY, ENTRY_SHA), (HELPER, HELPER_SHA), (CANDIDATE, CANDIDATE_SHA)):
        if digest(path.read_bytes()) != pin:
            raise ValueError('fixed SOURCE/SDK metadata changed: ' + str(path))
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    # No checkpoint payload read in parent. Matcher checks its actual loaded SHA.
    import run_reward_helpers_v1 as helper
    output = COHORT_OUTPUT
    output.mkdir(parents=True, exist_ok=False)
    journal = (output / 'JOURNAL.jsonl').open('xb')
    jobs, active, counts = [], {}, {mid: 0 for mid, lane in PLAN}
    queue = list(PLAN)
    started = time.time()
    deadline = None  # No outer deadline can orphan an active production game.
    reason, status = None, 'RUNNING'

    def event(kind, **fields):
        raw = (json.dumps({'event': kind, 'wall': time.time(), **fields},
                          ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
        journal.write(raw); journal.flush(); os.fsync(journal.fileno())

    def publish_progress():
        publish_progress_file(output / 'PROGRESS_JOBS.json', progress_manifest(jobs,
            [item['process'].pid for item in active.values()], [mid for mid, _ in queue],
            output=output, started=started, checkpoint_sha=CHECKPOINT_SHA,
            reward_sha=args.reward_config_sha256))

    def reap():
        for mid, item in list(active.items()):
            code = item['process'].poll()
            if code is None:
                continue
            item['process'].wait()  # Actual return from the retained child HANDLE.
            item['stdout'].close(); item['stderr'].close()
            job = item['job']
            job.update(state='completed', returncode=code, observed_return_at=time.time(),
                       retained_return=True, review_state='finalized', cleanup_confirmed=False)
            try:
                # Reuse final stdout/reference binding, not its old raw-reason classification.
                helper.read_result(job, CHECKPOINT, CHECKPOINT_SHA, COHORT_OUTPUT)
                final, sha = shared_json(Path(job['report_path']))
                if sha != job['report_sha256']:
                    raise ValueError('returned final REPORT changed between reference and qualification reads')
                q = classify_v4(helper, final, code, mid, job['lane'])
                q['original_native_gone'] = original_gone(psutil, final.get('session'))
                q['cleanup_complete'] = q['cleanup_complete'] and q['original_native_gone']
                job['qualification'] = q
                job['cleanup_confirmed'] = q['cleanup_complete'] and q['original_native_gone']
            except (OSError, ValueError, TypeError, KeyError, psutil.Error) as exc:
                job.update(qualification={'natural_game': False, 'cleanup_complete': False},
                           result_read_failure=f'{type(exc).__name__}: {exc}')
            del active[mid]
            event('child_natural_return', job=job)
            publish_progress()
            q = job['qualification']
            if ((q.get('retry_bootstrap_failure') or q.get('retry_commander_startup_failure'))
                    and not q.get('natural_game') and not q.get('retry_forbidden_natural_stage')
                    and q.get('cleanup_complete') and counts[mid] < MAX_NEW_ATTEMPTS):
                queue.append((mid, job['lane']))

    try:
        event('plan', pairs=PLAN, max_new_attempts_per_id=MAX_NEW_ATTEMPTS,
              checkpoint=str(CHECKPOINT), expected_checkpoint_sha256=CHECKPOINT_SHA,
              entry_sha256=ENTRY_SHA, helper_sha256=HELPER_SHA, candidate_sha256=CANDIDATE_SHA,
              policy_version_checkpoint_sha256=CHECKPOINT_SHA, cohort_output=str(COHORT_OUTPUT),
              cohort_seed=args.seed, per_match_seeds={mid: args.seed + mid - 1 for mid, lane in PLAN})
        publish_progress()
        while queue or active:
            reap()
            if observation_deadline_expired(deadline, time.monotonic()):
                reason, status = 'finite outer observation deadline; no kill or automatic retry', 'PARTIAL_LIVE'
                break
            if not queue:
                time.sleep(.5); continue
            mid, lane = queue[0]
            if mid in active:
                time.sleep(.5); continue
            if digest(ENTRY.read_bytes()) != ENTRY_SHA:
                raise ValueError('matcher SOURCE changed; no more starts')
            guard = lane_guard(psutil, lane, mid)
            if guard['native_count_at_point'] >= 8:
                time.sleep(.5); continue
            queue.pop(0); counts[mid] += 1
            root = COHORT_OUTPUT / f'match_{mid:02d}'
            job = {'match_id': mid, 'lane': lane, 'new_attempt_number': counts[mid],
                   'state': 'launching', 'review_state': 'pending', 'retained_return': False,
                   'cleanup_confirmed': False, 'started_at': time.time(), 'argv': command(mid, lane, args),
                   'preexisting_attempt_names': sorted(p.name for p in root.glob('attempt_*') if p.is_dir()),
                   'stdout_path': str(output / f'{mid}_{counts[mid]}.stdout.log'),
                   'stderr_path': str(output / f'{mid}_{counts[mid]}.stderr.log')}
            jobs.append(job); event('launch_guard', job=job, guard=guard)
            stdout = Path(job['stdout_path']).open('xb'); stderr = Path(job['stderr_path']).open('xb')
            try:
                process = subprocess.Popen(job['argv'], stdout=stdout, stderr=stderr,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            except OSError as exc:
                stdout.close(); stderr.close()
                job.update(state='launch_failed', failure=f'{type(exc).__name__}: {exc}')
                event('wrapper_launch_failed', job=job)
                publish_progress()
                # OS launch failures do not qualify for a native startup retry.
                continue
            # Retained Popen is the exit witness; exact identity is an additional point.
            active[mid] = {'process': process, 'stdout': stdout, 'stderr': stderr, 'job': job}
            job.update(state='running', wrapper_pid=process.pid)
            if process.poll() is None:
                p = psutil.Process(process.pid); ct = p.create_time(); exe = p.exe(); cmd = p.cmdline()
                if (psutil.Process(process.pid).create_time() != ct or cmd != job['argv']
                        or Path(exe).resolve() != Path(sys.executable).resolve()):
                    raise ValueError('owned matcher wrapper identity changed')
                job['wrapper_identity'] = {'pid': p.pid, 'create_time': ct, 'exe': exe, 'command': cmd}
            event('child_started', job=job)
            publish_progress()
            gate_deadline = time.monotonic() + args.startup_gate_seconds
            while process.poll() is None:
                # Close other returned lanes while this lane is still bootstrapping.
                reap()
                if time.monotonic() >= gate_deadline:
                    raise ValueError('startup stage not proven within finite gate; stop launching and await children')
                new = [p for p in root.glob('attempt_*/REPORT.json')
                       if p.parent.name not in job['preexisting_attempt_names']]
                if len(new) > 1:
                    raise ValueError('multiple new REPORTs for one invocation')
                if new:
                    try:
                        point, point_sha = shared_json(new[0])
                    except (OSError, ValueError):
                        time.sleep(.5); continue
                    if point.get('match_id') != mid or point.get('lane') != lane:
                        raise ValueError('startup REPORT identity mismatch')
                    if point.get('stage') in ('model_control', 'natural_terminal', 'failed'):
                        event('startup_gate', match_id=mid, lane=lane, stage=point['stage'],
                              report=str(new[0]), report_sha256_snapshot=point_sha,
                              qualification='point only; final natural outcome requires returned matcher')
                        break
                time.sleep(.5)
            if process.poll() is not None:
                # Includes entry/import failures with no native game. Final returned
                # REPORT qualification is consumed by reap before any next launch.
                reap()
        else:
            status = ('CLOSED_PARTIAL_CLEANUP' if any(j.get('state') == 'completed'
                and not (j.get('qualification') or {}).get('cleanup_complete') for j in jobs)
                else 'COMPLETED_NEW_ATTEMPTS')
    except (Exception, KeyboardInterrupt) as exc:
        reason, status = f'{type(exc).__name__}: {exc}', 'STOPPED_NEW_STARTS_DRAINING'
        event('stop_new_starts', reason=reason)
        while active:
            reap(); time.sleep(.5)
        status = 'PARTIAL_LIVE' if active else 'CLOSED_PARTIAL'
    finally:
        # Await each original retained child even when JOURNAL/reap publication
        # failed. No elapsed deadline and no parent kill can orphan a game.
        closure_recording_errors = []
        for item in list(active.values()):
            item['process'].wait()
        while active:
            try:
                reap()
            except BaseException as drain_error:
                closure_recording_errors.append(f'{type(drain_error).__name__}: {drain_error}')
                # All retained children already returned. A recording failure
                # remains unqualified; it never fabricates native cleanup.
                for mid, item in list(active.items()):
                    item['process'].wait()
                    item['stdout'].close(); item['stderr'].close()
                    item['job'].update(state='completed', returncode=item['process'].returncode,
                        retained_return=True, review_state='finalized', cleanup_confirmed=False,
                        qualification={'natural_game':False, 'cleanup_complete':False},
                        result_read_failure=closure_recording_errors[-1])
                    del active[mid]
        if closure_recording_errors:
            status, reason = 'CLOSED_PARTIAL_CLEANUP', '; '.join(closure_recording_errors)
        summary = helper.aggregate(jobs, [mid for mid, lane in queue], active,
                                   started=started,
                                   status=status, reason=reason)
        summary.update(closure_recording_errors=closure_recording_errors, match_time_limit_seconds=None, batch_time_limit_seconds=None, natural_terminal_only=True, schema='finite_reward_rollout_cohort_v1', cohort_id=output.name, jobs=jobs, planned_pairs=PLAN,
            planned_match_ids=[mid for mid, lane in PLAN],
            max_new_attempts_per_id=MAX_NEW_ATTEMPTS, new_attempt_counts=counts,
            natural_game_qualification_source='existing returned matcher classify; no re-query or effect attribution',
            original_ledgers_reports_unchanged=True, old_failures_not_losses=True,
            closure_scope='retained child Popen return; closed matcher REPORT and original native lifetime gone',
            no_game_kills_or_old_service_resume=True, startup_serialized=True,
            checkpoint_sha256_expected=CHECKPOINT_SHA, policy_version_checkpoint_sha256=CHECKPOINT_SHA,
            cohort_output=str(COHORT_OUTPUT), cohort_seed=args.seed,
            trajectory_metadata_references=[{'match_id': job['match_id'], 'report_path': job.get('report_path'),
                'qualification': job.get('qualification'), 'references': job.get('trajectory_metadata_references', {})}
                for job in jobs if job.get('state') == 'completed'],
            trajectories_payload_verified_here=False, training_or_policy_promotion_accepted=False,
            effect_scope='ACK is not independently proven effect; natural qualification is recorded outcome/roles',
            retry_policy='only clean bootstrap failure permits one additional invocation; natural terminal losses are not retried',
            pending_live_wrappers=[item['process'].pid for item in active.values()])
        publish_progress()
        event('summary', summary=summary)
        raw = (json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
        with (output / 'SUMMARY.json').open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        journal.close()
        for item in active.values():
            item['stdout'].close(); item['stderr'].close()
    print(json.dumps({'summary': str(output / 'SUMMARY.json'), 'status': status, 'reason': reason,
                      'active_wrapper_pids': [item['process'].pid for item in active.values()]}, ensure_ascii=False))
    return 0 if status == 'COMPLETED_NEW_ATTEMPTS' else 3


if __name__ == '__main__':
    raise SystemExit(main())
