"""Local F: monitor, eight silent Standard-AI lanes, and both conversion queues.

Below 100 GiB, latch collection closed, preserve/seal current games naturally,
then use up to ten shared conversion workers. Never train or delete data.
Only this coordinator is replaced; existing collectors/converters are adopted.
"""
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import psutil

from .compact import W, write_json, sha
from .collection_storage_policy_v20261026 import DATA, ROOT, OUT
from .collection_recovery_v20261026 import recovery_permission
from .owned_cleanup_reconcile_20261025 import reconcile
from .pipeline_target_2000_v11 import game_identity
from .disk_monitor_policy_v20261028 import (
    GIB, STOP_FREE_BYTES, MAX_CONVERTERS, low_disk, mode, launch_gate,
    conversion_capacity,
)

HOME = OUT / 'disk_monitor_20261028'
LEGACY = W / 'combat_rebuild/train_cycle_20261026'
ENTRY = 'combat_rebuild.disk_capacity_monitor_v20261028'
CONVERTERS = ('combat_rebuild.finish_lane', 'combat_rebuild.finish_lane_v2')


def read(path):
    for attempt in range(8):
        try:
            return json.loads(Path(path).read_bytes())
        except FileNotFoundError:
            return {}
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(.05 * 2 ** attempt, .5))


def alive(record):
    try:
        return abs(psutil.Process(record['pid']).create_time() - record['create_time']) < .01
    except (psutil.Error, KeyError, TypeError):
        return False


def normalized(path):
    return os.path.normcase(os.path.abspath(path))


def conversion_finished(path):
    path = Path(path)
    return bool(read(path / 'RESULT.json').get('completed')
                and (path / 'ALIGNMENT.json').is_file()
                and (path / 'LABELS.jsonl').is_file())


class InstanceLock:
    """OS releases the byte lock on exit; an old lock file is not an active PID."""
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.stream = self.path.open('a+b')
        if not self.path.stat().st_size:
            self.stream.write(b'0')
            self.stream.flush()
        self.stream.seek(0)
        try:
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.stream.close()
            raise RuntimeError('disk monitor is already running')
        return self

    def __exit__(self, *args):
        self.stream.seek(0)
        msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        self.stream.close()


def persist_disk_trigger(free, home, stop_roots):
    """Latch before publishing STOPs; a recovered disk never reopens collection."""
    home = Path(home)
    latch = home / 'DISK_100G_TRIGGER.json'
    if not latch.exists() and not low_disk(free):
        return None
    if not latch.exists():
        write_json(latch, dict(triggered_at=time.time(), free_f_bytes=free,
                             threshold_bytes=STOP_FREE_BYTES,
                             natural_current_game_finish=True,
                             automatic_collection_resume=False))
    for root in stop_roots:
        marker = Path(root) / 'STOP_AFTER_CURRENT'
        try:
            with marker.open('x', encoding='utf8') as stream:
                stream.write('F: below 100 GiB; finish the current natural game, '
                             'seal data, then convert only. Do not resume collection.\n')
        except FileExistsError:
            pass  # Preserve previous user stop text verbatim.
    return read(latch)


def inventory():
    workers, natives, unrelated, model_processes = [], [], [], []
    for proc in psutil.process_iter(['pid', 'name', 'exe', 'cmdline', 'create_time']):
        try:
            info = proc.info
            command = info['cmdline'] or []
            name = (info['name'] or '').lower()
            if 'python' in name and '-m' in command:
                idx = command.index('-m') + 1
                module = command[idx] if idx < len(command) else ''
                if module in CONVERTERS and len(command) > idx + 2:
                    workers.append(dict(pid=info['pid'], create_time=info['create_time'],
                                        raw=command[idx + 1], output=command[idx + 2]))
                if (module.startswith(('combat_rebuild.train_', 'combat_rebuild.live_direct_'))
                        or (module.startswith('combat_rebuild.on_policy_')
                            and module.endswith(('.live', '.experiment')))):
                    model_processes.append(info['pid'])
            if name in ('coh2battle.exe', 'reliccoh2.exe'):
                if info['exe'] and Path(info['exe']).resolve().is_relative_to(ROOT.resolve()):
                    natives.append(info['pid'])
                else:
                    unrelated.append(info['pid'])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return dict(converters=workers, owned_natives=natives,
                unrelated_natives=unrelated, model_processes=model_processes)


class Monitor:
    def __init__(self):
        handoff = read(HOME / 'HANDOFF.json')
        if not handoff or any(alive(p) for p in handoff['old_coordinators']):
            raise RuntimeError('handoff missing or old coordinator still alive')
        if not all(sha(p) == digest for p, digest in handoff['source_pins'].items()):
            raise RuntimeError('source fingerprints changed')
        self.state = read(HOME / 'STATE.json') or handoff['state']
        self.legacy = self.state['legacy']
        self.children = {}
        self.retry = {}
        self.last_launch = 0
        self.turn = self.state.get('conversion_queue_turn', 'new')
        self.pins = handoff['source_pins']
        self.legacy_records = [r for r in read(LEGACY / 'INVENTORY.json')['attempts']
                               if r['natural'] and not r['aligned']]
        self.state.update(pid=os.getpid(), create_time=psutil.Process().create_time(),
                          coordinator_entry=ENTRY, monitor_started=time.time(),
                          source_pins=self.pins, handoff_path=str(HOME / 'HANDOFF.json'))
        self.save()

    def save(self):
        self.state.update(updated=time.time(), conversion_queue_turn=self.turn)
        write_json(HOME / 'STATE.json', self.state)

    def start(self, stem, module, args, **fields):
        with (HOME / (stem + '_STDOUT.txt')).open('xb') as stdout, \
             (HOME / (stem + '_STDERR.txt')).open('xb') as stderr:
            child = subprocess.Popen(
                [sys.executable, '-X', 'utf8', '-B', '-X', 'faulthandler', '-m', module,
                 *map(str, args)], cwd=W, stdout=stdout, stderr=stderr,
                stdin=subprocess.DEVNULL,
                env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'),
                creationflags=subprocess.CREATE_NO_WINDOW |
                (subprocess.BELOW_NORMAL_PRIORITY_CLASS if module in CONVERTERS else 0))
        self.children[child.pid] = child
        job = dict(pid=child.pid, create_time=psutil.Process(child.pid).create_time(),
                   entry=module, started=time.time(), **fields)
        with (HOME / 'LAUNCHES.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(job, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return job

    def reap(self):
        state = self.state
        for lane, job in list(state['raw_jobs'].items()):
            if alive(job):
                continue
            ep = Path(job['episode'])
            raw_result = read(ep / 'RAW_COLLECTION_RESULT.json')
            child = self.children.pop(job['pid'], None)
            code = child.poll() if child else (0 if raw_result.get('raw_capture_closed') else -1)
            if code == 0 and raw_result.get('raw_capture_closed'):
                key = game_identity(ep)  # Natural finish, cleanup, Standard roles, hashes.
                if key in state['completed_games']:
                    raise RuntimeError('duplicate natural replay')
                state['completed_games'][key] = dict(raw=str(ep), whole_game_split_key=key,
                                                     finished=time.time())
            else:
                result = read(ep / 'COLLECTION_RESULT.json')
                permission = recovery_permission(result, ep)
                state['failed'][str(ep)] = dict(exit_code=code, failure=result.get('failure'),
                                                recovery=permission)
                if permission['allowed']:
                    self.retry[lane] = time.time() + 30
                else:
                    state['blocked_lanes'][lane] = dict(episode=str(ep), failure=result.get('failure'),
                                                        requires_diagnosis=True)
            del state['raw_jobs'][lane]
        for family, jobs in [('new', state['offline_jobs']), ('legacy', self.legacy['jobs'])]:
            for key, job in list(jobs.items()):
                if alive(job):
                    continue
                child = self.children.pop(job['pid'], None)
                code = child.poll() if child else None
                good = code in (None, 0) and conversion_finished(job['output'])
                record = dict(output=job['output'], raw=job.get('raw', key),
                              finished=time.time(), exit_code=code)
                if family == 'new':
                    target = state['converted'] if good else state['failed']
                    target[key if good else 'conversion:' + key] = record
                    if not good:
                        state.update(capture_closed=True, capture_closed_reason='conversion_failure')
                else:
                    (self.legacy['finished'] if good else self.legacy['failed'])[key] = record
                del jobs[key]

    def pending(self):
        s = self.state
        new = [(key, value['raw']) for key, value in s['completed_games'].items()
               if key not in s['converted'] and key not in s['offline_jobs']
               and 'conversion:' + key not in s['failed']]
        old = [(r['raw'], r['raw']) for r in self.legacy_records
               if not any(r['raw'] in self.legacy[k] for k in ('jobs', 'finished', 'failed', 'skipped'))]
        return dict(new=new, legacy=old)

    def dispatch_conversion(self, phase, cpu):
        # One coordinator owns both queues, so there is no cross-queue slot race.
        pending = self.pending()
        launched = 0
        while launched < 2:  # Allow allocations to settle between short monitoring ticks.
            inv = inventory()
            running = len(inv['converters'])
            capacity = conversion_capacity(phase, psutil.virtual_memory().available - launched * 2 * GIB,
                                           psutil.disk_usage('E:/').free, running, cpu)
            if running >= capacity:
                break
            busy = {normalized(r['raw']) for r in inv['converters']}
            candidates = []
            for family in (self.turn, 'legacy' if self.turn == 'new' else 'new'):
                if family == 'legacy' and (LEGACY / 'STOP_CONVERSION_V6').exists():
                    continue
                if any((HOME / name).exists() for name in ('STOP', 'STOP_CONVERSION')):
                    continue
                candidates.extend((family, key, raw) for key, raw in pending[family]
                                  if normalized(raw) not in busy)
            if not candidates:
                break
            family, key, raw = candidates[0]
            pending[family].remove((key, raw))
            if family == 'legacy':
                original = Path(raw).parent / Path(raw).name.replace('episode_', 'compact_')
                if conversion_finished(original):
                    self.legacy['skipped'][raw] = dict(reason='original_conversion_finished', output=str(original))
                    continue
                if not (Path(raw) / 'RAW_JOURNAL_CLOSED_V94.json').is_file():
                    self.legacy['failed'][raw] = dict(reason='raw_natural_closure_not_sealed')
                    continue
                short = hashlib.sha256(normalized(raw).encode()).hexdigest()[:24]
                output = LEGACY / 'remaining_converted' / short
            else:
                short = key[:24]
                output = OUT / 'converted' / short
            if output.exists():
                if family == 'legacy':
                    self.legacy['failed'][raw] = dict(reason='existing_output_not_overwritten', output=str(output))
                else:
                    self.state['failed']['conversion:' + key] = dict(raw=raw, output=str(output), no_retry_in_place=True)
                    self.state.update(capture_closed=True, capture_closed_reason='existing_conversion_output')
                continue
            claim = (Path(raw) / 'STORAGE_CONVERSION_CLAIM_20261026.json' if family == 'new'
                     else HOME / ('legacy_' + short + '_CLAIM.json'))
            with claim.open('x', encoding='utf8') as stream:
                json.dump(dict(coordinator_pid=os.getpid(), raw=raw, output=str(output), created=time.time()), stream)
            job = self.start('convert_' + family + '_' + short, 'combat_rebuild.finish_lane_v2',
                             [raw, output], raw=raw, output=str(output))
            (self.state['offline_jobs'] if family == 'new' else self.legacy['jobs'])[key] = job
            if family == 'legacy':
                write_json(output.parent / (short + '_SOURCE.json'), dict(raw=raw, **{k:v for k,v in job.items() if k != 'raw'}))
            self.turn = 'legacy' if family == 'new' else 'new'
            self.save()
            launched += 1

    def dispatch_raw(self, gate, inv):
        marker = DATA / 'locks/frontend_bootstrap_v81.blocked.json'
        if marker.exists():
            reconcile(marker, ROOT, OUT / 'CLEANUP_RECONCILIATIONS')
        if (not gate['can_launch'] or inv['unrelated_natives'] or inv['model_processes']
                or marker.exists() or time.time() - self.last_launch < 8):
            return
        for lane in map(str, range(8)):
            if (lane in self.state['raw_jobs'] or lane in self.state['blocked_lanes']
                    or self.retry.get(lane, 0) > time.time()):
                continue
            path = ROOT / f'lane_{int(lane):02d}'
            if any((path / n).exists() for n in ('STOP', 'STOP_AFTER_CURRENT')):
                continue
            index = max((int(p.name.split('_')[-1]) for p in path.glob('episode_*')), default=0) + 1
            if index > 999:
                self.state['blocked_lanes'][lane] = dict(reason='new_namespace_required')
                continue
            ep = path / f'episode_{index:03d}'
            # Recheck immediately before spawning; no old 200/300 GiB policy remains.
            if low_disk(psutil.disk_usage('F:/').free) or (HOME / 'DISK_100G_TRIGGER.json').exists():
                return
            job = self.start(f'raw_{lane}_{index:03d}', 'combat_rebuild.collect_storage_v20261027',
                             ['--run', '--lane', lane, '--episode-index', index], episode=str(ep))
            self.state['raw_jobs'][lane] = job
            self.last_launch = time.time()
            self.save()
            return

    def tick(self):
        free = psutil.disk_usage('F:/').free
        triggered = persist_disk_trigger(free, HOME, (OUT, ROOT))
        self.reap()
        stop = any((p / n).exists() for p in (OUT, ROOT, HOME) for n in ('STOP', 'STOP_AFTER_CURRENT'))
        stop = stop or (DATA / 'STOP').exists()
        if triggered:
            self.state.update(capture_closed=True, capture_closed_reason='f_below_100_gib_latched')
        elif stop:
            self.state.update(capture_closed=True, capture_closed_reason='explicit_stop')
        inv = inventory()
        phase = mode(triggered=bool(triggered), capture_closed=self.state['capture_closed'],
                     raw_workers=len(self.state['raw_jobs']), owned_natives=len(inv['owned_natives']))
        cpu = psutil.cpu_percent(None)
        self.dispatch_conversion(phase, cpu)
        gate = launch_gate(psutil.disk_usage('F:/').free, psutil.virtual_memory().available,
                           max(len(self.state['raw_jobs']), len(inv['owned_natives'])),
                           capture_closed=self.state['capture_closed'])
        self.dispatch_raw(gate, inv)
        pending = self.pending()
        self.state.update(phase=phase, natural_games=len(self.state['completed_games']),
                          queued_games=len(pending['new']), legacy_queued_games=len(pending['legacy']),
                          requested_lanes=8, requested_native_speed=16, actual_requested_AI_difficulty=1,
                          silent_startup=True, free_f_bytes=free, min_free_bytes=STOP_FREE_BYTES,
                          start_free_bytes=STOP_FREE_BYTES, available_ram_bytes=psutil.virtual_memory().available,
                          resource_gate=gate, waiting_for_memory=gate['waiting_for_memory'],
                          projected_capacity_wait=gate['waiting_for_disk'],
                          maximum_conversion_workers=MAX_CONVERTERS, disk_trigger=triggered,
                          actual_conversion_processes=inventory()['converters'],
                          current_conversion_capacity=conversion_capacity(phase, psutil.virtual_memory().available,
                              psutil.disk_usage('E:/').free, len(inventory()['converters']), cpu),
                          owned_native_count=len(inv['owned_natives']), system_cpu_percent=cpu,
                          raw_next_game_waits_for_conversion=False, no_data_deleted=True,
                          existing_training_continues=False, model_training_allowed=False,
                          automatic_collection_resume_after_disk_trigger=False, poll_interval_seconds=5,
                          conversion_output_drive='E', old_stop_files_preserved=True)
        self.save()
        write_json(OUT / 'PROGRESS.json', {k:v for k,v in self.state.items() if k != 'legacy'})
        write_json(LEGACY / 'E_CONVERSION_V7_PROGRESS.json', dict(self.legacy, pid=os.getpid(),
                   create_time=psutil.Process().create_time(), updated=time.time(),
                   coordinator_entry=ENTRY, shared_global_conversion_budget=True,
                   planned=len(self.legacy_records), no_deletion=True, phase=phase))
        write_json(HOME / 'PROGRESS.json', {k:v for k,v in self.state.items()
                   if k not in ('legacy', 'completed_games', 'converted', 'failed', 'source_pins', 'successor_source_pins')})
        if (self.state['capture_closed'] and not self.state['raw_jobs'] and not inv['owned_natives']
                and not any(pending.values()) and not self.state['offline_jobs'] and not self.legacy['jobs']):
            write_json(HOME / 'RESULT.json', dict(completed=True, finished=time.time(),
                       all_queued_work_resolved=True, failed_new=self.state['failed'],
                       failed_legacy=self.legacy['failed'], data_retained=True, model_started=False))
            return False
        return True


def main():
    HOME.mkdir(exist_ok=True)
    with InstanceLock(HOME / 'monitor.lock'):
        monitor = Monitor()
        psutil.cpu_percent(None)
        while True:
            try:
                if not monitor.tick():
                    break
            except PermissionError as error:
                # Temporary Windows sharing errors must not abandon the disk watcher.
                write_json(HOME / 'TRANSIENT_IO_WAIT.json', dict(at=time.time(), error=repr(error),
                           pid=os.getpid(), retry_seconds=5, no_child_terminated=True))
            time.sleep(5)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        write_json(HOME / 'FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc(),
                   at=time.time(), pid=os.getpid(), data_retained=True, children_not_terminated=True))
        raise
