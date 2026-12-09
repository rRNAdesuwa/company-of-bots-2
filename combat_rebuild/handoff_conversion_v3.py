"""Verified coordinator-only handoff; retain active converters and trainer."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
from .compact import W, write_json, sha

ROOT = W / 'combat_rebuild/train_cycle_20261026'


def process(record, entry):
    item = psutil.Process(record['pid'])
    if abs(item.create_time() - record['create_time']) >= .01 or entry not in item.cmdline():
        raise ValueError('coordinator identity changed')
    return item


def task_children(item):
    # CREATE_NO_WINDOW can still have a native Windows console host. It is
    # neither a conversion nor a training task; authenticate its exact image.
    expected = Path(os.environ['SystemRoot']) / 'System32/conhost.exe'
    children = []
    for child in item.children():
        if child.name().lower() == 'conhost.exe' and Path(child.exe()).resolve() == expected.resolve():
            continue
        children.append(child)
    return children


def run():
    qa_path = ROOT / 'conversion_profile_20261026_1030/WHOLE_GAME_EQUIVALENCE.json'
    qa = json.loads(qa_path.read_bytes())
    assert qa['passed'] and qa['all_frames_and_labels_byte_identical']
    for filename, digest in qa['successor_source_pins'].items():
        assert sha(filename) == digest
    assert not (ROOT / 'E_CONVERSION_V3_HANDOFF.json').exists()
    assert not (ROOT / 'E_CONVERSION_V3_CLAIM.json').exists()
    assert not (ROOT / 'FULL_TRAIN_THEN_TEN_V2_CLAIM.json').exists()
    assert not (ROOT / 'STOP_CONVERSION').exists()
    assert not (ROOT / 'STOP_FULL_TRAIN_THEN_TEN').exists()
    old_conversion = json.loads((ROOT / 'E_CONVERSION_V2_CLAIM.json').read_bytes())
    old_full = json.loads((ROOT / 'FULL_TRAIN_THEN_TEN_CLAIM.json').read_bytes())
    converter = process(old_conversion, 'combat_rebuild.drain_conversion_to_e_v2')
    full = process(old_full, 'combat_rebuild.full_training_then_ten_v1')
    full_progress = json.loads((ROOT / 'FULL_TRAIN_THEN_TEN_PROGRESS.json').read_bytes())
    assert full_progress['phase'] == 'waiting_registered_training_and_all_conversion'
    assert not task_children(full)
    suspended = []
    terminated = False
    try:
        # Freeze only the idle orchestrators for an atomic ownership transfer.
        # Their independent training/conversion children are never suspended.
        full.suspend(); suspended.append(full)
        converter.suspend(); suspended.append(converter)
        assert not task_children(full)
        state = json.loads((ROOT / 'E_CONVERSION_V2_PROGRESS.json').read_bytes())
        adopted = dict(state['jobs'])
        for child in task_children(converter):
            command = child.cmdline()
            assert 'combat_rebuild.finish_lane' in command
            index = command.index('combat_rebuild.finish_lane')
            raw, output = command[index + 1:index + 3]
            adopted.setdefault(raw, dict(pid=child.pid, create_time=child.create_time(),
                                         output=output, started=child.create_time()))
        for raw, record in adopted.items():
            try:
                child = process(record, 'combat_rebuild.finish_lane')
                command = child.cmdline(); index = command.index('combat_rebuild.finish_lane')
                assert command[index + 1] == raw and command[index + 2] == record['output']
            except psutil.NoSuchProcess:
                # Natural worker completion is classified by the successor.
                pass
        pins = {str(W / 'combat_rebuild' / name): sha(W / 'combat_rebuild' / name)
                for name in ('compact_fast_v2.py', 'finish_lane_v2.py',
                             'drain_conversion_to_e_v3.py', 'full_training_then_ten_v2.py')}
        handoff = dict(old_coordinator=old_conversion, old_full_coordinator=old_full,
                       progress=state, adopted_jobs=adopted, at=time.time(),
                       successor_source_pins=pins, qa=str(qa_path), qa_sha256=sha(qa_path),
                       trainer_interrupted=False, converter_workers_interrupted=False,
                       data_deleted=False, collection_started=False)
        write_json(ROOT / 'E_CONVERSION_V3_HANDOFF.json', handoff)
        full.terminate(); full.wait(10)
        converter.terminate(); converter.wait(10)
        terminated = True
    finally:
        if not terminated:
            for item in reversed(suspended):
                try:
                    item.resume()
                except psutil.NoSuchProcess:
                    pass
    launched = {}
    for module, stem, claim in (
        ('combat_rebuild.drain_conversion_to_e_v3', 'E_CONVERSION_V3', 'E_CONVERSION_V3_CLAIM.json'),
        ('combat_rebuild.full_training_then_ten_v2', 'FULL_TRAIN_THEN_TEN_V2', 'FULL_TRAIN_THEN_TEN_V2_CLAIM.json'),
    ):
        with (ROOT / (stem + '_STDOUT.txt')).open('xb') as out, (ROOT / (stem + '_STDERR.txt')).open('xb') as err:
            child = subprocess.Popen([sys.executable, '-X', 'utf8', '-X', 'faulthandler', '-B', '-m', module],
                                     cwd=W, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
        record = dict(pid=child.pid, create_time=psutil.Process(child.pid).create_time(),
                      entry=module, started=time.time())
        for _ in range(80):
            if child.poll() is not None:
                raise RuntimeError(module + ' exited during successor startup')
            if (ROOT / claim).exists():
                actual = json.loads((ROOT / claim).read_bytes())
                assert actual['pid'] == record['pid'] and abs(actual['create_time'] - record['create_time']) < .01
                break
            time.sleep(.1)
        else:
            raise RuntimeError(module + ' did not publish its claim')
        write_json(ROOT / (stem + '_PROCESS.json'), record)
        launched[module] = record
    write_json(ROOT / 'E_CONVERSION_V3_HANDOFF_RESULT.json', dict(completed=True, launched=launched,
               trainer_interrupted=False, active_converters_retained=True,
               old_coordinator_processes_gone=True, data_deleted=False, collection_started=False, at=time.time()))
    print(json.dumps(launched), flush=True)


if __name__ == '__main__':
    run()
