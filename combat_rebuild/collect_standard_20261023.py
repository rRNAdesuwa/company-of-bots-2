"""Continuous Standard AI demonstrations with transparent raw compression."""
from pathlib import Path
from contextlib import contextmanager
from dataclasses import replace
import inspect
import json
import psutil
import shutil
import time
from . import collect_base_epoch as previous
from . import ai_runtime as runtime
from . import compressed_raw_storage_v1 as storage

runtime.ROOT=runtime.DATA/'diagnostics/combat_rebuild_20261023/standard_continuous_001'
_backend=runtime.make_ai_backend

def make_backend(*args,**kwargs):
    adapter,request,script,receipt=_backend(*args,**kwargs)
    # Wait for the same real bootstrap proof; no successful world is invented.
    adapter=type(adapter)(replace(adapter.configuration,bootstrap_timeout=180.))
    receipt['startup_wait_seconds']=180.
    receipt['startup_timeout_root_cause_confirmed']=False
    return adapter,request,script,receipt

runtime.make_ai_backend=make_backend
_open=runtime.open_ai_match

@contextmanager
def open_compressed(args):
    output=Path(args.output)
    # Capacity exhaustion holds only new starts, never an arbitrary 80-GiB
    # whole-batch stop. Existing matches keep their natural lifecycle.
    while shutil.disk_usage(runtime.ROOT.parent.parent).free<24*1024**3:
        if any((p/n).exists() for p in (output.parent,runtime.ROOT,runtime.DATA) for n in ('STOP','STOP_AFTER_CURRENT')):
            raise RuntimeError('explicit stop while waiting for actual storage capacity')
        output.parent.mkdir(parents=True,exist_ok=True)
        (output.parent/'CAPACITY_WAIT.json').write_text(__import__('json').dumps(dict(at=time.time(),minimum_free_gib=24,
            reason='cannot allocate another lossless raw game; collector remains alive',no_data_deleted=True)),encoding='utf-8')
        time.sleep(10.)
    storage.prepare(output)
    with _open(args) as bound:
        yield bound

runtime.open_ai_match=open_compressed
_sources=previous.collection.source_paths
previous.collection.source_paths=lambda:[*_sources(),Path(__file__).resolve(),Path(storage.__file__).resolve()]

def retryable_pre_world(report,output):
    if report.get('natural_terminal') or report.get('journal_records',0) or report.get('raw_read_records',0):return False
    if not all(report.get('cleanup',{}).get(k) is True for k in ('private_native_gone','ports_released','loose_files_restored')):return False
    if report.get('failure')!='ValueError: real AI bootstrap failed: script/native bridge did not confirm start within 180.0s':return False
    session=report.get('session',{})
    try:
        if psutil.Process(session['pid']).create_time()==session['create_time']:return False
    except psutil.NoSuchProcess:pass
    except (KeyError,psutil.Error):return False
    episode=Path(report.get('runtime_report',{}).get('output',output))
    if any((episode/n).exists() and (episode/n).stat().st_size for n in ('CALLBACKS_V90.jsonl','BRACKET_JOURNAL_V94.jsonl')):return False
    return not any((p/n).exists() for p in (output,runtime.ROOT,runtime.DATA) for n in ('STOP','STOP_AFTER_CURRENT'))

def main():
    source=inspect.getsource(previous.collection.main)
    anchor="        if not report.get('raw_capture_closed') or report.get('failure'):return 1"
    assert source.count(anchor)==1 and source.count('    index=0\n')==1
    source=source.replace('    index=0\n','    index=0\n    startup_failures=0\n')
    source=source.replace(anchor,"""        if not report.get('raw_capture_closed') or report.get('failure'):
            if startup_failures<3 and retryable_pre_world(report,options.output):
                startup_failures+=1
                write_json(options.output/'STARTUP_RECOVERY.json',dict(failed_episode=index,attempt=startup_failures,
                    previous_failure_preserved=True,new_directory_required=True,at=time.time()))
                time.sleep(10.)
                continue
            return 1
        startup_failures=0""")
    scope=dict(previous.collection.__dict__,retryable_pre_world=retryable_pre_world)
    exec(compile(source,__file__,'exec'),scope)
    return scope['main']()

if __name__=='__main__':raise SystemExit(main())
