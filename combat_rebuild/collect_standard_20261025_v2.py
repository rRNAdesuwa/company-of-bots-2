"""One fresh Standard-AI game; the target coordinator owns retries and counting."""
import argparse
import ast
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from . import collect_base_epoch as base
from . import ai_runtime as runtime
from .shared_archive_backend_v2 import make_ai_backend
from .shared_archive_staging_v2 import MANIFEST
from .compressed_raw_storage_v1 import prepare
from .collection_recovery_v20261025 import snapshot_native_lifetimes

runtime.ROOT=runtime.DATA/'diagnostics/combat_rebuild_20261025/standard_target_2000'
runtime.make_ai_backend=make_ai_backend


def fixed_open():
    tree=ast.parse(Path(runtime.__file__).read_bytes())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='open_ai_match')
    changed=0
    for child in node.body:
        if isinstance(child,ast.ImportFrom) and child.module=='fresh_start_20261006_trial.learner.human_input_v68.private_files':
            child.module='combat_rebuild.private_profile_v20261025';changed+=1
        if isinstance(child,ast.ImportFrom) and child.module=='fresh_start_20261006_trial.learner.human_input_v68.startup_lease':
            child.module='combat_rebuild.startup_lease_v2';changed+=1
        if isinstance(child,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='existing' for t in child.targets):
            assert isinstance(child.value,ast.DictComp)
            child.value=ast.parse('snapshot_native_lifetimes()',mode='eval').body;changed+=1
    assert changed==3
    scope=dict(runtime.__dict__,snapshot_native_lifetimes=snapshot_native_lifetimes)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    return scope['open_ai_match']


_open=fixed_open()


@contextmanager
def open_compressed(options):
    prepare(options.output)
    with _open(options) as bound:
        yield bound


runtime.open_ai_match=open_compressed
_sources=base.collection.source_paths
base.collection.source_paths=lambda:list(dict.fromkeys([*_sources(),Path(__file__),
    Path(__file__).with_name('private_profile_v20261025.py'),Path(__file__).with_name('known_display_preferences_20261025.lua'),Path(__file__).with_name('startup_lease_v2.py'),Path(__file__).with_name('collection_recovery_v20261025.py'),
    Path(__file__).with_name('compressed_raw_storage_v1.py'),Path(__file__).with_name('shared_archive_backend_v2.py'),
    Path(__file__).with_name('shared_archive_staging_v2.py'),MANIFEST]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--lane',type=int,required=True);p.add_argument('--episode-index',type=int,required=True)
    p.add_argument('--ready',type=Path,required=True);p.add_argument('--ready-sha256',required=True);p.add_argument('--run',action='store_true')
    a=p.parse_args();assert a.lane in range(8) and 1<=a.episode_index<=999
    a.output=runtime.ROOT/f'lane_{a.lane:02d}';a.menu_refresh_game_seconds=.125;a.max_age_ticks=128
    native=base.collection.candidate(a.ready,a.ready_sha256)
    assert all(path.is_file() for path in base.collection.source_paths())
    assert not any((root/name).exists() for root in (a.output,runtime.ROOT,runtime.DATA) for name in ('STOP','STOP_AFTER_CURRENT'))
    if not a.run:
        print('preflight passed; no game launched');return 0
    report=base.collection.collect(a,a.episode_index,None,native)
    return 0 if report.get('raw_capture_closed') and not report.get('failure') else 1


if __name__=='__main__':raise SystemExit(main())
