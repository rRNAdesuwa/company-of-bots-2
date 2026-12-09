"""Fresh, silent, compressed Standard-versus-Standard collection lifetime."""
import argparse,ast,json
from pathlib import Path
from . import collect_standard_20261026 as prior
from . import collect_standard_20261025_v2 as foundation
from . import ai_runtime as runtime
from .collection_storage_policy_v20261026 import DATA,ROOT,OUT,READY,READY_SHA
from .compact import sha

runtime.ROOT=ROOT
tree=ast.parse(Path(runtime.__file__).read_bytes())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='open_ai_match')
changed=0
for n in node.body:
    if isinstance(n,ast.ImportFrom) and n.module=='fresh_start_20261006_trial.learner.human_input_v68.private_files':
        n.module='combat_rebuild.private_silent_profile_v20261026';changed+=1
    if isinstance(n,ast.ImportFrom) and n.module=='fresh_start_20261006_trial.learner.human_input_v68.startup_lease':
        n.module='combat_rebuild.startup_lease_v2';changed+=1
    if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='existing' for t in n.targets):
        if not isinstance(n.value,ast.DictComp):raise ValueError('native lifetime inventory changed')
        n.value=ast.parse('snapshot_native_lifetimes()',mode='eval').body;changed+=1
if changed!=3:raise ValueError('unexpected collection runtime source')
# Preserve all installed cleanup, shared-archive, normal-view and timeout fixes.
scope=dict(foundation._open.__wrapped__.__globals__,ROOT=ROOT)
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
foundation._open=scope['open_ai_match']
base=prior.base
old_sources=base.collection.source_paths
base.collection.source_paths=lambda:list(dict.fromkeys([*old_sources(),Path(__file__),
    Path(__file__).with_name('private_silent_profile_v20261026.py'),Path(__file__).with_name('collection_storage_policy_v20261026.py')]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--lane',type=int,required=True);p.add_argument('--episode-index',type=int,required=True);p.add_argument('--run',action='store_true')
    a=p.parse_args()
    if a.lane not in range(8) or not 1<=a.episode_index<=999:raise ValueError('invalid fresh lane or episode')
    a.output=ROOT/f'lane_{a.lane:02d}';a.ready=READY;a.ready_sha256=READY_SHA;a.menu_refresh_game_seconds=.125;a.max_age_ticks=128
    authorization=json.loads((OUT/'AUTHORIZATION.json').read_bytes())
    if not authorization.get('user_authorized_resume_if_capacity') or authorization['new_root']!=str(ROOT):raise ValueError('new continuation authorization missing')
    # Historical STOP_AFTER_CURRENT is preserved, and superseded only for this new namespace.
    for path,expected in authorization['preserved_historical_stops'].items():
        if sha(path)!=expected:raise ValueError('historical stop changed')
    if any((p/n).exists() for p in (a.output,ROOT,OUT) for n in ('STOP','STOP_AFTER_CURRENT')) or (DATA/'STOP').exists():raise ValueError('current explicit stop')
    native=base.collection.candidate(READY,READY_SHA)
    if not a.run:print('fresh silent Standard-AI collection preflight passed; no game launched');return 0
    report=base.collection.collect(a,a.episode_index,None,native)
    return 0 if report.get('raw_capture_closed') and not report.get('failure') else 1
if __name__=='__main__':raise SystemExit(main())
