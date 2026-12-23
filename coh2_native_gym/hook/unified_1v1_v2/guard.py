"""Read-only comparison against the most recent 335+2 manifest and U1 inputs."""
from pathlib import Path
import json
from policy import ROOT, BUILD, sha, require

BASE=ROOT/'hook/build/tactical_v2/pairs_before.json'


def stat(p):
    s=p.stat()
    return [s.st_size,s.st_mtime_ns,sha(p)]


def inventory():
    original=json.loads(BASE.read_text('utf8'))
    require(len(original)==337,'historical manifest size')
    files=set(Path(f) for f in original)
    for tree in ['hook/p5','hook/p6','hook/tactical_v2','hook/src','ttc2',
                 '../coh2_multimodal_jepa/verified/phase2','../coh2_multimodal_jepa/verified/phase3']:
        files.update(f.resolve() for f in (ROOT/tree).rglob('*') if f.is_file() and '__pycache__' not in f.parts)
    files.update(ROOT.glob('*.py'))
    files.update(ROOT.glob('*.scar'))
    files.update((ROOT/'hook/build').glob('**/coh2_fastsim_bridge.dll'))
    files={f for f in files if not any(t in f.parts for t in ('unified_1v1','realtime_unified_1v1','unified_1v1_v2','realtime_unified_1v1_v2'))}
    return original,{str(p):stat(p) for p in sorted(files)}


def verify(snapshot=None):
    if snapshot is None:
        snapshot=json.loads((ROOT/'hook/build/unified_1v1/guard_before.json').read_text('utf8'))
    original,now=inventory()
    require(len(snapshot)==len(now)==405,'extended manifest size')
    diff=[p for p,v in original.items() if now.get(p)!=v]
    extra=[] if snapshot is None else [p for p in snapshot.keys()|now.keys() if snapshot.get(p)!=now.get(p)]
    report=dict(historical_count=len(original),historical_diff=diff,extended_count=len(now),extended_diff=extra)
    require(not diff and not extra,str(report))
    return report,now


if __name__=='__main__':
    report,_=verify()
    (BUILD/'guard_result.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report)
