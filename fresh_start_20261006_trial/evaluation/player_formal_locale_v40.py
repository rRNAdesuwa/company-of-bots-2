"""Read ordinary display language only from this freshly dispatched formal game.

The diagnostic locale reader remains frozen. A path rename alone cannot adopt
private data: the immutable formal dispatch must precede the exact native
lifetime, and the executable and warnings log must belong to its new instance.
"""
from pathlib import Path
import hashlib,json,re,time
import psutil

W=Path(__file__).resolve().parents[2]
E=W/'audit/player_view_20261011/private_runtime/formal_v40'
R=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/recovery_v13')


def read_owned_native_locale(pid,create_time,output,*,dispatch,dispatch_sha256):
    output=Path(output).resolve();dispatch=Path(dispatch).resolve()
    if output.parent!=E.resolve() or not re.fullmatch(r'player_view_v23_[0-9a-f]{32}',output.name):
        raise ValueError('locale evidence requires a newly owned formal V40 output')
    if (dispatch.parent.parent.parent!=(R/'rollouts').resolve() or
        not dispatch.parent.parent.name.startswith('round_') or dispatch.name!='DISPATCH.json'):
        raise ValueError('locale formal dispatch is outside the canonical cohort')
    raw=dispatch.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=dispatch_sha256:
        raise ValueError('locale formal dispatch SHA mismatch')
    job=json.loads(raw)
    if (job.get('schema')!='formal_player_view_v40_job_dispatch' or
        job.get('born_for_formal_sampling') is not True or job.get('retries')!=0 or
        type(job.get('lane')) is not int or job['lane'] not in range(8) or
        dispatch.parent.name!=f"match_{job['lane']+1:02d}" or
        job.get('output')!=str(output) or not job['at']<=create_time<=time.time()):
        raise ValueError('locale evidence is not a fresh formal native lifetime')
    process=psutil.Process(pid)
    if process.create_time()!=create_time or Path(process.exe()).resolve()!=(output/'physical_instance/engine/Coh2Battle.exe').resolve():
        raise ValueError('locale native lifetime/executable identity mismatch')
    source=output/'physical_instance/user/warnings.log'
    with source.open('rb') as stream:prefix=stream.read(32768)
    if re.findall(rb"GAME -- (?:steam|platform) returned language '([^']+)'",prefix)!=[b'english',b'english']:
        raise ValueError('native display language not audited')
    end=prefix.index(b"GAME -- platform returned language 'english'")
    end=prefix.index(b'\n',end)+1;prefix=prefix[:end]
    return dict(schema='owned_native_display_locale_v23',pid=pid,create_time=create_time,
        language='english',verified_at=time.time(),warnings=str(source),warnings_prefix_bytes=end,
        warnings_prefix_sha256=hashlib.sha256(prefix).hexdigest())
