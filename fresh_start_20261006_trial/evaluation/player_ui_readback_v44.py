"""Normal UI inspection restricted to one freshly dispatched formal lifetime."""
from pathlib import Path
import hashlib,json,time
from .player_ui_readback_v42 import NormalUIReadback as Parent
from .player_formal_paths_v44 import FORMAL

R=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/recovery_v13')


def verify_dispatch(output,create_time,dispatch,dispatch_sha256):
    output=Path(output).resolve();dispatch=Path(dispatch).resolve()
    if output.parent!=FORMAL.resolve() or not output.name.startswith('player_view_v23_'):
        raise ValueError('UI readback requires the new formal V44 namespace')
    if dispatch.parent.parent.parent!=(R/'rollouts').resolve() or dispatch.name!='DISPATCH.json':
        raise ValueError('UI readback dispatch is outside the original cohort')
    raw=dispatch.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=dispatch_sha256:raise ValueError('UI dispatch SHA differs')
    job=json.loads(raw)
    if (job['schema']!='formal_player_view_v44_job_dispatch' or job['born_for_formal_sampling'] is not True or
        job['retries']!=0 or type(job['lane']) is not int or job['lane'] not in range(8) or
        dispatch.parent.name!=f"match_{job['lane']+1:02d}" or job['output']!=str(output) or
        not job['at']<=create_time<=time.time()):
        raise ValueError('UI readback is not a fresh formal native lifetime')
    return job


class NormalUIReadback(Parent):
    def __init__(self,*args,dispatch,dispatch_sha256,**kwargs):
        self.dispatch=dispatch;self.dispatch_sha256=dispatch_sha256
        super().__init__(*args,**kwargs)

    def _verify(self):
        import psutil
        verify_dispatch(self.output,self.create_time,self.dispatch,self.dispatch_sha256)
        process=psutil.Process(self.session.pid)
        if (process.create_time()!=self.create_time or
            Path(process.exe()).resolve()!=(self.output/'physical_instance/engine/Coh2Battle.exe').resolve()):
            raise ValueError('formal UI native lifetime/executable differs')
