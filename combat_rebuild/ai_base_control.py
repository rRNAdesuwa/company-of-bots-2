"""No orders: diagnose removed base assets and normal construction legality."""
from . import ai_runtime as runtime
from .compact import W,write_json
from .ai_economy_control import Complete
from types import SimpleNamespace
from dataclasses import asdict
from pathlib import Path
import ast,json,os,time

def make_backend(*args,**kwargs):
    tree=ast.parse(Path(runtime.__file__).read_bytes());node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='make_ai_backend')
    anchor=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='scar' for x in n.targets))
    node.body[anchor:anchor]=ast.parse("text += '\\n' + DIAG_SCAR.read_text(encoding='utf8')").body
    scope=dict(runtime.__dict__,DIAG_SCAR=Path(__file__).with_name('base_diagnostic.scar'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    return scope['make_ai_backend'](*args,**kwargs)

def run():
    runtime.ROOT=runtime.DATA/'diagnostics/combat_rebuild_20261016/base_control_readonly2';runtime.make_ai_backend=make_backend
    out=runtime.ROOT/'lane_01/episode_001';assert not out.exists()
    native=json.loads((runtime.CODE/'native_live_ui_candidate_v102/DIAGNOSTIC_NATIVE.json').read_bytes())
    report=dict(pid=os.getpid(),started=time.time(),diagnostic_only=True,training_sample=False,tactical_commands=0,reads=[])
    b=None
    try:
        with runtime.open_ai_match(SimpleNamespace(output=out,speed=16,lane=1,candidate=native)) as b:
            start=time.monotonic();last=-200;seen=set()
            while time.monotonic()-start<240:
                r=b['poll'](.5);row=b['sampler'].last_completed_state_row
                if row:
                    a=row['own_auxiliary'];d=a['player_information']['domains'];game=a['game_time']
                    seen.update(x['blueprint'] for x in d['player_view_v23']['own_buildings'])
                    if game-last>=200:
                        from promoter_coh2.scar_channel import CapabilityScarChannel
                        # This one added command is read-only SCAR above. The
                        # collection channel's tactical whitelist stays intact.
                        ack=CapabilityScarChannel.checked(b['channel'],'COMBAT_BASE_DIAGNOSTIC',player_index=b['roles']['observer_player_index'])
                        report['reads'].append(dict(game=game,ack=asdict(ack),resources=a['resources']));last=game
                    report.update(game_seconds=game,buildings=sorted(seen),updated=time.time());write_json(out/'PROGRESS.json',report)
                    if game>=900:raise Complete('read-only base diagnosis complete')
                if r.terminal:report['natural_terminal']=True;break
            else:raise Complete('bounded diagnostic wall limit')
    except Complete as e:report['diagnostic_boundary']=str(e)
    except BaseException as e:report['failure']=type(e).__name__+': '+str(e);raise
    finally:
        if b:report['cleanup']=b['cleanup']
        report['finished']=time.time();write_json(out/'RESULT.json',report)

if __name__=='__main__':run()
