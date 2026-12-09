"""Existing Standard-AI backend with verified shared-archive staging only."""
from pathlib import Path
from dataclasses import replace
import ast
from . import ai_runtime as original

def make_ai_backend(*args,**kwargs):
    tree=ast.parse(Path(original.__file__).read_bytes())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_ai_backend')
    imports=[n for n in node.body if isinstance(n,ast.ImportFrom) and n.module=='fresh_start_20261006_trial.evaluation.private_stage_player_view_v23']
    assert len(imports)==1;imports[0].module='combat_rebuild.shared_archive_staging_v1'
    anchor=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='scar' for t in n.targets))
    node.body[anchor:anchor]=ast.parse("text += '\\n' + BASE_PRESERVATION.read_text(encoding='utf8')").body
    scope=dict(original.__dict__,BASE_PRESERVATION=Path(__file__).with_name('base_preservation.scar'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    adapter,request,script,receipt=scope['make_ai_backend'](*args,**kwargs)
    adapter=type(adapter)(replace(adapter.configuration,bootstrap_timeout=180.))
    receipt.update(shared_archives=True,full_copy_fallback=False,startup_wait_seconds=180.,startup_timeout_root_cause_confirmed=False)
    return adapter,request,script,receipt
