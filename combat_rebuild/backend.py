"""Private runtime overlay; never edits the old backend or an active instance."""
import ast
from contextlib import contextmanager
import hashlib
from pathlib import Path
from types import FunctionType
from fresh_start_20261006_trial.learner.human_input_v68 import backend_model_v112 as original
from fresh_start_20261006_trial.learner.human_input_v68 import lifecycle_model_v112 as lifecycle

EXTENSION=Path(__file__).with_name('member_abilities.scar')


def make_backend(*args,**kwargs):
    raw=Path(original.__file__).read_bytes();tree=ast.parse(raw)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_backend')
    anchors=[i for i,n in enumerate(node.body) if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=='frozen' for t in n.targets)]
    assert len(anchors)==1,'private SCAR staging boundary changed'
    node.body[anchors[0]:anchors[0]]=ast.parse("combined += '\\n' + COMBAT_MEMBER_EXTENSION.read_text(encoding='utf8')").body
    scope=dict(original.__dict__,COMBAT_MEMBER_EXTENSION=EXTENSION)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(Path(__file__)), 'exec'),scope)
    backend=scope['make_backend'](*args,**kwargs)
    backend[3]['member_ability_adapter']=dict(path=str(EXTENSION),sha256=hashlib.sha256(EXTENSION.read_bytes()).hexdigest(),
        original_backend_sha256=hashlib.sha256(raw).hexdigest(),old_source_modified=False)
    return backend


_open=lifecycle.open_match.__wrapped__
open_match=contextmanager(FunctionType(_open.__code__,dict(_open.__globals__,make_backend=make_backend),
    _open.__name__,_open.__defaults__,_open.__closure__))
