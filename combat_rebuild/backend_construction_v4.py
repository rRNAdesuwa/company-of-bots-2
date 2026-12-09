"""Independent runtime overlay for complete reviewed construction costs."""
import ast
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType
from . import backend as previous
from .construction_costs_v2 import extension
from .compact import sha


def make_backend(*args, **kwargs):
    original = previous.original
    raw = Path(original.__file__).read_bytes()
    tree = ast.parse(raw)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_backend")
    anchors = [i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "frozen" for t in n.targets)]
    if len(anchors) != 1:
        raise ValueError("private staging boundary changed")
    imports=[n for n in node.body if isinstance(n,ast.ImportFrom) and n.module=='evaluation.private_stage_player_view_v23']
    if len(imports)!=1:raise ValueError('private stage import boundary changed')
    imports[0].module='combat_rebuild.shared_archive_staging_v3';imports[0].level=0
    costs, proof = extension()
    extra = previous.EXTENSION.read_text(encoding="utf8") + "\n" + costs
    node.body[anchors[0]:anchors[0]] = ast.parse("combined += '\\n' + COMBAT_EXTENSION").body
    scope = dict(original.__dict__, COMBAT_EXTENSION=extra)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), __file__, "exec"), scope)
    backend = scope["make_backend"](*args, **kwargs)
    backend[3]["construction_cost_extension"] = proof
    backend[3]["shared_immutable_archives"] = True
    backend[3]["member_ability_adapter"] = dict(path=str(previous.EXTENSION),
                                               sha256=sha(previous.EXTENSION))
    return backend


_open = previous.lifecycle.open_match.__wrapped__
open_match = contextmanager(FunctionType(_open.__code__, dict(_open.__globals__, make_backend=make_backend),
                                        _open.__name__, _open.__defaults__, _open.__closure__))
