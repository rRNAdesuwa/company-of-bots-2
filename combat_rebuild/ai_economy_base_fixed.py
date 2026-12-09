"""Same bounded no-selection control with only team-base preservation changed."""
import ast
from pathlib import Path
from . import ai_economy_control as probe
from .base_runtime import make_ai_backend

if __name__=='__main__':
    probe.runtime.make_ai_backend=make_ai_backend
    tree=ast.parse(Path(probe.__file__).read_bytes());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    class Namespace(ast.NodeTransformer):
        def visit_Constant(self,node):
            if node.value=='diagnostics/combat_rebuild_20261016/no_selection_control':return ast.copy_location(ast.Constant('diagnostics/combat_rebuild_20261016/no_selection_base_fixed'),node)
            return node
    node=Namespace().visit(node);scope=dict(probe.__dict__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope);scope['run']()
