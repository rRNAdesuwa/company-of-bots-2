"""Reuse the already authenticated immutable view-proof digest per source.

The previous implementation rehashed the same megabyte-scale view proof for
every menu field. All facts, identity checks, history and admission stay exact.
"""
import ast
from pathlib import Path
from .view_epoch import FactSource as ReferenceSource
from .compact import require
import ai_live_ui_facts_v101 as original

class FactSource(ReferenceSource):pass

def method(name):
    tree=ast.parse(Path(original.__file__).read_bytes());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LiveAIUIFactSource')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
    class Reuse(ast.NodeTransformer):
        changes=0
        def visit_Call(self,node):
            if ast.unparse(node)=='digest(self.view_evidence)':
                self.changes+=1;return ast.copy_location(ast.parse("self.view_binding['view_evidence_sha256']",mode='eval').body,node)
            return self.generic_visit(node)
    reuse=Reuse();node=reuse.visit(node);require(reuse.changes>0,'expected repeated view proof digest missing')
    scope=dict(original.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    return scope[name]

FactSource._collect_ui=method('_collect_ui')
FactSource.snapshot=method('snapshot')
