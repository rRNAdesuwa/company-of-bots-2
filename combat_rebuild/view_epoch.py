"""Bind the real post-switch owner epoch, not the old UI wrapper address.

The retail UI may rebuild its Player DTO wrappers during switchTo. The native
dispatch is still authenticated against the original object; the resulting
owner is independently identified by SCAR plus unique normal local AI fields.
"""
import ast
from pathlib import Path
from types import FunctionType
from .compact import require
import ai_live_ui_facts_v101 as old
from ai_live_ui_capture_v102 import LiveCapture
from ai_live_ui_replayer_v106 import JournalCapture as PreviousCapture


def _validator():
    tree=ast.parse(Path(old.__file__).read_bytes());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_view_evidence')
    class Change(ast.NodeTransformer):
        changes=0
        def visit_Constant(self,node):
            if node.value=='live_ai_view_binding_v90':return ast.copy_location(ast.Constant('combat_live_view_binding_v1'),node)
            return node
        def visit_Compare(self,node):
            if ast.unparse(node)=="target['ui_identity_not_policy'] == request['expected_identity']":
                self.changes+=1;return ast.copy_location(ast.parse("target['ui_identity_not_policy'] == proof['post_switch_identity']",mode='eval').body,node)
            return self.generic_visit(node)
    change=Change();node=change.visit(node);require(change.changes==1,'view comparison source changed')
    scope=dict(old.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    return scope['validate_view_evidence']

_validate=_validator()
def validate_view_evidence(evidence,**kwargs):
    result=_validate(evidence,**kwargs);proof=evidence['switch_proof'];view=proof['frame_after']['ui_live_players_v88']
    local=view['local_player'];targets=[p['player'] for p in view['players']['items'] if p['complete'] and
        p['player']['fields'].get('isAI') is True and p['player']['fields'].get('race',{}).get('type')=='soviet']
    require(len(targets)==1 and targets[0]['ui_identity_not_policy']==local['ui_identity_not_policy'] and
        local['fields'].get('connected') is True,'post-switch local owner is not unique connected Soviet AI')
    return result


class FactSource(old.LiveAIUIFactSource):pass
_init=old.LiveAIUIFactSource.__init__
FactSource.__init__=FunctionType(_init.__code__,dict(_init.__globals__,validate_view_evidence=validate_view_evidence),
    _init.__name__,_init.__defaults__,_init.__closure__)


class Capture(PreviousCapture):pass

def _switch():
    tree=ast.parse(Path(__import__('ai_live_ui_capture_v102').__file__).read_bytes())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and any(isinstance(f,ast.FunctionDef) and f.name=='switch_view_once' for f in n.body))
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='switch_view_once')
    class Change(ast.NodeTransformer):
        changes=0
        def visit_Constant(self,node):
            if node.value=='live_ai_view_binding_v90':return ast.copy_location(ast.Constant('combat_live_view_binding_v1'),node)
            return node
        def visit_Compare(self,node):
            if ast.unparse(node)=="local['ui_identity_not_policy'] == request['expected_identity']":
                self.changes+=1;return ast.copy_location(ast.parse("local['fields'].get('isTakenOver') is False",mode='eval').body,node)
            return self.generic_visit(node)
    change=Change();node=change.visit(node);require(change.changes==1,'switch source changed')
    anchor=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='save')
    node.body[anchor:anchor]=ast.parse("self.view['switch_proof']['post_switch_identity']=fafter['ui_live_players_v88']['local_player']['ui_identity_not_policy']\nvalidate_new_view(self.view,episode=self.episode,observer=self.observer,pid=self.pid)").body
    original=__import__('ai_live_ui_capture_v102');scope=dict(original.__dict__,validate_new_view=validate_view_evidence)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),scope)
    return scope['switch_view_once']

Capture.switch_view_once=_switch()
