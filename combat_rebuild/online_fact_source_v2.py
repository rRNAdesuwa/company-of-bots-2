"""Identical model-owner facts without an unused copy of the whole live ledger.

The raw journal, full ordered live ledger, every evidence check and admitted
fact are retained. The live path has no CAS consumer of ledger_before. Copy
only semantic containers using the existing alias-preserving clone routine.
"""
import ast,inspect,textwrap
from types import FunctionType
from .online import FastSource as PreviousSource
from fresh_start_20261006_trial.evaluation.human_semantic_copy_v80 import clone


class FactSource(PreviousSource):
    pass


def copy_function(function):
    copied=FunctionType(function.__code__,dict(function.__globals__,deepcopy=clone),
        function.__name__,function.__defaults__,function.__closure__)
    copied.__kwdefaults__=function.__kwdefaults__
    return copied


# Retain the original zero-argument super closure while replacing precisely
# one unused assignment. No source validation or live ledger call is removed.
original=PreviousSource.__init__
tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
function=tree.body[0]
changes=0
for statement in function.body:
    if isinstance(statement,ast.Assign) and len(statement.targets)==1 and ast.unparse(statement.targets[0])=='self.ledger_before':
        if ast.unparse(statement.value)!='None if ledger is None else ledger.export_state()':
            raise ValueError('unexpected model ledger export implementation')
        statement.value=ast.Constant(None);changes+=1
if changes!=1:raise ValueError('one unused model ledger export expected')
# Compiling inside the original class name recreates its __class__ freevar.
class_node=ast.ClassDef(name='ModelLiveUIFactSource',bases=[ast.Name(id='object',ctx=ast.Load())],
    keywords=[],body=[function],decorator_list=[])
scope={};exec(compile(ast.fix_missing_locations(ast.Module(body=[class_node],type_ignores=[])),__file__,'exec'),original.__globals__,scope)
code=scope['ModelLiveUIFactSource'].__init__.__code__
if code.co_freevars!=original.__code__.co_freevars:raise ValueError('model source super closure changed')
FactSource.__init__=FunctionType(code,dict(original.__globals__,deepcopy=clone),original.__name__,original.__defaults__,original.__closure__)
FactSource.__init__.__kwdefaults__=original.__kwdefaults__
for name in ('_collect_ui','snapshot','_commander_closure'):
    if hasattr(PreviousSource,name):setattr(FactSource,name,copy_function(getattr(PreviousSource,name)))
