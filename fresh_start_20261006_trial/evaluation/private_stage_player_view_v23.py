"""Private successor staging: exclude the unpacking audit from game copies.

The pinned original modules remain unchanged. Their reviewed function bodies
are cloned with exactly one filesystem iterator/import substitution each.
Only the top-level audit directory is excluded, never a runtime Data folder.
"""
from pathlib import Path
import ast
import inspect
import os
import textwrap


def runtime_files(source):
    source=Path(source).resolve()
    for root,dirs,files in os.walk(source):
        if Path(root)==source:
            dirs[:]=[d for d in dirs if d.casefold()!='audit']
        for name in files:yield Path(root)/name


def _clone(function,transform,globals_extra=None):
    tree=ast.parse(textwrap.dedent(inspect.getsource(function)))
    tree=transform.visit(tree);ast.fix_missing_locations(tree)
    if transform.changed!=1:raise ValueError('reviewed private staging substitution differs')
    scope=dict(function.__globals__,**(globals_extra or {}))
    exec(compile(tree,__file__,'exec'),scope)
    return scope[function.__name__]


class _Iterator(ast.NodeTransformer):
    changed=0
    def visit_For(self,node):
        if (isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Attribute)
            and isinstance(node.iter.func.value,ast.Name) and node.iter.func.value.id=='source'
            and node.iter.func.attr=='rglob' and len(node.iter.args)==1
            and isinstance(node.iter.args[0],ast.Constant) and node.iter.args[0].value=='*'):
            node.iter=ast.Call(func=ast.Name(id='_private_runtime_files',ctx=ast.Load()),
                               args=[ast.Name(id='source',ctx=ast.Load())],keywords=[])
            self.changed+=1
        return self.generic_visit(node)


def stage_battle_instance(*args,**kwargs):
    from promoter_coh2.battle_runtime import stage_battle_instance as original
    stage=_clone(original,_Iterator(),{'_private_runtime_files':runtime_files})
    manifest=stage(*args,**kwargs)
    manifest['private_staging_successor']=dict(excluded_top_level_directory='audit',
        runtime_asset_contents_unchanged=True,original_function_source_unchanged=True)
    path=Path(args[1])/'manifest.json'
    import json
    path.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest


class _AdapterImport(ast.NodeTransformer):
    changed=0
    def visit_ImportFrom(self,node):
        if (node.module=='promoter_coh2.battle_runtime' and
            [n.name for n in node.names]==['stage_battle_instance','register_battle_build']):
            self.changed+=1
            return [ast.ImportFrom(module='fresh_start_20261006_trial.evaluation.private_stage_player_view_v23',
                names=[ast.alias(name='stage_battle_instance')],level=0),
                ast.ImportFrom(module=node.module,names=[ast.alias(name='register_battle_build')],level=0)]
        return node


def make_adapter(options):
    from collect_spectator_loop import make_adapter as original
    return _clone(original,_AdapterImport())(options)
