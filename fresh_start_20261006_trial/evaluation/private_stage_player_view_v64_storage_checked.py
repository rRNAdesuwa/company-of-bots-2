"""E-only staging successor: reuse fully hashed immutable E archive copies."""
from pathlib import Path
from types import SimpleNamespace
import ast
import hashlib
import inspect
import json
import os
import stat
import textwrap

from .private_stage_player_view_v23 import runtime_files,_clone

PLAN=None
RECEIPTS=[]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def no_reparse(path):
    for item in (Path(path),*Path(path).parents):
        if item.exists() and os.lstat(item).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('E archive reuse refuses reparse paths')

def _verified_e_archive_link(source,destination):
    source=Path(source).resolve();destination=Path(destination).absolute()
    assert PLAN is not None
    relative=source.relative_to(Path(PLAN['source_root']))
    key=relative.as_posix();item=PLAN['archives'][key]
    cached=Path(item['cache_path'])
    assert source.suffix.casefold()==cached.suffix.casefold()=='.sga'
    assert cached.is_relative_to(Path(PLAN['cache_root'])) and destination.is_relative_to(Path(PLAN['runtime_root']))
    assert cached.drive.casefold()==destination.drive.casefold()=='e:'
    no_reparse(cached);no_reparse(destination)
    # Every new namespace link is preceded by a complete content check.
    before=source.stat();before_cache=cached.stat()
    assert before.st_size==before_cache.st_size==item['bytes']
    assert digest(source)==digest(cached)==item['sha256']
    assert (source.stat().st_size,source.stat().st_mtime_ns)==(before.st_size,before.st_mtime_ns)
    assert (cached.stat().st_size,cached.stat().st_mtime_ns)==(before_cache.st_size,before_cache.st_mtime_ns)
    os.link(cached,destination)
    assert destination.samefile(cached)
    RECEIPTS.append(dict(source=str(source),cache=str(cached),destination=str(destination),
        bytes=item['bytes'],sha256=item['sha256'],same_E_file=True,F_write=False))

def verified_e_archive_link(source,destination):
    try:return _verified_e_archive_link(source,destination)
    except OSError as error:
        raise RuntimeError('Verified E archive link failed; full-copy fallback refused') from error

class _Staging(ast.NodeTransformer):
    def __init__(self):self.iterator=0;self.link=0
    def visit_For(self,node):
        if (isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Attribute)
            and isinstance(node.iter.func.value,ast.Name) and node.iter.func.value.id=='source'
            and node.iter.func.attr=='rglob' and len(node.iter.args)==1
            and isinstance(node.iter.args[0],ast.Constant) and node.iter.args[0].value=='*'):
            node.iter=ast.Call(func=ast.Name(id='_runtime_files',ctx=ast.Load()),args=[ast.Name(id='source',ctx=ast.Load())],keywords=[])
            self.iterator+=1
        return self.generic_visit(node)
    def visit_Call(self,node):
        if (isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
            and node.func.value.id=='os' and node.func.attr=='link'):
            node.func=ast.Name(id='_archive_link',ctx=ast.Load());self.link+=1
        return self.generic_visit(node)

def stage_battle_instance(*args,**kwargs):
    from promoter_coh2.battle_runtime import stage_battle_instance as original
    global PLAN
    plan_path=Path(os.environ['COH2_V64_E_ARCHIVE_PLAN'])
    assert digest(plan_path)==os.environ['COH2_V64_E_ARCHIVE_PLAN_SHA256']
    PLAN=json.loads(plan_path.read_bytes())
    assert Path(args[0]).resolve()==Path(PLAN['source_root'])
    target=Path(args[1]).resolve();assert target.is_relative_to(Path(PLAN['runtime_root']))
    assert target.drive.casefold()=='e:'
    no_reparse(target)
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    transform=_Staging();tree=transform.visit(tree);ast.fix_missing_locations(tree)
    assert transform.iterator==transform.link==1
    scope=dict(original.__globals__,_runtime_files=runtime_files,_archive_link=verified_e_archive_link)
    exec(compile(tree,__file__,'exec'),scope)
    manifest=scope[original.__name__](*args,**kwargs)
    receipt=target/'E_ARCHIVE_REUSE_RECEIPT.json'
    # The adapter calls staging twice. Preserve every link receipt across both.
    receipt.write_text(json.dumps(dict(plan=str(plan_path),plan_sha256=digest(plan_path),
        immutable_sga_only=True,source_writes=False,receipts=RECEIPTS),indent=2),encoding='utf8')
    manifest['private_staging_successor']=dict(excluded_top_level_directory='audit',
        immutable_archive_reuse_receipt=str(receipt),receipt_sha256=digest(receipt),
        mutable_files_remain_private=True,F_write=False)
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest

class _AdapterImport(ast.NodeTransformer):
    changed=0
    def visit_ImportFrom(self,node):
        if (node.module=='promoter_coh2.battle_runtime' and
            [n.name for n in node.names]==['stage_battle_instance','register_battle_build']):
            self.changed+=1
            return [ast.ImportFrom(module=__name__,names=[ast.alias(name='stage_battle_instance')],level=0),
                ast.ImportFrom(module=node.module,names=[ast.alias(name='register_battle_build')],level=0)]
        return node

def make_adapter(options):
    from collect_spectator_loop import make_adapter as original
    return _clone(original,_AdapterImport())(options)
