"""Reuse byte-verified immutable archives; executables and user files stay private.

No running instance is reused. An existing closed instance supplies only SGA
archives which must equal the original retail bytes. Missing or changed pool
entries fail closed instead of silently copying tens of GiB per renderer.
"""
from pathlib import Path
import ast
import hashlib
import inspect
import json
import os
import textwrap

from .private_stage_player_view_v23 import _Iterator, runtime_files

POOL = Path(__file__).resolve().parents[2]/'audit/player_view_20261011/IMMUTABLE_ARCHIVE_POOL_V41_D.json'
_pool = None
_verified = {}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*2**20),b''):h.update(block)
    return h.hexdigest()


def _pool_link(source, target):
    global _pool
    source=Path(source).resolve();target=Path(target).resolve()
    if source.suffix.casefold()!='.sga' or target.suffix.casefold()!='.sga':
        raise ValueError('only immutable archives can share storage')
    if _pool is None:_pool=json.loads(POOL.read_bytes())
    item=_pool['archives'].get(str(source))
    if item is None:raise ValueError('archive missing from verified pool: '+str(source))
    local=Path(item['local']).resolve()
    if local.drive.casefold()!=target.drive.casefold() or local.suffix.casefold()!='.sga':
        raise ValueError('archive pool volume/type differs')
    before=(local.stat().st_size,local.stat().st_mtime_ns,source.stat().st_size,source.stat().st_mtime_ns)
    if _verified.get(str(source))!=before:
        if sha(local)!=item['sha256'] or sha(source)!=item['sha256']:
            raise ValueError('archive pool no longer equals retail bytes')
        _verified[str(source)]=before
    if target.exists():raise ValueError('new archive destination already exists')
    try:os.link(local,target)
    except OSError as error:raise ValueError('verified archive hardlink failed; no copy fallback') from error
    if not target.samefile(local):raise ValueError('archive hardlink identity differs')
    after=(local.stat().st_size,local.stat().st_mtime_ns,source.stat().st_size,source.stat().st_mtime_ns)
    if after!=before:raise ValueError('archive changed during staging')


def pool_link(source, target):
    # The original stage catches OSError and copies. Pool metadata/stat/hash
    # failures must also bypass that fallback, including missing pool files.
    try:return _pool_link(source,target)
    except OSError as error:
        raise ValueError('verified archive unavailable; no copy fallback') from error


class _ArchiveLink(ast.NodeTransformer):
    changed=0
    def visit_Call(self,node):
        if (isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name)
            and node.func.value.id=='os' and node.func.attr=='link'
            and [getattr(a,'id',None) for a in node.args]==['path','out']):
            node.func=ast.Name(id='_verified_archive_link',ctx=ast.Load());self.changed+=1
        return self.generic_visit(node)


def stage_battle_instance(*args,**kwargs):
    from promoter_coh2.battle_runtime import stage_battle_instance as original
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    iterator=_Iterator();tree=iterator.visit(tree)
    linker=_ArchiveLink();tree=linker.visit(tree);ast.fix_missing_locations(tree)
    if iterator.changed!=1 or linker.changed!=1:raise ValueError('staging substitution differs')
    scope=dict(original.__globals__,_private_runtime_files=runtime_files,_verified_archive_link=pool_link)
    exec(compile(tree,__file__,'exec'),scope)
    # Fail the original OSError copy fallback as well: sufficient space alone
    # is not authorization to create unbounded duplicate retained archives.
    manifest=scope[original.__name__](*args,**kwargs)
    manifest['immutable_archive_pool']=dict(path=str(POOL),sha256=sha(POOL),
        runtime_bytes_equal_retail=True,shared_only_SGA=True,mutable_files_private=True)
    (Path(args[1])/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest


class _AdapterImport(ast.NodeTransformer):
    changed=0
    def visit_ImportFrom(self,node):
        if (node.module=='promoter_coh2.battle_runtime' and
            [n.name for n in node.names]==['stage_battle_instance','register_battle_build']):
            self.changed+=1
            return [ast.ImportFrom(module='fresh_start_20261006_trial.evaluation.player_archive_pool_v41',
                names=[ast.alias(name='stage_battle_instance')],level=0),
                ast.ImportFrom(module=node.module,names=[ast.alias(name='register_battle_build')],level=0)]
        return node


def make_adapter(options):
    from collect_spectator_loop import make_adapter as original
    from .private_stage_player_view_v23 import _clone
    return _clone(original,_AdapterImport())(options)
