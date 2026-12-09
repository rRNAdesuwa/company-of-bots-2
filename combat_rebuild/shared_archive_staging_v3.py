"""Share verified immutable archives; never silently copy one per game."""
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,inspect,json,msvcrt,os,shutil,textwrap
from .compact import W
from fresh_start_20261006_trial.evaluation.private_stage_player_view_v23 import _clone
from .runtime_files_20261025 import runtime_files

MANIFEST=W/'combat_rebuild/archive_pool_20261023/MANIFEST.json'
_plan=None
_receipts=[]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def plan():
    global _plan
    if _plan is None:
        _plan=json.loads(MANIFEST.read_bytes())
        assert _plan['completed'] and _plan['source_game_unchanged']
    return _plan

def archive_link(source,destination):
    """RuntimeError deliberately prevents the old OSError full-copy fallback."""
    try:
        p=plan();source=Path(source).resolve();destination=Path(destination)
        item=p['archives'][source.relative_to(Path(p['source_root'])).as_posix()]
        stat=source.stat()
        assert (stat.st_size,stat.st_mtime_ns,stat.st_ino)==(item['bytes'],item['source_mtime_ns'],item['source_file_id'])
        base=Path(item['cache']);pool=Path(p['pool_root'])
        assert base.is_relative_to(pool) and base.stat().st_size==item['bytes'] and base.stat().st_mtime_ns==item['cache_mtime_ns']
        # Ordinary links need no byte-range lock. Windows denies reads of a
        # locked byte even before LK_LOCK can wait; never inspect that byte.
        for cache in [base,*sorted(pool.glob(base.stem+'_replica_*.sga'))]:
            cs=cache.stat()
            assert cs.st_size==item['bytes'] and cs.st_mtime_ns==item['cache_mtime_ns']
            if cs.st_nlink>=900:continue
            os.link(cache,destination)
            assert destination.samefile(cache)
            _receipts.append(dict(source=str(source),destination=str(destination),cache=str(cache),sha256=item['sha256'],
                content_hash_verified_at_pool_creation=True,samefile=True,per_game_archive_copy=False,uncontended_existing_replica=True))
            return
        with (pool/(base.stem+'.replica.lock')).open('a+b') as lock:
            if os.fstat(lock.fileno()).st_size==0:lock.write(b'0');lock.flush()
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
            try:
                for generation in range(10000):
                    cache=base if generation==0 else base.with_name(base.stem+f'_replica_{generation:04d}.sga')
                    if not cache.exists():
                        if shutil.disk_usage(pool).free<item['bytes']+24*1024**3:
                            raise RuntimeError('insufficient space for one shared archive replica; per-game copying prohibited')
                        temp=cache.with_suffix('.pending')
                        assert not temp.exists()
                        shutil.copy2(base,temp)
                        assert digest(temp)==item['sha256']
                        os.replace(temp,cache)
                    if cache.stat().st_nlink>=900:continue
                    assert cache.stat().st_size==item['bytes'] and cache.stat().st_mtime_ns==item['cache_mtime_ns']
                    os.link(cache,destination)
                    assert destination.samefile(cache)
                    _receipts.append(dict(source=str(source),destination=str(destination),cache=str(cache),sha256=item['sha256'],
                        content_hash_verified_at_pool_creation=True,samefile=True,shared_replica=generation,per_game_archive_copy=False))
                    return
                raise RuntimeError('shared archive replica limit exhausted')
            finally:
                lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
    except OSError as error:
        raise RuntimeError('shared archive link failed; per-game full-copy fallback prohibited: '+repr(error)) from error

def stage_battle_instance(*args,**kwargs):
    from promoter_coh2.battle_runtime import stage_battle_instance as original
    class Rewrite(ast.NodeTransformer):
        iterator=0
        link=0
        def visit_For(self,node):
            if ast.unparse(node.iter)=="source.rglob('*')":
                self.iterator+=1;node.iter=ast.parse('runtime_files(source)',mode='eval').body
            return self.generic_visit(node)
        def visit_Call(self,node):
            if ast.unparse(node.func)=='os.link':
                self.link+=1;node.func=ast.Name(id='archive_link',ctx=ast.Load())
            return self.generic_visit(node)
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)));rewrite=Rewrite();tree=rewrite.visit(tree)
    assert rewrite.iterator==rewrite.link==1
    scope=dict(original.__globals__,runtime_files=runtime_files,archive_link=archive_link)
    exec(compile(ast.fix_missing_locations(tree),__file__,'exec'),scope)
    result=scope[original.__name__](*args,**kwargs)
    target=Path(args[1]);receipt=target/'SHARED_ARCHIVE_RECEIPT.json'
    receipt.write_text(json.dumps(dict(manifest=str(MANIFEST),manifest_sha256=digest(MANIFEST),links=_receipts,
        immutable_sga_only=True,mutable_files_private=True,per_game_archive_copy=False)),encoding='utf-8')
    result['shared_archive_receipt']=str(receipt)
    (target/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

class AdapterImport(ast.NodeTransformer):
    changed=0
    def visit_ImportFrom(self,node):
        if node.module=='promoter_coh2.battle_runtime' and [n.name for n in node.names]==['stage_battle_instance','register_battle_build']:
            self.changed+=1
            return [ast.ImportFrom(module=__name__,names=[ast.alias(name='stage_battle_instance')],level=0),
                    ast.ImportFrom(module=node.module,names=[ast.alias(name='register_battle_build')],level=0)]
        return node

def make_adapter(options):
    from collect_spectator_loop import make_adapter as original
    return _clone(original,AdapterImport())(options)
