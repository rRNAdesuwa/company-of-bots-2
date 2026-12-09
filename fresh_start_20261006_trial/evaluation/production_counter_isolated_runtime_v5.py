import time
"""Source-only diagnostic source/OS-file gates; no native launch or CLI."""
from pathlib import Path
import ast
import ctypes
import hashlib
import importlib.util
import json
import os

CODE=Path(__file__).resolve().parents[1]
DATA=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial')
TOOLCHAIN=DATA.parent/'fresh_start_20261004/toolchain'
GAME=Path('F:/Programs/Promoter_Game_training/E_work/game')
RETAIL=GAME # Physical pinned source; the E: game junction is never an approved source root.
PY=Path('C:/Users/14108/.conda/envs/Promoter_COH2/python.exe')
READY=CODE/'ops/production_counter_isolated_v5/SOURCE_READY.json'
BASE=CODE/'ops/reward_storage_recovery_v7.py'
BASE_SHA='ca5ef21c30caa7d0bd4e41c2747989b89ad16987ca5f45982de235d9b703b917'

def require(value,reason):
    if not value:raise ValueError(reason)

def metadata():
    require(hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA,'frozen metadata helper source changed')
    spec=importlib.util.spec_from_file_location('private_cost_v2_metadata',BASE)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m,m.kernel_api()

def allowed_source(path):
    path=Path(path)
    if path.is_relative_to(PY.parent):return PY.parent
    require(path.is_absolute() and '..' not in path.parts,'absolute source path required')
    roots=[root for root in (CODE,TOOLCHAIN,GAME,RETAIL) if path.is_relative_to(root)]
    require(roots,'source outside fixed approved roots')
    return roots[0]

NETWORK=CODE/'native_network_candidate'
NETWORK_READY_SHA='705e7bbd658af533ca4c2c903c5af3b48e8017c274d4ccb327b2b359af4342bf'
NETWORK_DLL=NETWORK/'build/bin/Release/coh2_player_bridge.dll'
NETWORK_DLL_SHA='1ad47d4e2d265893701fc931054371f2c84d184796eea9743aa9a5e2d424b38d'

def network_binding():
    # Exactly the bridge and opt-in already bound by successful formal V9
    # REPORTs. These source files remain held by SourceGate before this call.
    path=NETWORK/'SOURCE_READY.json'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==NETWORK_READY_SHA,'exact deployed network READY changed')
    x=json.loads(path.read_bytes())
    require(Path(x['hook_dll'])==NETWORK_DLL and x['hook_sha256']==NETWORK_DLL_SHA and
            x['expected_hook_sha256']==NETWORK_DLL_SHA and
            x['opt_in_environment']=={'COH2_TRIAL_NATIVE_NETWORK':'1'},'exact deployed bridge binding changed')
    require(hashlib.sha256(NETWORK_DLL.read_bytes()).hexdigest()==NETWORK_DLL_SHA,'deployed bridge bytes changed')
    for key in ('source_before','source_after','source_diff','build_certificate'):
        ref=x[key];p=Path(ref['path'])
        require(p.parent==NETWORK and hashlib.sha256(p.read_bytes()).hexdigest()==ref['sha256'],'network build provenance changed')
    after=json.loads((NETWORK/'SOURCE_AFTER.json').read_bytes())
    for ref in after['files']:
        p=Path(ref['path'])
        require(p.is_relative_to(NETWORK/'source') and p.resolve()==p and
                hashlib.sha256(p.read_bytes()).hexdigest()==ref['sha256'],'network source provenance changed')
    return dict(ready=str(path),ready_sha256=NETWORK_READY_SHA,hook_dll=str(NETWORK_DLL),
        hook_sha256=NETWORK_DLL_SHA,native_network_requested=True,actual_bootstrap_proved=False)

def required_sources():
    """Actual local import closure plus frozen toolchain package source files.

    Pinning old toolchain sources authorizes import of staging/API functions,
    never execution of old collector/watchdog/controller/launcher entrypoints.
    Tests/QA receipts are additional READY evidence, not imported production.
    """
    result={BASE,PY,CODE/'evaluation/__init__.py',CODE/'evaluation/run_production_counter_isolated_v5.py',
        CODE/'evaluation/trial_backend_counter_diagnostic_v5.py',Path(__file__).resolve(),
        CODE/'scar/render_trial_config.py',
        TOOLCHAIN/'tools/collect_spectator_loop.py',TOOLCHAIN/'tools/spectator_probe.py',
        TOOLCHAIN/'config/local_authorization.json',
        GAME/'Tools/WSciteAPI/BIA_ScarFunctions.api'}
    result.update((TOOLCHAIN/'src').rglob('*.py'))
    result.update((TOOLCHAIN/'tools').glob('*.py'))
    result.add(TOOLCHAIN/'native_hook/build_loop/bin/Release/coh2_player_bridge.dll')
    result.update(NETWORK/name for name in ('SOURCE_READY.json','SOURCE_BEFORE.json','SOURCE_AFTER.json','SOURCE.diff','BUILD_CERTIFICATE.json'))
    result.add(NETWORK_DLL)
    result.update(p for p in (NETWORK/'source').rglob('*') if p.is_file())
    # Original binaries/configuration actually consumed by staging and imports.
    result.update(RETAIL/name for name in ('RelicCoH2.exe','steam_api64.dll','RelicCoH2.module'))
    result.update((RETAIL).glob('*.dll'))
    result.update(PY.parent.glob('python*.dll'))
    result.update((PY.parent/'Lib/site-packages/psutil').glob('*.py'))
    result.update((PY.parent/'Lib/site-packages/psutil').glob('*.pyd'))
    result.update((TOOLCHAIN/'game_overlay').rglob('*.scar'))
    result.update((CODE/'scar/public_vp_probe_v2').rglob('*.scar'))
    result.update(CODE/'scar'/name for name in ('tech_construction_v4.scar','own_battle_metrics_v2.scar',
        'production_cost_shape_probe_v2.scar','production_cost_shape_callback_candidate_v3.scar',
        'production_own_queue_census_v2.scar','production_own_queue_callback_v1.scar',
        'production_own_resource_counter_shape_v1.scar','production_own_resource_counter_callback_v1.scar'))
    # Traverse relative evaluation imports, including components used by their
    # imported helpers; reject unknown actual module paths before READY.
    queue=[p for p in result if p.parent==CODE/'evaluation' and p.suffix=='.py']
    seen=set()
    while queue:
        path=queue.pop()
        if path in seen:continue
        seen.add(path);require(path.is_file(),'required local source missing: '+str(path))
        for node in ast.walk(ast.parse(path.read_text('utf-8'))):
            if not isinstance(node,ast.ImportFrom) or node.level!=1:continue
            names=[node.module.split('.')[0]] if node.module else [a.name for a in node.names]
            for name in names:
                local=CODE/'evaluation'/(name+'.py')
                require(local.is_file(),'unknown local import: '+str(local))
                if local not in result:result.add(local);queue.append(local)
    return sorted(result,key=str)

def raw_file(m,k,path,cap):
    path=Path(path);m.safe_path(path,DATA if path.is_relative_to(DATA) else allowed_source(path))
    h=m.open_shared(k,path)
    try:
        info=m.file_info(k,h,path)
        require(0<=info['bytes']<=cap and not info['reparse'] and not info['delete_pending'],
                'original file byte/object bound')
        digest,size,raw=m.handle_hash(k,h,info['bytes'],collect=True,metadata_meter=m.METADATA)
        require(size==info['bytes'] and m.file_info(k,h,path)==info,'held original file changed')
        again=m.open_shared(k,path)
        try:require(m.file_info(k,again,path)==info,'original file path replaced')
        finally:m.checked(k.CloseHandle(again))
        return raw,dict(path=str(path),sha256=digest,file=info,original_same_FD_SHARE7_stable=True)
    finally:m.checked(k.CloseHandle(h))

def publish(m,k,path,value):
    path=Path(path);m.safe_path(path.parent,DATA)
    raw=(json.dumps(value,ensure_ascii=True,indent=2)+'\n').encode()
    require(len(raw)<=64*1024**2,'finite diagnostic receipt bound')
    with path.open('xb')as f:f.write(raw);f.flush();os.fsync(f.fileno())
    actual,ref=raw_file(m,k,path,64*1024**2)
    require(actual==raw,'complete immutable diagnostic receipt readback')
    return ref

class StagedSourceHold:
    """Hash once before native creation, hold denying write/delete until exit."""
    def __init__(self,m,k,paths):
        self.m,self.k=m,k;self.handles=[];self.refs=[];self.closed=False
        try:
            for path in paths:
                path=Path(path);m.safe_path(path,DATA if path.is_relative_to(DATA) else allowed_source(path))
                h=k.CreateFileW(str(path),0x80000000,1,None,3,0,None)
                require(h not in (None,0,ctypes.c_void_p(-1).value),'original staged source hold failed')
                self.handles.append((h,path,None))
                info=m.file_info(k,h,path)
                require(0<info['bytes']<=64*1024**2 and not info['reparse'] and not info['delete_pending'],
                        'original staged source bound')
                digest,_,_=m.handle_hash(k,h,info['bytes'],collect=False,metadata_meter=m.METADATA)
                self.handles[-1]=(h,path,info);self.refs.append(dict(path=str(path),sha256=digest,file=info))
            self.check()
        except BaseException:self.close();raise
    def check(self):
        require(not self.closed,'staged source hold closed')
        for h,path,info in self.handles:
            require(info is not None and self.m.file_info(self.k,h,path)==info,'held staged source changed')
            other=self.m.open_shared(self.k,path)
            try:require(self.m.file_info(self.k,other,path)==info,'held staged source path replaced')
            finally:self.m.checked(self.k.CloseHandle(other))
    def close(self):
        if self.closed:return
        errors=[]
        for h,path,info in reversed(self.handles):
            try:self.m.checked(self.k.CloseHandle(h))
            except BaseException as exc:errors.append(str(path)+': '+repr(exc))
        self.handles=[];self.closed=True;require(not errors,'staged source HANDLE closure failed: '+repr(errors))

class SourceGate:
    """Hold exact READY+source objects denying write/delete until final close."""
    def __init__(self,expected_sha):
        self.m,self.k=metadata();self.handles=[];self.closed=False
        try:
            raw,self.reference=raw_file(self.m,self.k,READY,4*1024**2)
            require(self.reference['sha256']==expected_sha,'explicit READY SHA mismatch')
            self.value=json.loads(raw)
            require(self.value.get('schema')=='production_counter_isolated_ready_v1' and
                    self.value.get('status')=='PASS_COMPLETE_INDEPENDENT_SOURCE_QA_ROOT_TESTS' and
                    self.value.get('diagnostic_only') is True and self.value.get('training_eligible') is False,
                    'complete independently reviewed diagnostic READY required')
            pins=self.value.get('pins');require(type(pins) is list,'READY pins required')
            paths=[Path(row['path']) for row in pins]
            require(len(paths)==len(set(paths)) and set(required_sources())<=set(paths),
                    'complete actual dependency pins required')
            records=[dict(path=str(READY),sha256=expected_sha),*pins]
            for row in records:
                path=Path(row['path']);self.m.safe_path(path,allowed_source(path))
                # FILE_SHARE_READ only: keep imports/loads readable, prevent
                # source replacement/writes throughout this original lifetime.
                h=self.k.CreateFileW(str(path),0x80000000,1,None,3,0,None)
                require(h not in (None,0,ctypes.c_void_p(-1).value),'source hold failed: '+str(path))
                self.handles.append((h,path,None))
                info=self.m.file_info(self.k,h,path)
                require(not info['reparse'] and not info['delete_pending'] and info['bytes']<=64*1024**2,
                        'bounded original source object')
                digest,_,_=self.m.handle_hash(self.k,h,info['bytes'],collect=False,metadata_meter=self.m.METADATA)
                require(digest==row['sha256'],'held actual source SHA changed: '+str(path))
                self.handles[-1]=(h,path,info)
            self.check()
            for key,status in (('independent_source_QA','PASS_COMPLETE_SOURCE_QA'),('root_actual_tests','PASS_ROOT_ACTUAL_TESTS')):
                receipt=self.value[key];blob,ref=raw_file(self.m,self.k,Path(receipt['path']),8*1024**2)
                data=json.loads(blob)
                require(ref['sha256']==receipt['sha256'] and data.get('status')==status,
                        'complete bound QA/tests receipt required')
                receipt_pins=data['pins']
                require(type(receipt_pins) is list and len(receipt_pins)==len(pins) and
                    {str(Path(x['path'])):x['sha256'] for x in receipt_pins}==
                    {str(Path(x['path'])):x['sha256'] for x in pins},
                    'complete QA/tests must bind every actual dependency SHA, not only entrypoints')
        except BaseException:
            self.close();raise
    def check(self):
        require(not self.closed,'source gate closed')
        for h,path,info in self.handles:
            require(info is not None and self.m.file_info(self.k,h,path)==info,'held source object changed')
            again=self.m.open_shared(self.k,path)
            try:require(self.m.file_info(self.k,again,path)==info,'held source path replaced')
            finally:self.m.checked(self.k.CloseHandle(again))
    def close(self):
        if self.closed:return
        errors=[]
        for h,path,info in reversed(self.handles):
            try:self.m.checked(self.k.CloseHandle(h))
            except BaseException as exc:errors.append(str(path)+': '+repr(exc))
        self.handles=[];self.closed=True
        require(not errors,'source HANDLE closure failed: '+repr(errors))

def mutable_roster_snapshot(m,k,path,deadline):
    """At most three stable same-FD reads of one original roster identity.

    Only a concurrent content update permits another read. Path replacement,
    identity loss, byte bounds, source failures and deadline always fail closed.
    This is neither another game attempt nor a renewed diagnostic budget.
    """
    path=Path(path)
    require(path.name=='__promoter_session_observer.txt' and
        path.parent.name=='user','only private mutable roster snapshot')
    m.safe_path(path,DATA/'diagnostics/production_cost_native_v1')
    h=m.open_shared(k,path)
    try:
        anchor=m.file_info(k,h,path)
        def same_original(info):
            return all(info[n]==anchor[n]for n in ('volume_serial','file_id','creation_filetime','final_path')) and info['links']==info['standard_links']==1 and not info['reparse'] and not info['delete_pending']
        require(same_original(anchor),'original mutable roster identity invalid')
        for attempt in range(3):
            require(time.monotonic()<deadline,'roster snapshot diagnostic budget expired')
            require(same_original(m.file_info(k,h,path)),'mutable original roster identity changed')
            try:raw,ref=raw_file(m,k,path,256*1024)
            except ValueError as exc:
                if str(exc) not in ('held original file changed','original file path replaced'):raise
                current=m.open_shared(k,path)
                try:require(same_original(m.file_info(k,current,path)),'mutable roster path identity replaced')
                finally:m.checked(k.CloseHandle(current))
                require(same_original(m.file_info(k,h,path)),'mutable original roster identity changed')
                if attempt==2:raise
                continue
            require(time.monotonic()<deadline,'roster snapshot diagnostic budget expired')
            require(same_original(ref['file']),'mutable roster path replaced')
            return raw,ref
        raise ValueError('no stable original mutable roster snapshot')
    finally:m.checked(k.CloseHandle(h))
