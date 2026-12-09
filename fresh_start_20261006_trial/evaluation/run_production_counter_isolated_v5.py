"""SOURCE_ONLY complete OWN diagnostic candidate; execution requires external READY.

Private UUID instance, private diagnostic lock, one original native creation,
owned Python supervisor, bounded original ACKs. No formal match limit or policy,
reward, production mask, learner or canonical eight-lane channel mutation.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import ctypes
import hashlib
import json
import msvcrt
import os
import sys
import time

CODE=Path(__file__).resolve().parents[1]
if __package__ in (None,''):
    sys.path.insert(0,str(CODE));__package__='evaluation'
from .production_counter_roster_json_v1 import observer_evidence_json
from .production_counter_isolated_runtime_v5 import SourceGate,StagedSourceHold,DATA,PY,require,raw_file,publish
from .production_diagnostic_isolation_v1 import diagnostic_paths,reject_reparse_ancestors
from .production_diagnostic_owned_job_candidate_v3 import run_owned_python_budget,windows_api

ENTRY=Path(__file__).resolve()
PARENT=DATA/'diagnostics/production_cost_native_v1'
LOCK=PARENT/'diagnostic_instance_v2.lock'
from .production_counter_root_publisher_v1 import PRIVATE_ROOT

def publication_directory(identifier):
    import re
    require(type(identifier) is str and re.fullmatch('[0-9a-f]{32}',identifier), 'fresh counter UUID required')
    path=PRIVATE_ROOT/identifier
    reject_reparse_ancestors(path)
    require(path.resolve()==path.absolute(), 'counter publication path redirected')
    return path

def require_empty_publication(identifier):
    path=publication_directory(identifier)
    require(path.is_dir() and not any(path.iterdir()), 'fresh empty admitted counter publication directory required')
    return path

def fixed_paths(identifier,admitted=False):
    if not admitted:return diagnostic_paths(identifier,PARENT/identifier/'run')
    from .production_diagnostic_callback_transport_v6 import bound_paths
    root=PARENT/identifier
    return bound_paths(dict(root=root,run=root/'run',instance=root/'instance',engine=root/'instance/engine',
        user=root/'instance/user',command=root/'instance/engine/promoter_capability_runtime/command.txt',
        ack=root/'instance/user/__promoter_capability_ack.txt'))

def identity(pid):
    import psutil
    p=psutil.Process(pid)
    return dict(pid=pid,create_time=p.create_time(),exe=p.exe(),argv=p.cmdline())

def prior_lifetimes(gate):
    """No prior incomplete/unknown admission may be retried or bypassed."""
    for path in PARENT.iterdir():
        if not path.is_dir():continue
        reject_reparse_ancestors(path)
        admission=path/'run/ADMISSION.json';final=path/'run/REPORT.json'
        require(admission.is_file() and final.is_file(),'previous diagnostic lifecycle incomplete')
        a,ar=raw_file(gate.m,gate.k,admission,1024**2)
        r,rr=raw_file(gate.m,gate.k,final,64*1024**2);v=json.loads(r)
        require(v.get('admission')==ar and v.get('all_owned_OS_lifetimes_closed') is True,
                'previous diagnostic closure unknown or changed')
        require(v.get('diagnostic_lock_original_object_closed') is True,
                'previous diagnostic lock lifetime unknown')

def settle_frontend(authenticate,deadline,*,monotonic=time.monotonic,sleep=time.sleep):
    # Match the proven formal wrapper's fixed initialization interval. This is
    # a startup settle, not a formal-match limit or a pause/keyboard action.
    before=authenticate()
    start=monotonic()
    require(start+30.<deadline,'frontend settle cannot extend isolated diagnostic budget')
    sleep(30.)
    after=authenticate()
    require(monotonic()<deadline,'frontend settle exhausted original diagnostic budget')
    require(before==after,'original frontend native identity changed during settle')
    return dict(seconds_requested=30.,actual_monotonic_elapsed=monotonic()-start,
        before=before,after=after,native_identity_unchanged=True,no_native_command_sent=True)

def worker(identifier,ready_sha,admission_sha):
    paths=fixed_paths(identifier,admitted=True);out=paths['run'];gate=SourceGate(ready_sha)
    report=dict(schema='own_counter_worker_v1',diagnostic_only=True,training_eligible=False,
        source_ready=gate.reference,native_started=False,production_mask_deployed=False,
        cost_component_semantics='UNKNOWN',queue_spawn_verified=False)
    owner=adapter=session=reader=staged_hold=None;errors=[];native_closed=False
    deadline=time.monotonic()+170.
    try:
        blob,admission_ref=raw_file(gate.m,gate.k,out/'ADMISSION.json',1024**2)
        a=json.loads(blob);require(admission_ref['sha256']==admission_sha and
            a['identifier']==identifier and a['source_ready']==gate.reference,'immutable admission mismatch')
        publication=require_empty_publication(identifier)
        require(a.get('counter_publication_directory')==str(publication), 'original admitted publication UUID mismatch')
        report['admission']=admission_ref
        import psutil
        require(identity(psutil.Process().ppid())==a['parent_identity'],'exact creating parent lifetime changed')
        require(Path(a['parent_identity']['exe']).resolve()==PY.resolve() and
            a['parent_identity']['argv']==[str(PY.resolve()),'-B',str(ENTRY),
                '--identifier',identifier,'--source-ready-sha256',ready_sha,'--execute'],
            'worker requires the admitted exact diagnostic parent entry, not a generic job member')
        require(Path(sys.executable).resolve()==PY.resolve() and psutil.Process().cmdline()==
            [str(PY.resolve()),'-B',str(ENTRY),'--worker','--identifier',identifier,
             '--source-ready-sha256',ready_sha,'--admission-sha256',admission_sha],
            'exact admitted worker argv required')
        k=windows_api();in_job=ctypes.c_long()
        require(k.IsProcessInJob(ctypes.c_void_p(-1).value,None,ctypes.byref(in_job)) and in_job.value,
                'worker must already belong to its creating supervisor job')
        # The parent holds an exclusive byte lock. Query original object identity
        # without reading its locked byte; lock-busy is not PID ownership proof.
        lock_handle=gate.m.open_shared(gate.k,LOCK)
        try:lock_file=gate.m.file_info(gate.k,lock_handle,LOCK)
        finally:gate.m.checked(gate.k.CloseHandle(lock_handle))
        require(lock_file==a['diagnostic_lock_file'],'original diagnostic lock object changed')
        from .trial_backend_counter_diagnostic_v5 import make_backend
        adapter,request,script,source=make_backend(identifier,out,source_sha256=ready_sha,admitted_paths=paths)
        owner=adapter.diagnostic_original_native_handles;report['staged_source']=source
        # The launch adapter owns original creation HANDLES even if launch raises.
        require(time.monotonic()<deadline,'isolated staging exhausted diagnostic budget')
        immutable_paths=[adapter.configuration.policy_path,adapter.configuration.hook_dll,
            paths['engine']/'Coh2Battle.exe',paths['engine']/'steam_api64.dll',
            paths['engine']/'RelicCoH2.module',paths['instance']/'manifest.json',
            adapter.configuration.session_scar_path]
        staged_hold=StagedSourceHold(gate.m,gate.k,immutable_paths)
        report['original_staged_sources']=staged_hold.refs
        from promoter_coh2.authorization import NativeAuthorizationPolicy,inspect_native_authorization
        pinned={Path(x['path']).resolve():x for x in staged_hold.refs}
        policy_raw,_=raw_file(gate.m,gate.k,adapter.configuration.policy_path,1024**2)
        policy=NativeAuthorizationPolicy(**json.loads(policy_raw))
        require(Path(policy.game_executable).resolve()==owner.executable and
            policy.game_sha256==pinned[owner.executable]['sha256'] and
            Path(policy.steam_api).resolve()==(paths['engine']/'steam_api64.dll').resolve() and
            policy.steam_api_sha256==pinned[Path(policy.steam_api).resolve()]['sha256'] and
            adapter.configuration.expected_hook_sha256==pinned[adapter.configuration.hook_dll.resolve()]['sha256'] and
            adapter.configuration.expected_session_scar_sha256==pinned[adapter.configuration.session_scar_path.resolve()]['sha256'],
            'staged original hashes must match exact policy/hook/SCAR deployment pins before creation')
        def cached_held_hash(path):
            staged_hold.check();require(Path(path).resolve() in pinned,'authorization requested unpinned source')
            return pinned[Path(path).resolve()]['sha256']
        from .production_counter_private_sequence_v2 import FreshPrivateSequence
        fresh_sequence=FreshPrivateSequence(paths)
        report['private_channel_prelaunch']=fresh_sequence.prelaunch
        gate.check();session=adapter.launch(request,out);report['native_started']=True
        state=adapter._state(session)
        expected=[str(owner.executable),*owner.expected_arguments]
        def authenticate():
            gate.check();native=owner.authenticate();actual=identity(native['pid'])
            require(abs(actual['create_time']-native['create_time'])<.001 and
                Path(actual['exe']).resolve()==owner.executable and actual['argv']==expected,
                'original native exact executable/birth/argv changed')
            staged_hold.check()
            # Actual loaded-module/client/exe observations, with original held
            # SHA values; rehashing the 53MiB image per callback would exhaust
            # the 512MiB aggregate bound without adding source identity proof.
            auth=inspect_native_authorization(session.pid,policy,hash_file=cached_held_hash)
            require(auth.native_path_intact,'original loaded DLL/native authorization failed')
            import psutil
            modules={Path(x.path).resolve() for x in psutil.Process(session.pid).memory_maps(grouped=False) if x.path}
            require(adapter.configuration.hook_dll.resolve() in modules,'pinned hook DLL not actually loaded')
            report.setdefault('authorization_checks',[]).append(asdict(auth))
            return dict(**native,argv=actual['argv'],loaded_native_authorization_verified=True)
        authenticate();report['native_identity']=owner.authenticate()
        report['frontend_initialization_settle']=settle_frontend(authenticate,deadline)
        report['private_channel_prebootstrap']=fresh_sequence.before_bootstrap()
        boot=adapter.bootstrap(session,request,script,1)
        report['bootstrap']=asdict(boot)
        require(not boot.failure and boot.script_loaded and boot.start_called,'isolated bootstrap failed')
        require(time.monotonic()<deadline,'isolated bootstrap exhausted diagnostic budget')
        from promoter_coh2.session_observer import parse_observer_status
        from promoter_coh2 import scar_channel
        from promoter_coh2.event_sampler import WorldStateReader
        from .production_diagnostic_callback_transport_v6 import normalize_roles
        token=adapter._observer_token(state)
        retained_rosters=[]
        def observe_roles():
            from .production_counter_isolated_runtime_v5 import mutable_roster_snapshot
            observer=paths['user']/'__promoter_session_observer.txt'
            raw,ref=mutable_roster_snapshot(gate.m,gate.k,observer,deadline)
            stamp=ref['file']['last_write_filetime']/10000000-11644473600
            evidence=parse_observer_status(raw.decode('utf-8-sig'),status_path=str(observer),mtime=stamp)
            require(evidence.token==token and evidence.mode_ready is True and evidence.sequence>=5 and
                state.episode_started_at-1<=stamp<=time.time()+1,
                'original registered roster token/ready/time/sequence changed')
            normalize_roles(evidence)
            require(len(retained_rosters)<8,'finite original roster retention bound')
            copy=out/('ORIGINAL_ROSTER_%03d.bin'%len(retained_rosters))
            with copy.open('xb')as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
            saved,saved_ref=raw_file(gate.m,gate.k,copy,256*1024)
            require(saved==raw and saved_ref['sha256']==ref['sha256'],'original roster retained bytes changed')
            row=dict(original_observer_file=ref,retained_copy=saved_ref,parsed_evidence=observer_evidence_json(evidence),
                registered_token=token,episode_started_at=state.episode_started_at)
            retained_rosters.append(row);report['retained_original_rosters']=retained_rosters
            return dict(**row,evidence=evidence)
        observe_roles();reader=WorldStateReader(session.pid,'Coh2Battle.exe')
        retained=[]
        def retain_ack(path,cap):
            from .production_diagnostic_callback_transport_v6 import bounded_raw_ack
            raw,ref=bounded_raw_ack(path,cap=cap)
            copy=out/('ORIGINAL_ACK_%03d.bin'%len(retained))
            with copy.open('xb')as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
            saved,saved_ref=raw_file(gate.m,gate.k,copy,cap)
            require(saved==raw and saved_ref['sha256']==ref['sha256'],'complete original ACK copy changed')
            retained.append(dict(original=ref,retained_copy=saved_ref))
            report['retained_original_ACKs']=retained
            return raw,ref
        channel=fresh_sequence.bind(scar_channel,token=token,authenticate=authenticate,observe_roles=observe_roles)
        report['private_sequence_binding']=channel.private_sequence_binding
        from .production_counter_callback_transport_v1 import capture_and_publish_counter_receipt
        captured=capture_and_publish_counter_receipt(gate.m,gate.k,publication,paths,channel,token=token,source_sha256=ready_sha,
            blueprints=source['blueprints'],authenticate=authenticate,observe_roles=observe_roles,
            scalar_stamp=reader.stamp,deadline=deadline,raw_reader=retain_ack)
        report['callback_sequence']=captured
        report['counter_receipt_codec_does_not_authenticate_native_OS_lifetime']=True
        report['retained_original_ACKs']=retained
        gate.check();require(time.monotonic()<deadline,'isolated receipt capture exceeded diagnostic budget')
    except BaseException as exc:errors.append(repr(exc))
    finally:
        if reader is not None:
            report['scalar_reader_has_no_retained_OS_HANDLE']=True
            reader.module_address=None
        # Keep original creation HANDLES while the adapter sends its final
        # private bridge commands. Its cloned terminate_original closes owner;
        # finally below also closes owner on any earlier shutdown exception.
        if session is not None:
            try:
                report['adapter_shutdown']=asdict(adapter.shutdown(session))
                require(all(report['adapter_shutdown'][key] is True for key in
                    ('process_exited','ports_released','loose_files_restored')),'private adapter cleanup incomplete')
            except BaseException as exc:errors.append('private adapter shutdown: '+repr(exc))
        if owner is not None:
            try:
                report['original_native_closure']=owner.close(cleanup_seconds=20.)
                native_closed=all(report['original_native_closure'][key] is True for key in
                    ('original_native_HANDLE_signalled','private_job_empty','all_original_HANDLES_closed'))
            except BaseException as exc:errors.append('original native closure: '+repr(exc))
        else:native_closed=adapter is None # no backend returned; parent job is still required
        if staged_hold is not None:
            try:staged_hold.check()
            except BaseException as exc:errors.append('staged source final verification: '+repr(exc))
            try:staged_hold.close()
            except BaseException as exc:errors.append('staged source HANDLE closure: '+repr(exc))
        report['native_original_lifetime_closed']=native_closed
        try:gate.check()
        except BaseException as exc:errors.append('source final verification: '+repr(exc))
        try:gate.close()
        except BaseException as exc:errors.append('source HANDLE closure: '+repr(exc))
        report['errors']=errors;report['status']='FAILED_DIAGNOSTIC' if errors else 'PASS_OWN_CALLBACK_CAPTURED_NATIVE_CLOSED'
        report['finished_at']=time.time()
        if errors:publish(gate.m,gate.k,out/'WORKER_FAILED.json',dict(errors=errors,training_eligible=False))
        publish(gate.m,gate.k,out/'WORKER_REPORT.json',report)
    return 2 if errors else 0

def run(identifier,ready_sha,execute=False):
    paths=fixed_paths(identifier);publication=publication_directory(identifier)
    require(not publication.exists(), 'used offline or native counter publication UUID cannot be reused')
    gate=SourceGate(ready_sha)
    if not execute:
        try:
            gate.check();return dict(status='READONLY_COMPLETE_SOURCE_AND_PRIVATE_PATH_PLAN',
                paths={key:str(value)for key,value in paths.items()},counter_publication_directory=str(publication),source_ready=gate.reference,
                native_started=False,staging=False,training_eligible=False)
        finally:gate.close()
    stream=None;locked=False;over=gate.m.Overlapped();admission_ref=None;report={};errors=[]
    try:
        require(identity(os.getpid())['argv']==[str(PY.resolve()),'-B',str(ENTRY),
            '--identifier',identifier,'--source-ready-sha256',ready_sha,'--execute'],
            'execute requires exact independently reviewed parent CLI')
        reject_reparse_ancestors(PARENT);PARENT.mkdir(parents=True,exist_ok=True)
        reject_reparse_ancestors(LOCK);stream=LOCK.open('a+b')
        if stream.tell()==0:stream.write(b'\0');stream.flush()
        h=msvcrt.get_osfhandle(stream.fileno());require(gate.k.LockFileEx(h,3,0,1,0,ctypes.byref(over)),
            'another private diagnostic holds the singleton lock');locked=True
        original=gate.m.file_info(gate.k,h,LOCK);prior_lifetimes(gate)
        gate.m.safe_path(PRIVATE_ROOT,DATA);PRIVATE_ROOT.mkdir(parents=True,exist_ok=True)
        publication.mkdir(exist_ok=False)
        paths['root'].mkdir(exist_ok=False);paths['run'].mkdir(exist_ok=False)
        a=dict(schema='own_counter_single_admission_v1',identifier=identifier,source_ready=gate.reference,
            parent_identity=identity(os.getpid()),diagnostic_lock_file=original,counter_publication_directory=str(publication),
            diagnostic_only=True,training_eligible=False,created_at=time.time(),no_retry=True)
        admission_ref=publish(gate.m,gate.k,paths['run']/'ADMISSION.json',a)
        gate.check();entry_sha=next(x['sha256']for x in gate.value['pins']if Path(x['path'])==ENTRY)
        report['outer_owned_Python_job']=run_owned_python_budget(ENTRY,worker_sha256=entry_sha,
            arguments=['--worker','--identifier',identifier,'--source-ready-sha256',ready_sha,
                '--admission-sha256',admission_ref['sha256']],budget_seconds=240.,cleanup_seconds=10.)
        outer=report['outer_owned_Python_job']
        require(outer['status']=='OWNED_PYTHON_FIXTURE_CLOSED','owned worker failed or exceeded isolated diagnostic budget')
        require(not (paths['run']/'WORKER_FAILED.json').exists(),'FAILED overrides any visible worker report')
        raw,wref=raw_file(gate.m,gate.k,paths['run']/'WORKER_REPORT.json',64*1024**2)
        w=json.loads(raw);report['worker_report']=wref
        require(w['status']=='PASS_OWN_CALLBACK_CAPTURED_NATIVE_CLOSED' and w['admission']==admission_ref and
            w['native_original_lifetime_closed'] is True and w['errors']==[],'complete matching native closure required')
        receipt=w['callback_sequence']
        require(receipt.get('exact_serialized_bytes_published') is True and
            receipt.get('rewrapped_or_appended') is False and
            Path(receipt['reference']['path'])==publication/'COUNTER_RECEIPT.json',
            'exact admitted counter publication required')
        counter_raw,counter_ref=raw_file(gate.m,gate.k,publication/'COUNTER_RECEIPT.json',64*1024**2)
        require(counter_ref==receipt['reference'], 'counter original published object changed')
        counter=json.loads(counter_raw)
        require(counter['schema']=='private_counter_bounded_root_source_only_v1' and
            counter['training_eligible'] is False and counter['native_authentication_verified'] is False and
            counter['context']['caller_native_identity']['pid']==w['native_identity']['pid'] and
            counter['context']['caller_native_identity']['create_time']==w['native_identity']['create_time'],
            'counter codec scope and original caller lifetime binding required')
        report['exact_counter_receipt']=counter_ref
        gate.check();require(gate.m.file_info(gate.k,h,LOCK)==original,'private diagnostic original lock changed')
    except BaseException as exc:errors.append(repr(exc))
    finally:
        if locked:
            try:gate.m.checked(gate.k.UnlockFileEx(h,0,1,0,ctypes.byref(over)))
            except BaseException as exc:errors.append('diagnostic lock release: '+repr(exc))
        if stream is not None:
            try:stream.close()
            except BaseException as exc:errors.append('diagnostic lock HANDLE closure: '+repr(exc))
        try:gate.close()
        except BaseException as exc:errors.append('source HANDLES closure: '+repr(exc))
        outer=report.get('outer_owned_Python_job',{})
        report.update(schema='own_counter_complete_diagnostic_v1',admission=admission_ref,errors=errors,
            diagnostic_only=True,training_eligible=False,source_ready=gate.reference,
            all_owned_OS_lifetimes_closed=all(outer.get(key) is True for key in
                ('all_owned_job_members_gone','process_signal_verified_on_original_HANDLE',
                 'original_job_process_thread_source_HANDLES_closed')),
            diagnostic_lock_original_object_closed=locked and not any('diagnostic lock' in x for x in errors),
            production_mask_deployed=False,formal_match_time_limit_changed=False,
            status='FAILED_DIAGNOSTIC' if errors else 'PASS_ISOLATED_OWN_NATIVE_CALLBACK_AND_FULL_CLOSURE',finished_at=time.time())
        if admission_ref is not None:
            if errors:publish(gate.m,gate.k,paths['run']/'FAILED.json',dict(errors=errors,training_eligible=False))
            report_ref=publish(gate.m,gate.k,paths['run']/'REPORT.json',report)
        else:report_ref=None
    return dict(status=report['status'],report=report_ref,errors=errors)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--identifier',required=True)
    p.add_argument('--source-ready-sha256',required=True);p.add_argument('--execute',action='store_true')
    p.add_argument('--worker',action='store_true');p.add_argument('--admission-sha256')
    a=p.parse_args()
    if a.worker:
        require(not a.execute and a.admission_sha256,'worker requires original immutable admission')
        return worker(a.identifier,a.source_ready_sha256,a.admission_sha256)
    require(a.admission_sha256 is None,'parent cannot consume a worker admission')
    result=run(a.identifier,a.source_ready_sha256,a.execute);print(json.dumps(result),flush=True)
    return 2 if result.get('errors') else 0
if __name__=='__main__':raise SystemExit(main())
