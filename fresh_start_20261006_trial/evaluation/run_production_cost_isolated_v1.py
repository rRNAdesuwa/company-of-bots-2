"""Undeployed OWN-only diagnostic entry, independent of eight training lanes.
--plan is read-only. --execute requires a SHA-bound independently reviewed READY.
No model/learner/rollout channel is used; no policy input, reward or mask changes.
"""
from __future__ import annotations
from pathlib import Path
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import uuid

CODE=Path(__file__).resolve().parents[1]
DATA=Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial")
TOOLCHAIN=DATA.parent/"fresh_start_20261004/toolchain"
READY=CODE/"ops/production_cost_isolated_v1/SOURCE_READY.json"
BASE_SHA="ca5ef21c30caa7d0bd4e41c2747989b89ad16987ca5f45982de235d9b703b917"

def require(value,reason):
    if not value:raise ValueError(reason)

def acknowledgement_line(raw, sequence, message):
    # One optional UTF-8 BOM and exactly one line terminator are permitted.
    line=raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    if line.endswith(b"\r\n"):line=line[:-2]
    elif line.endswith(b"\n"):line=line[:-1]
    require(b"\r" not in line and b"\n" not in line,"original ACK not a single line")
    parts=line.split(b"|",2)
    require(len(parts)==3 and parts[0]==str(sequence).encode() and parts[1]==b"ok" and
            parts[2]==message.encode(),"original ACK differs from returned native acknowledgement")
    return parts[2]

def load_metadata():
    base=CODE/"ops/reward_storage_recovery_v7.py"
    require(hashlib.sha256(base.read_bytes()).hexdigest()==BASE_SHA,"metadata reader changed")
    spec=importlib.util.spec_from_file_location("isolated_cost_metadata",base)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module,module.kernel_api()

def verify_ready(m,k,expected):
    m.safe_path(READY,CODE);value,ref=m.shared_read(k,READY)
    require(ref["sha256"]==expected and value["schema"]=="production_cost_isolated_diagnostic_ready_v1",
            "explicit diagnostic READY mismatch")
    require(value["status"]=="PASS_INDEPENDENT_SOURCE_QA_AND_ROOT_ISOLATION_TESTS" and
            value["diagnostic_only"] is True and value["training_eligible"] is False,
            "diagnostic-only reviewed source required")
    required={str((CODE/p).resolve()) for p in (
        "evaluation/production_diagnostic_isolation_v1.py",
        "evaluation/trial_backend_cost_diagnostic_v1.py",
        "evaluation/run_production_cost_isolated_v1.py",
        "evaluation/production_cost_diagnostic_receipt_v3.py",
        "scar/production_cost_shape_probe_v1.scar",
        "scar/production_cost_shape_callback_candidate_v1.scar")}
    require(required<=set(p["path"] for p in value["pins"]),"diagnostic dependency pins incomplete")
    for pin in value["pins"]:
        path=Path(pin["path"])
        allowed=[root for root in (CODE,TOOLCHAIN,Path("F:/Programs/Promoter_Game_training/E_work/game"))
                 if path.is_absolute() and path.is_relative_to(root)]
        require(bool(allowed),"diagnostic pin outside approved source roots")
        m.safe_path(path,allowed[0])
        _,actual=m.shared_read(k,path,8*1024**2,False)
        require(actual["sha256"]==pin["sha256"],"diagnostic source pin changed: "+str(path))
    return value,ref

def publish(m,k,path,value):
    m.safe_path(path.parent,DATA)
    require(not path.exists() and not path.is_symlink(),"immutable receipt path already exists")
    raw=(json.dumps(value,ensure_ascii=True,indent=2)+"\n").encode()
    require(len(raw)<=16*1024**2,"diagnostic receipt bound")
    with path.open("xb")as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    decoded,ref=m.shared_read(k,path,16*1024**2)
    require(decoded==value and ref["sha256"]==hashlib.sha256(raw).hexdigest(),"receipt readback failed")
    return ref

def raw_ack(m,k,path):
    m.safe_path(path,DATA);handle=m.open_shared(k,path)
    try:
        original=m.file_info(k,handle,path)
        require(0<original["bytes"]<=5*1024**2,"original ACK bound")
        digest,size,raw=m.handle_hash(k,handle,original["bytes"],None,True,m.METADATA)
        require(size==original["bytes"] and m.file_info(k,handle,path)==original,"ACK changed on same FD")
        reopened=m.open_shared(k,path)
        try:require(m.file_info(k,reopened,path)==original,"ACK path replaced while held")
        finally:m.checked(k.CloseHandle(reopened))
        return raw,dict(path=str(path),sha256=digest,file=original)
    finally:m.checked(k.CloseHandle(handle))

def run(identifier,ready_sha,execute=False):
    from .production_diagnostic_isolation_v1 import diagnostic_paths,verify_staged_paths
    m,k=load_metadata();ready,ready_ref=verify_ready(m,k,ready_sha)
    output=DATA/"diagnostics/production_cost_native_v1"/identifier/"run"
    paths=diagnostic_paths(identifier,output)
    if not execute:
        return dict(status="READONLY_ISOLATED_DIAGNOSTIC_PATH_AND_SOURCE_PLAN",
                    paths={key:str(value)for key,value in paths.items()},source_ready=ready_ref,
                    staging=False,native_started=False,canonical_channels_used=False)
    import psutil
    # A different diagnostic singleton is held across this native lifetime.
    import ctypes,msvcrt
    parent=paths["root"].parent
    from .production_diagnostic_isolation_v1 import reject_reparse_ancestors
    reject_reparse_ancestors(parent);parent.mkdir(parents=True,exist_ok=True);m.safe_path(parent,DATA)
    reject_reparse_ancestors(parent/"diagnostic_instance_v1.lock")
    stream=(parent/"diagnostic_instance_v1.lock").open("a+b")
    try:
        if stream.tell()==0:stream.write(b"\0");stream.flush()
        handle=msvcrt.get_osfhandle(stream.fileno());over=m.Overlapped()
        require(k.LockFileEx(handle,3,0,1,0,ctypes.byref(over)),
                "another isolated diagnostic holds its own lock")
    except BaseException:
        stream.close();raise
    lock_file=None
    session=None;adapter=None;identity=None;reader=None;records=[];failure=None
    report=dict(schema="own_production_cost_isolated_native_diagnostic_v1",
        diagnostic_only=True,training_eligible=False,source_ready=ready_ref,
        paths={key:str(value)for key,value in paths.items()},
        canonical_service_or_storage_lock_acquired=False,production_mask_deployed=False,
        policy_reward_learner_changed=False,created_at=time.time())
    try:
        lock_file=m.file_info(k,handle,parent/"diagnostic_instance_v1.lock")
        report["own_lock_file"]=lock_file
        # A released lock does not prove a prior diagnostic native process exited.
        # Refuse any previous incomplete diagnostic lifetime before staging.
        for previous in parent.iterdir():
            if not previous.is_dir():continue
            old=previous/"run/REPORT.json"
            require(old.exists(),"previous diagnostic lifetime has no closure report")
            previous_report,_=m.shared_read(k,old,16*1024**2)
            require(previous_report.get("all_original_native_and_diagnostic_lock_closed") is True,
                    "previous diagnostic lifetime is not completely closed")
        for process in psutil.process_iter(["pid","name"]):
            if (process.info.get("name") or "").lower() not in ("coh2battle.exe","reliccoh2.exe"):continue
            try:executable=Path(process.exe()).resolve()
            except psutil.NoSuchProcess:continue
            require(not executable.is_relative_to(parent),"live isolated diagnostic native process exists")
        paths["root"].mkdir(exist_ok=False);output.mkdir(exist_ok=False)
        from .trial_backend_cost_diagnostic_v1 import make_backend
        adapter,request,script,source=make_backend(identifier,output,source_sha256=ready_sha)
        report["staged_source"]=source
        separation=verify_staged_paths(paths,adapter.configuration)
        verify_ready(m,k,ready_sha)
        report["native_launch_attempted"]=True
        session=adapter.launch(request,output);state=adapter._state(session)
        process=psutil.Process(session.pid)
        identity=dict(pid=process.pid,create_time=process.create_time(),exe=process.exe(),argv=process.cmdline())
        require(identity["create_time"]==state.create_time and
                Path(identity["exe"]).resolve()==(paths["engine"]/"Coh2Battle.exe").resolve(),"native lifetime/path mismatch")
        report.update(session=asdict(session),native_identity=identity,channel_separation=separation)
        def guard():
            p=psutil.Process(identity["pid"])
            require(p.create_time()==identity["create_time"] and p.exe()==identity["exe"] and p.cmdline()==identity["argv"],
                    "original diagnostic native lifetime changed")
            verify_staged_paths_after_launch(paths,adapter.configuration)
        auth=adapter.authorize(session);report["authorization"]=asdict(auth)
        require(auth.native_path_intact,"native authorization failed")
        time.sleep(10)
        for attempt in range(2):
            guard();boot=adapter.bootstrap(session,request,script,1)
            report.setdefault("bootstrap_attempts",[]).append(asdict(boot))
            if not boot.failure and boot.script_loaded and boot.start_called:break
            if attempt==1:raise RuntimeError("diagnostic bootstrap failed: "+str(boot.failure))
            guard();adapter.restart_to_frontend(session,scenario=request.lobby.map.scenario,settle_seconds=2.)
        from .predicted_commands_bc_v2 import verify_roles
        observed=adapter.observer_status(session);roles=verify_roles(observed.players)
        require(next(p for p in observed.players if p.get("player_id")==roles["enemy_player_id"]).get("race")=="german",
                "native opponent is not German")
        require(roles["model_player_id"]==1003,"native OWN role differs from reviewed cost decoder")
        report["roles"]=roles;token=observed.token
        require(token==adapter._observer_token(state),"original episode token mismatch")
        sys.path.insert(0,str(TOOLCHAIN/"src"))
        from promoter_coh2.scar_channel import CapabilityScarChannel,parse_payload
        from promoter_coh2.event_sampler import WorldStateReader
        from .production_cost_diagnostic_receipt_v3 import decode_original_ack_file
        reader=WorldStateReader(session.pid,"Coh2Battle.exe")
        channel=CapabilityScarChannel(paths["engine"],ack_path=paths["ack"],session_token=token)
        require(channel.command_path.resolve()==paths["command"].resolve() and
                channel.ack_path.resolve()==paths["ack"].resolve(),"native channel outside private instance")
        # Three read-only OWN queries bracket the middle callback in native clocks.
        # Only game-state/tick scalar stamps are read from memory; no raw state snapshot.
        for index in range(3):
            guard();before=reader.stamp();require(before[0]==0 and before[1]>0,"diagnostic match not active")
            ack=channel.checked("GET_VISIBILITY",target_id=1003,blueprint="0.0,0.0,0.0",timeout=30.)
            raw,original=raw_ack(m,k,paths["ack"]);after=reader.stamp();guard()
            require(after[0]==0 and after[1]>=before[1],"diagnostic world changed during OWN callback")
            acknowledgement_line(raw,ack.sequence,ack.message)
            fields=parse_payload(ack.message,reject_duplicates=True)
            clock=float(fields["aux_resource_callback_game_time"])
            require(math.isfinite(clock) and clock>=0,"native OWN callback clock unknown")
            saved=output/("ORIGINAL_ACK_%02d.bin"%index)
            with saved.open("xb")as f:f.write(raw);f.flush();os.fsync(f.fileno())
            _,saved_ref=m.shared_read(k,saved,5*1024**2,False);require(saved_ref["sha256"]==original["sha256"],"original ACK copy changed")
            records.append(dict(original_file=original,retained_copy=saved_ref,sequence=ack.sequence,
                                before_tick=before[1],after_tick=after[1],clock=clock,raw=raw))
        middle=records[1]
        receipt=decode_original_ack_file(middle["raw"],original_ack_file_sha256=middle["original_file"]["sha256"],
            source_sha256=ready_sha,owner=1003,token=token,request_sequence=middle["sequence"],
            query_started_tick=middle["before_tick"],query_completed_tick=middle["after_tick"],
            query_started_game_time=records[0]["clock"],query_completed_game_time=records[2]["clock"],
            blueprints=source["blueprints"],native_pid=identity["pid"],native_create_time=identity["create_time"])
        guard();verify_ready(m,k,ready_sha)
        report["cost_receipt"]=publish(m,k,output/"COST_RECEIPT.json",receipt)
        report["queries"]=[{key:value for key,value in row.items()if key!="raw"}for row in records]
        report["native_cost_component_semantics"]="UNKNOWN_UNINTERPRETED_ENGINE_RETURN"
        report["effect_queue_spawn_verified"]=False
    except BaseException as exc:
        failure=repr(exc);report["failure"]=failure
    finally:
        try:
            if session is not None:
                report["shutdown"]=asdict(adapter.shutdown(session))
                require(all(report["shutdown"][key]is True for key in
                            ("process_exited","ports_released","loose_files_restored")),"diagnostic native cleanup incomplete")
                require(identity is not None,"diagnostic native identity was not fully registered")
                try:require(psutil.Process(identity["pid"]).create_time()!=identity["create_time"],
                            "original diagnostic native remains alive")
                except psutil.NoSuchProcess:pass
            if lock_file is not None:
                require(m.file_info(k,handle,parent/"diagnostic_instance_v1.lock")==lock_file,
                        "diagnostic lock original object changed")
        except BaseException as exc:
            failure=failure or repr(exc);report["closure_failure"]=repr(exc)
        finally:
            try:
                m.checked(k.UnlockFileEx(handle,0,1,0,ctypes.byref(over)))
            except BaseException as exc:
                failure=failure or repr(exc);report["closure_failure"]=repr(exc)
            finally:stream.close()
        # A launch exception without a returned exact lifetime is conservative UNKNOWN.
        # The native adapter attempts its own cleanup, but that is not our closure proof.
        report["all_original_native_and_diagnostic_lock_closed"]=not report.get("closure_failure") and (
            (session is None and not report.get("native_launch_attempted")) or all(report.get("shutdown",{}).get(key) is True for key in
                ("process_exited","ports_released","loose_files_restored")))
        report["status"]="FAILED_DIAGNOSTIC_NOT_TRAINING" if failure else "PASS_OWN_NATIVE_COST_RETURN_SHAPE_CAPTURED_AND_CLOSED"
        report["finished_at"]=time.time()
        if not output.exists():raise RuntimeError(failure or "diagnostic output creation failed; own lock closed")
        ref=publish(m,k,output/"REPORT.json",report)
        if failure:publish(m,k,output/"FAILED.json",dict(failure=failure,training_eligible=False,report=ref))
    return dict(report=ref,status=report["status"],failure=failure)

def verify_staged_paths_after_launch(paths,configuration):
    from .production_diagnostic_isolation_v1 import verify_staged_paths
    return verify_staged_paths(paths,configuration)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identifier",required=True)
    parser.add_argument("--source-ready-sha256",required=True)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args();result=run(args.identifier,args.source_ready_sha256,args.execute)
    print(json.dumps(result),flush=True)
    return 2 if result.get("failure") else 0
if __name__=="__main__":raise SystemExit(main())
