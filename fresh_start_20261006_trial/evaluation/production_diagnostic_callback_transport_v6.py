"""Source-only isolated OWN callback transport. No launch/CLI/READY on import.

Every send-loop ACK read uses the reviewed bounded reader before the first
send. Native HANDLE, source/argv/DLL and original roster authentication remain
the independently reviewed caller's responsibility; this component does not
turn an identity dictionary into OS proof. Callback clocks are never supplied
as external world clocks. Only native state/tick scalar stamps are requested.
"""
from pathlib import Path
import hashlib
import re
import time
import copy
import importlib.util
from .production_diagnostic_native_transport_candidate_v4 import (
    BoundedDiagnosticAckReader, NoCollectionSampler, clone_globals,
    normalize_roles, finite_remaining)
from .production_diagnostic_isolation_v1 import DATA, reject_reparse_ancestors
from .production_cost_diagnostic_receipt_v4 import (
    require, decode_original_ack_file, decode_callback_sequence, MAX_ACK_BYTES)


def bound_paths(paths):
    require(type(paths) is dict and set(paths)=={
        'root','run','instance','engine','user','command','ack'}, 'exact private path contract')
    root=Path(paths['root']).absolute()
    parent=DATA/'diagnostics/production_cost_native_v1'
    require(root.parent==parent and re.fullmatch(r'[0-9a-f]{32}',root.name),
            'diagnostic UUID namespace required')
    expected=dict(root=root,run=root/'run',instance=root/'instance',
        engine=root/'instance/engine',user=root/'instance/user',
        command=root/'instance/engine/promoter_capability_runtime/command.txt',
        ack=root/'instance/user/__promoter_capability_ack.txt')
    require(all(Path(paths[key]).absolute()==value for key,value in expected.items()),
            'private command/ACK path changed or canonical lane referenced')
    for path in expected.values():reject_reparse_ancestors(path)
    return expected


def bounded_raw_ack(path, *, cap):
    """Same-FD SHARE7 read, cap enforced before any content allocation/read."""
    helper=Path(__file__).resolve().parents[1]/'ops/reward_storage_recovery_v7.py'
    require(hashlib.sha256(helper.read_bytes()).hexdigest()==
            'ca5ef21c30caa7d0bd4e41c2747989b89ad16987ca5f45982de235d9b703b917',
            'frozen same-FD reader source changed')
    spec=importlib.util.spec_from_file_location('isolated_callback_metadata_v6',helper)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    k=m.kernel_api();path=Path(path)
    require(type(cap) is int and 0<cap<=MAX_ACK_BYTES, 'finite ACK read bound')
    m.safe_path(path,DATA/'diagnostics/production_cost_native_v1')
    require(path.name=='__promoter_capability_ack.txt' and path.parent.name=='user',
            'private original ACK path required')
    h=m.open_shared(k,path)
    try:
        before=m.file_info(k,h,path)
        require(0<before['bytes']<=cap and before['links']==before['standard_links']==1
                and not before['reparse'] and not before['delete_pending'],
                'bounded single original ACK object')
        digest,size,raw=m.handle_hash(k,h,before['bytes'],collect=True,
                                    metadata_meter=m.METADATA)
        require(size==before['bytes'] and m.file_info(k,h,path)==before,
                'ACK changed during same-FD read')
        other=m.open_shared(k,path)
        try:require(m.file_info(k,other,path)==before,'original ACK path replaced')
        finally:m.checked(k.CloseHandle(other))
        return raw,dict(path=str(path),sha256=digest,file=before,
                        original_same_FD_SHARE7_stable=True)
    finally:m.checked(k.CloseHandle(h))


def make_channel(paths, scar_channel, *, token, raw_reader=bounded_raw_ack):
    paths=bound_paths(paths)
    require(type(token) is str and 0<len(token)<=256 and
            not any(c in token for c in ';|\r\n'), 'private registered episode token')
    class PrivateChannel(BoundedDiagnosticAckReader, scar_channel.CapabilityScarChannel):
        def send(self,command,**kwargs):
            require(command=='GET_VISIBILITY' and kwargs.get('target_id')==1003 and
                    kwargs.get('blueprint')=='0.0,0.0,0.0' and
                    set(kwargs)=={'target_id','blueprint','timeout'}, 'OWN query only')
            return super().send(command,**kwargs)
    channel=PrivateChannel(paths['engine'],runtime_dir=paths['command'].parent,
                          ack_path=paths['ack'],session_token=token)
    channel._raw_reader=raw_reader
    channel.begin_ack_query()
    return channel


def isolate_sampler(adapter):
    """Private subclass bootstrap clone; retained production globals stay intact."""
    old=type(adapter)
    def poll(*args,**kwargs):
        raise RuntimeError('OWN diagnostic forbids raw/hidden-state collection')
    private=type('OwnCostNoCollectionAdapter',(old,),dict(
        bootstrap=clone_globals(old.bootstrap,EventStateSampler=NoCollectionSampler),poll=poll))
    adapter.__class__=private
    return adapter


def query_sequence(paths, channel, *, token, source_sha256, blueprints,
                   authenticate, observe_roles, scalar_stamp, deadline,
                   monotonic=time.monotonic, raw_reader=bounded_raw_ack):
    """Three read-only OWN callbacks; caller supplies OS-authenticated lifetime.

    scalar_stamp returns original game state/tick, not hidden state snapshots,
    tick-derived time, requested speed or caller-invented callback clocks.
    Loaded image/HANDLE/job/argv/source and roster OS provenance are still
    caller obligations. Complete ACK role/token/source fields are revalidated.
    """
    paths=bound_paths(paths)
    require(isinstance(channel,BoundedDiagnosticAckReader),'bounded channel required before any send')
    require(channel.expected_session_token==token and
            Path(channel.command_path).absolute()==paths['command'] and
            Path(channel.ack_path).absolute()==paths['ack'] and
            Path(channel.runtime_dir).absolute()==paths['command'].parent,
            'private original channel binding')
    identity=copy.deepcopy(authenticate())
    require(type(identity) is dict and type(identity.get('pid')) is int and identity['pid']>0
            and type(identity.get('create_time')) in (int,float), 'external native identity required')
    records=[];original_files=[];roles=[]
    for _ in range(3):
        finite_remaining(deadline,monotonic())
        require(authenticate()==identity,'native lifetime/provenance changed before OWN callback')
        role=observe_roles()
        require(type(role) is dict and role.get('registered_token')==token and
                type(role.get('original_observer_file')) is dict and
                role['original_observer_file'].get('original_same_FD_SHARE7_stable') is True,
                'caller bounded original roster provenance required')
        normalize_roles(role['evidence'])
        roles.append({key:value for key,value in role.items() if key!='evidence'})
        before=scalar_stamp()
        require(type(before) in (tuple,list) and len(before)==2 and
                type(before[0]) is int and before[0]==0 and type(before[1]) is int and before[1]>0,
                'live original native scalar stamp required')
        channel.begin_ack_query();sequence=channel._sequence
        ack=channel.send('GET_VISIBILITY',target_id=1003,blueprint='0.0,0.0,0.0',
                         timeout=finite_remaining(deadline,monotonic()))
        require(type(ack.sequence) is int and ack.sequence==sequence+1 and channel._sequence==ack.sequence,
                'exact submitted sequence required')
        raw,ref=raw_reader(paths['ack'],cap=MAX_ACK_BYTES)
        require(ref.get('original_same_FD_SHARE7_stable') is True and
                Path(ref['path']).absolute()==paths['ack'] and
                ref['sha256']==hashlib.sha256(raw).hexdigest()==channel._matched_original_ack_sha256,
                'matching original bounded ACK changed after send-loop read')
        after=scalar_stamp()
        require(type(after) in (tuple,list) and len(after)==2 and type(after[0]) is int and
                after[0]==0 and type(after[1]) is int and after[1]>=before[1],
                'original scalar world stamp regressed')
        require(authenticate()==identity,'native lifetime/provenance changed during callback')
        finite_remaining(deadline,monotonic())
        record=dict(raw=raw,original_ack_file_sha256=ref['sha256'],request_sequence=ack.sequence,
                    query_started_tick=before[1],query_completed_tick=after[1])
        # Validate every ACK immediately, including the two outer callbacks.
        decode_original_ack_file(**record,source_sha256=source_sha256,owner=1003,token=token,
            blueprints=blueprints,native_pid=identity['pid'],native_create_time=identity['create_time'])
        finite_remaining(deadline,monotonic())
        records.append(record);original_files.append(ref)
    decoded=decode_callback_sequence(records,source_sha256=source_sha256,owner=1003,token=token,
        blueprints=blueprints,native_pid=identity['pid'],native_create_time=identity['create_time'])
    finite_remaining(deadline,monotonic())
    return dict(decoded_diagnostic_receipt=decoded,original_ACK_files=original_files,
                original_rosters=roles,caller_native_identity=identity,
                native_authentication_verified_by_component=False,
                native_started_by_component=False,production_mask_deployed=False)
