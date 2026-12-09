"""SOURCE_ONLY private original ACK query to exact bounded counter publication.

No CLI, admission, native launch or full runner qualification is provided here.
The caller must supply reviewed original OS lifetime, source and roster guards.
Only offline channel fixtures have exercised this integration.
"""
import copy
import hashlib
import time
from pathlib import Path
from .production_diagnostic_callback_transport_v6 import (
    bound_paths, bounded_raw_ack, make_channel, BoundedDiagnosticAckReader,
    finite_remaining, normalize_roles)
from .production_counter_root_serialization_v1 import (
    MAX_ACK_BYTES, encode_counter_diagnostic_root)
from .production_counter_root_publisher_v1 import (
    PRIVATE_ROOT, publish_exact_counter_root)
from .production_own_resource_counter_ack_receipt_v1 import (
    decode_owned_resource_counter_ack, decode_owned_resource_counter_sequence)
from .production_cost_diagnostic_receipt_v4 import require


def query_counter_sequence(paths, channel, *, token, source_sha256, blueprints,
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
        require(type(raw) is bytes and 0<len(raw)<=MAX_ACK_BYTES and
                sum(len(r['raw']) for r in records)+len(raw)<=3*MAX_ACK_BYTES,
                'exact per-ACK and aggregate original callback byte caps')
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
        decode_owned_resource_counter_ack(**record,source_sha256=source_sha256,owner=1003,token=token,
            blueprints=blueprints,native_pid=identity['pid'],native_create_time=identity['create_time'])
        finite_remaining(deadline,monotonic())
        records.append(record);original_files.append(ref)
    decoded=decode_owned_resource_counter_sequence(records,source_sha256=source_sha256,owner=1003,token=token,
        blueprints=blueprints,native_pid=identity['pid'],native_create_time=identity['create_time'])
    finite_remaining(deadline,monotonic())
    return dict(records=records,decoded_diagnostic_receipt=decoded,original_ACK_files=original_files,
                original_rosters=roles,caller_native_identity=identity,
                native_authentication_verified_by_component=False,
                native_started_by_component=False,production_mask_deployed=False)


def capture_and_publish_counter_receipt(m, k, run_directory, paths, channel,
                                       **query_arguments):
    """Compose the bounded query, complete decoder and exact-byte publisher.

    A directory name is not a native admission. No source/lifetime qualification
    is inferred from caller dictionaries or from codec/fixture success.
    """
    paths=bound_paths(paths)
    run_directory=Path(run_directory)
    require(run_directory.is_absolute() and run_directory.parent==PRIVATE_ROOT and
            run_directory.name==paths['root'].name, 'same private UUID publication binding')
    m.safe_path(run_directory,PRIVATE_ROOT.parent)
    require(run_directory.is_dir() and not (run_directory/'COUNTER_RECEIPT.json').exists(),
            'existing success or partial receipt must not trigger another query')
    captured=query_counter_sequence(paths,channel,**query_arguments)
    clock=query_arguments.get('monotonic',time.monotonic)
    deadline=query_arguments['deadline']
    finite_remaining(deadline,clock())
    context={key:captured[key]for key in (
        'original_ACK_files','original_rosters','caller_native_identity',
        'native_authentication_verified_by_component','native_started_by_component',
        'production_mask_deployed')}
    bindings=dict(source_sha256=query_arguments['source_sha256'],owner=1003,
        token=query_arguments['token'],blueprints=query_arguments['blueprints'],
        native_pid=captured['caller_native_identity']['pid'],
        native_create_time=captured['caller_native_identity']['create_time'])
    encoded=encode_counter_diagnostic_root(captured['records'],context=context,**bindings)
    finite_remaining(deadline,clock())
    result=publish_exact_counter_root(m,k,run_directory,encoded)
    finite_remaining(deadline,clock())
    return result
