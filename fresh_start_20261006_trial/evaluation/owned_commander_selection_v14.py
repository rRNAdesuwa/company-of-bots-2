"""Select only the actual OWN Guards Motor roster item, then require readback.

The bridge constructs retail subtype22 and submits the normal native command.
Transport receipt is only a request receipt. No upgrade, resource, CP or unit is
granted. This startup operation is outside all learned action/reward trajectories.
"""
from pathlib import Path
from dataclasses import asdict
import ctypes,hashlib,json,msvcrt,os,psutil,time,uuid
from .native_match_bc_v2_sampling import fresh_observer
from .predicted_commands_bc_v2 import verify_roles
from .sampler_adapter import channel_type

def select_and_verify(adapter,session,roles,output):
    from promoter_coh2.scar_channel import CapabilityScarChannel,parse_census
    state=adapter._state(session)
    token=adapter._observer_token(state)
    if verify_roles(fresh_observer(adapter,session,expected_token=token).players)!=roles:
        raise RuntimeError('commander OWN role binding changed')
    process=psutil.Process(session.pid)
    if process.create_time()!=state.create_time or Path(process.exe()).resolve()!=state.executable.resolve():
        raise RuntimeError('commander native lifetime changed')
    receipt_token=uuid.uuid4().hex
    request=dict(cmd='owned_commander_select',player_id=roles['model_player_id'],control_receipt_token=receipt_token)
    payload=(json.dumps(request,separators=(',',':'))+'\n').encode()
    peek=ctypes.WinDLL('kernel32',use_last_error=True).PeekNamedPipe
    peek.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong,ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong),ctypes.c_void_p]
    peek.restype=ctypes.c_int
    deadline=time.monotonic()+5
    fd=None
    while fd is None:
        try:fd=os.open('\\\\.\\pipe\\'+adapter.configuration.control_pipe_prefix+str(session.pid),os.O_RDWR|os.O_BINARY)
        except OSError:
            if time.monotonic()>=deadline:raise
            time.sleep(.05)
    try:
        if os.write(fd,payload)!=len(payload):raise RuntimeError('commander native write incomplete')
        response=bytearray()
        while time.monotonic()<deadline:
            available=ctypes.c_ulong()
            if not peek(msvcrt.get_osfhandle(fd),None,0,None,ctypes.byref(available),None):raise ctypes.WinError(ctypes.get_last_error())
            if available.value:
                response.extend(os.read(fd,min(available.value,4096-len(response))))
                if len(response)>=4096:raise RuntimeError('commander native receipt too large')
                if b'\n' in response:break
            time.sleep(.005)
        ack=json.loads(response)
        expected=dict(protocol='native-control-receipt-v2',pid=session.pid,token=receipt_token,cmd=request['cmd'],applied=True)
        if any(ack.get(k)!=v for k,v in expected.items()):raise RuntimeError('commander native request receipt mismatch')
    finally:os.close(fd)
    options=dict(session_token=token,ack_path=adapter.configuration.user_data_root/'__promoter_capability_ack.txt')
    channel=channel_type(CapabilityScarChannel,parse_census)(state.executable.parent,**options)
    channel.visibility_cancelled=lambda:not process.is_running()
    deadline=time.monotonic()+15
    reads=[]
    while time.monotonic()<deadline:
        channel.visibility([(0,0,0)],observer_player_id=roles['model_player_id'],timeout=3)
        auxiliary=channel.last_auxiliary
        domain=auxiliary['player_information']['domains']['own_production']
        commander=domain.get('commander') or {}
        reads.append(dict(game_time=domain['game_time'],commander=commander))
        if commander.get('activation_observed') is True and commander.get('guard_archetype') is True and commander.get('t34_85_unlocked') is True:
            result=dict(schema='native_OWN_commander_selection_verified_v14',request=request,request_receipt=ack,
                roles=roles,episode_token=token,readback=reads,server_definition=5575,
                actual_activation_proved=True,request_receipt_is_not_effect_proof=True,
                no_resource_unit_cp_or_upgrade_write=True,selection_path='actual_roster_identifier_param22_normal_World_command_queue',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            path=Path(output)/'COMMANDER_SELECTION_VERIFIED.json'
            with path.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
            return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),actual_activation_proved=True)
        time.sleep(.1)
    path=Path(output)/'COMMANDER_SELECTION_FAILED.json'
    with path.open('x',encoding='utf8') as f:json.dump(dict(request=request,request_receipt=ack,readback=reads),f,indent=2)
    raise RuntimeError('Guards Motor native activation not proved; training refused')
