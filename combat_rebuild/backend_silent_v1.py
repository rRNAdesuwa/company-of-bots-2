"""Set only the isolated game's four audio volumes before native launch."""
from contextlib import contextmanager
from types import FunctionType
from pathlib import Path
import hashlib,re,time
from . import backend_construction_v4 as previous
from .compact import write_json,sha
from .model_audio_v1 import PRIVATE
from fresh_start_20261006_trial.learner.human_input_v68.private_files import copy_profile,check_private


def silent_audio_bytes(raw):
    changes=[];result=raw
    for name in ('mastervolume','musicvolume','sfxvolume','speechvolume'):
        pattern=rb'(setting\s*=\s*"'+name.encode()+rb'"\s*,\s*value\s*=\s*)([0-9]+(?:\.[0-9]+)?)'
        matches=list(re.finditer(pattern,result))
        if len(matches)!=1:raise ValueError('private audio setting must occur exactly once: '+name)
        old=matches[0].group(2).decode('ascii')
        result=re.sub(pattern,lambda m:m.group(1)+b'0',result,count=1)
        changes.append(dict(setting=name,before=old,after='0'))
    return result,changes


def silent_copy_profile(target):
    target=check_private(target)
    if not target.resolve().is_relative_to(PRIVATE):raise ValueError('audio change is limited to this cycle private game')
    receipt=copy_profile(target)
    config=target/'configuration_system.lua';before=config.read_bytes()
    result,changes=silent_audio_bytes(before)
    config.write_bytes(result)
    if config.read_bytes()!=result:raise ValueError('private audio configuration write/read differs')
    audio=dict(pre_native_launch=True,private_configuration=str(config),changed_settings=changes,
        before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=sha(config),
        real_user_profile_modified=False,system_or_other_application_volume_modified=False,
        gameplay_settings_modified=False,created=time.time())
    write_json(target.parent/'SILENT_STARTUP_RECEIPT.json',audio)
    return dict(receipt,silent_startup=audio)


_open=previous.open_match.__wrapped__
open_match=contextmanager(FunctionType(_open.__code__,dict(_open.__globals__,copy_profile=silent_copy_profile),
    _open.__name__,_open.__defaults__,_open.__closure__))
