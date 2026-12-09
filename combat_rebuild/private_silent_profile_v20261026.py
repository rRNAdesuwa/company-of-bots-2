"""Silence only the new isolated Standard-AI collection profiles before launch."""
import hashlib,re,time
from pathlib import Path
from .private_profile_v20261025 import copy_profile as original
from .collection_storage_policy_v20261026 import ROOT
from .compact import write_json

def copy_profile(target):
    target=Path(target).resolve()
    if not target.is_relative_to(ROOT.resolve()):raise ValueError('new private collection profile required')
    receipt=original(target);p=target/'configuration_system.lua';before=p.read_bytes();after=before;changes=[]
    for name in ('mastervolume','musicvolume','sfxvolume','speechvolume'):
        pat=rb'(setting\s*=\s*"'+name.encode()+rb'"\s*,\s*value\s*=\s*)([0-9]+(?:\.[0-9]+)?)'
        matches=list(re.finditer(pat,after))
        if len(matches)!=1:raise ValueError('expected exactly one private audio setting')
        changes.append(dict(setting=name,before=matches[0].group(2).decode(),after='0'))
        after=re.sub(pat,lambda m:m.group(1)+b'0',after,count=1)
    p.write_bytes(after)
    if p.read_bytes()!=after:raise ValueError('private silent settings readback differs')
    audio=dict(created=time.time(),pre_native_launch=True,changes=changes,path=str(p),
        before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=hashlib.sha256(after).hexdigest(),
        real_user_profile_modified=False,system_volume_modified=False,gameplay_settings_modified=False)
    write_json(target.parent/'SILENT_STARTUP_RECEIPT.json',audio)
    return dict(receipt,silent_startup=audio)
