"""Restore the owner's ordinary display detail in a private V23 instance.

The headless battle stager intentionally uses a compact display. That profile
is unsuitable as evidence of full player-visible UI. Never edits the real
player configuration, simulation settings, or an existing formal instance.
"""
from pathlib import Path
import hashlib,re

DISPLAY_FIELDS=('width','height','antialiasing','shadows','reflections',
    'postprocessing','ambocclquality','texturedetail')

def values(text):
    matches=re.findall(r'setting\s*=\s*"([^"\r\n]+)"\s*,\s*value\s*=\s*(\d+)',text)
    result={}
    for name,value in matches:
        if name in result:raise ValueError('duplicate graphics setting '+name)
        result[name]=int(value)
    return result

def restore_display(text,normal):
    original=values(text);source=values(normal)
    wanted={k:source[k] for k in DISPLAY_FIELDS}
    if not 1280<=wanted['width']<=4096 or not 720<=wanted['height']<=2160:
        raise ValueError('ordinary readable display dimensions required')
    # An isolated window does not change the player view. VSync affects only
    # presentation cadence; no simulation option is copied or modified.
    wanted.update(window=1,verticalsync=0)
    for name,value in wanted.items():
        pattern=r'(setting\s*=\s*"'+re.escape(name)+r'"\s*,\s*value\s*=\s*)\d+'
        text,count=re.subn(pattern,lambda m:m[1]+str(value),text)
        if count!=1:raise ValueError('missing/duplicate private display setting '+name)
    after=values(text)
    if any(after.get(k)!=v for k,v in original.items() if k not in wanted):
        raise ValueError('non-display configuration changed')
    return text,wanted

def configure_private_display(instance,normal_config):
    instance=Path(instance).resolve();normal_config=Path(normal_config).resolve()
    if not re.fullmatch('player_view_v23_[0-9a-f]{32}',instance.parent.name) or instance.name!='physical_instance':
        raise ValueError('new private V23 diagnostic instance required')
    path=instance/'user/configuration_system.lua'
    if path.resolve()==normal_config:raise ValueError('real configuration is read-only')
    normal_bytes=normal_config.read_bytes();before=path.read_bytes()
    result,profile=restore_display(before.decode('utf-8-sig'),normal_bytes.decode('utf-8-sig'))
    path.write_text(result,encoding='utf8')
    if normal_config.read_bytes()!=normal_bytes:raise ValueError('real player configuration changed')
    return dict(source=str(normal_config),source_sha256=hashlib.sha256(normal_bytes).hexdigest(),
        private_path=str(path),private_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        profile=profile,normal_display_detail_restored=True,real_profile_unchanged=True,
        simulation_settings_unchanged=True,full_rendered_information_certified=False)
