"""Normal selection/hover only, restricted to a private owned game window."""
from pathlib import Path
import ctypes
import hashlib
import time

KEYS=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/unpacked/Data/game/keydefaults.lua')


PHASES=('home_tooltip','own_infantry','tactical_map')


def inspection_spec(phase,definitions,profile):
    """Whitelisted ordinary UI actions; no gameplay, debug or spectator keys."""
    import re
    if phase=='home_tooltip':
        pattern=rb'select_production_building0\s*=\s*\{\{\s*combo="F1",\s*repeatCount=0'
        key='F1';vk=0x70;binding='select_production_building0'
        mouse=[round(profile['width']*.85),round(profile['height']*.8)]
    elif phase=='own_infantry':
        pattern=rb'select_next_infantry\s*=\s*\{\{\s*combo="Period"'
        key='Period';vk=0xbe;binding='select_next_infantry';mouse=[round(profile['width']*.5),round(profile['height']*.5)]
    elif phase=='tactical_map':
        pattern=rb'toggle_tactical_map\s*=\s*\{"Numpad0",\s*"Insert"\}'
        key='Insert';vk=0x2d;binding='toggle_tactical_map';mouse=[round(profile['width']*.5),round(profile['height']*.5)]
    else:
        raise ValueError('unreviewed UI inspection phase')
    if not re.search(pattern,definitions):raise ValueError('normal UI inspection binding changed: '+binding)
    return dict(phase=phase,key=key,vk=vk,binding=binding,mouse_move=mouse)


def inspect_private_ui(adapter,session,create_time,output,profile,phase='home_tooltip'):
    import psutil
    from promoter_coh2.loading_gate import _post_key_to_process
    output=Path(output).resolve();process=psutil.Process(session.pid)
    if (process.create_time()!=create_time or output.parent.name!='diagnostics' or
        not output.name.startswith('player_view_v23_') or
        not Path(process.exe()).resolve().is_relative_to(output/'physical_instance')):
        raise ValueError('private UI inspection identity mismatch')
    state=adapter._state(session)
    if state.desktop_lease is None:raise ValueError('private UI inspection requires isolated desktop')
    definitions=KEYS.read_bytes()
    spec=inspection_spec(phase,definitions,profile)
    hwnd=_post_key_to_process(session.pid,spec['vk'],state.desktop_lease.handle)
    if hwnd is None:raise ValueError('private normal UI message not delivered')
    user32=ctypes.WinDLL('user32',use_last_error=True)
    user32.PostMessageW.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_size_t,ctypes.c_ssize_t]
    user32.PostMessageW.restype=ctypes.c_int
    # Hover the command-card cell observed in the retained full-size HUD.
    # This sends no mouse button, ability, purchase or game-state command.
    x,y=spec['mouse_move']
    if not user32.PostMessageW(hwnd,0x0200,0,(y<<16)|x):raise ctypes.WinError(ctypes.get_last_error())
    issued_at_ns=time.time_ns()
    time.sleep(.3)
    return dict(schema='normal_owned_private_UI_inspection_v23',pid=session.pid,create_time=create_time,
        hwnd=hwnd,at=time.time(),issued_at_unix_ns=issued_at_ns,**spec,
        keydefinitions=str(KEYS),keydefinitions_sha256=hashlib.sha256(definitions).hexdigest(),
        mouse_buttons_sent=0,simulation_commands_sent=0,
        actual_selection_or_tooltip_display_proved=False,
        required_readback='retained player RGB and independent native UI display gates')


def inspect_private_home_ui(adapter,session,create_time,output,profile):
    return inspect_private_ui(adapter,session,create_time,output,profile)
