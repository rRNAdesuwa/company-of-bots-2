"""One normal selection/hover observation per decision, on the owned desktop.

Only selection hotkeys, mouse movement and tactical-map toggles are sent.
No build/ability/production hotkey or mouse button is allowed. An issued
action never proves that a subject or tooltip existed: only subsequent RGB
and its text perception supply information. Unknown/empty stays unobserved.
"""
from pathlib import Path
import ctypes,hashlib,json,time
from .player_ui_inspect_v23 import KEYS
from .player_ui_inspect_v25 import inspection_plan as ordinary_plan

ALLOWED_KEYS={0x70,0x71,0x72,0x73,0x74,0xbc,0xbe,0xbf,0x2d}


def inspection_plan(profile,definitions):
    original=ordinary_plan(profile,definitions)
    by_label={s['label']:s for s in original}
    first=[]
    def add(label,base,xy=None):
        value=dict(by_label[base],label=label)
        if xy is not None:value['mouse_move']=list(xy)
        first.append(value)
    add('HQ_selected_portrait','select_production_building0_selection',(623,1289))
    for label in ('manpower_tooltip','munitions_tooltip','fuel_tooltip','population_tooltip','command_points','commander_button_0'):
        add('inspect_'+label,label)
    add('next_builder_portrait','select_next_builder_selection',(623,1289))
    add('next_builder_progress','select_next_builder_lower_portrait_progress_area')
    add('tactical_map_open','tactical_map');add('tactical_map_close','tactical_map')
    add('next_infantry_portrait','select_next_infantry_selection',(623,1289))
    add('next_infantry_counter','select_next_infantry_portrait_counter_area')
    add('next_infantry_badge','select_next_infantry_portrait_badge_area')
    add('next_vehicle_portrait','select_next_vehicle_selection',(623,1289))
    plan=first+[s for s in original if s['label']!='tactical_map']
    assert len({s['label'] for s in plan})==len(plan)
    assert all(s['virtual_key'] is None or s['virtual_key'] in ALLOWED_KEYS for s in plan)
    assert sum(s['virtual_key']==0x2d for s in plan)==2
    return plan


class NormalUIReadback:
    def __init__(self,adapter,session,create_time,output,profile):
        from promoter_coh2.loading_gate import _post_key_to_process
        self.session=session;self.create_time=create_time;self.output=Path(output).resolve()
        self.definitions=KEYS.read_bytes();self.plan=inspection_plan(profile,self.definitions)
        self.index=0;self.closed=False;self.last=None
        self._verify()
        desktop=adapter._state(session).desktop_lease
        if desktop is None:raise ValueError('readback requires exact owned isolated desktop')
        self.hwnd=_post_key_to_process(session.pid,0x70,desktop.handle)
        if self.hwnd is None:raise ValueError('owned UI window absent')
        self.user=ctypes.WinDLL('user32',use_last_error=True)
        self.user.PostMessageW.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_size_t,ctypes.c_ssize_t]
        self.user.PostMessageW.restype=ctypes.c_int
        self.user.GetWindowThreadProcessId.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint32)]
        self.user.GetClientRect.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
        self.path=self.output/'NORMAL_UI_READBACK_V42.jsonl';self.stream=self.path.open('xb')

    def _verify(self):
        import psutil
        process=psutil.Process(self.session.pid)
        if (process.create_time()!=self.create_time or self.output.parent.name!='diagnostics' or
            not self.output.name.startswith('player_view_v23_') or
            not Path(process.exe()).resolve().is_relative_to(self.output/'physical_instance')):
            raise ValueError('readback exact native lifetime or private namespace differs')

    def _message(self,message,wparam,lparam):
        if not self.user.PostMessageW(self.hwnd,message,wparam,lparam):raise ctypes.WinError(ctypes.get_last_error())

    def advance(self):
        assert not self.closed
        self._verify();owner=ctypes.c_uint32();self.user.GetWindowThreadProcessId(self.hwnd,ctypes.byref(owner))
        if owner.value!=self.session.pid:raise ValueError('readback HWND changed owner')
        rect=(ctypes.c_long*4)()
        if not self.user.GetClientRect(self.hwnd,rect) or tuple(rect)!=(0,0,2560,1440):raise ValueError('readback client geometry differs')
        step=self.plan[self.index%len(self.plan)];key=step['virtual_key']
        if key is not None:
            assert key in ALLOWED_KEYS
            self._message(0x100,key,0)
            try:time.sleep(.04)
            finally:self._message(0x101,key,0xc0000001)
        x,y=step['mouse_move'];self._message(0x200,0,(y<<16)|x)
        issued=time.time_ns();time.sleep(.55);deadline=time.time_ns()
        value=dict(schema='normal_UI_observation_step_v42',index=self.index,cycle=self.index//len(self.plan),
            phase=step['label'],virtual_key=key,mouse_move=[x,y],issued_at_unix_ns=issued,
            render_not_before_unix_ns=deadline,minimum_dwell_ns=550000000,
            pid=self.session.pid,create_time=self.create_time,hwnd=self.hwnd,
            keydefinitions_sha256=hashlib.sha256(self.definitions).hexdigest(),
            mouse_buttons_sent=0,simulation_commands_sent=0,subject_or_tooltip_existence_inferred=False)
        self.stream.write(json.dumps(value,separators=(',',':')).encode()+b'\n');self.stream.flush()
        self.last=value;self.index+=1
        return dict(value)

    def close(self):
        if not self.closed:self.stream.close();self.closed=True
        return dict(path=str(self.path),sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
            issued_steps=self.index,plan_steps=len(self.plan),cycles=self.index//len(self.plan),
            original_owned_only=True,mouse_buttons_sent=0,simulation_commands_sent=0,
            actual_render_replay_required=True,all_selectable_UI_certified=False)
