"""Private ordinary selection and tooltip inspection; no simulation commands.

An issued UI action is not a visibility certificate. Only the separately
retained player render history can prove what actually appeared. This scans
known HUD locations; it does not claim every unit or conditional panel exists.
"""
from pathlib import Path
import ctypes
import hashlib
import json
import re
import threading
import time

from .player_ui_inspect_v23 import KEYS


def inspection_plan(profile,definitions):
    if (profile['width'],profile['height'])!=(2560,1440):
        raise ValueError('unverified ordinary HUD resolution')
    bindings=[('select_next_builder','Comma',0xbc),('buildadv','V',0x56),
              ('build','B',0x42),('escape','Escape',0x1b)]
    for binding,key,vk in bindings:
        if not re.search(rb'\b'+binding.encode()+rb'\s*=\s*\{[^\n]*"'+key.encode()+rb'"',definitions):
            raise ValueError('ordinary submenu binding differs: '+binding)
    steps=[]
    def add(label,x,y,binding=None):
        steps.append(dict(label=label,mouse_move=[x,y],virtual_key=binding[2] if binding else None,
            key_binding=binding[0] if binding else None,ordinary_UI_only=True))
    add('OWN_builder_selection',1280,720,bindings[0])
    for menu,binding in (('production_buildings',bindings[1]),('field_defenses',bindings[2])):
        add(menu+'_open',1280,720,binding)
        for row,y in enumerate((1151,1253,1355)):
            for col,x in enumerate((2176,2272,2371,2470)):
                add(menu+'_card_'+str(row)+'_'+str(col),x,y)
        add(menu+'_close',1280,720,bindings[3])
    add('OWN_builder_upgrade_upper',1905,1240)
    add('OWN_builder_upgrade_lower',1905,1314)
    return steps


class PrivateInspectionSequence:
    def __init__(self,adapter,session,create_time,output,profile,*,maximum_steps=None):
        from promoter_coh2.loading_gate import _post_key_to_process
        self.adapter=adapter;self.session=session;self.create_time=create_time
        self.output=Path(output).resolve();self.profile=profile
        definitions=KEYS.read_bytes();plan=inspection_plan(profile,definitions)
        self.full_plan_count=len(plan)
        if maximum_steps is not None:
            if not 1<=maximum_steps<=len(plan):raise ValueError('invalid explicit private probe step bound')
            plan=plan[:maximum_steps]
        self.plan=plan;self.events=[];self.error=None;self.stop=threading.Event()
        self._verify()
        desktop=adapter._state(session).desktop_lease
        if desktop is None:raise ValueError('inspection requires owned isolated desktop')
        self.hwnd=_post_key_to_process(session.pid,0x70,desktop.handle)
        if self.hwnd is None:raise ValueError('owned game UI window absent')
        self.user=ctypes.WinDLL('user32',use_last_error=True)
        self.user.PostMessageW.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_size_t,ctypes.c_ssize_t]
        self.user.PostMessageW.restype=ctypes.c_int
        self.user.GetWindowThreadProcessId.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint32)]
        self.user.GetClientRect.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
        self.definitions_sha=hashlib.sha256(definitions).hexdigest()
        self.thread=threading.Thread(target=self._run,name='private-normal-UI-inspection',daemon=True)
        self.thread.start()

    def _verify(self):
        import psutil
        process=psutil.Process(self.session.pid)
        if (process.create_time()!=self.create_time or self.output.parent.name!='diagnostics' or
            not self.output.name.startswith('player_view_v23_') or
            not Path(process.exe()).resolve().is_relative_to(self.output/'physical_instance')):
            raise ValueError('private inspection exact process identity differs')

    def _message(self,message,wparam,lparam):
        if not self.user.PostMessageW(self.hwnd,message,wparam,lparam):
            raise ctypes.WinError(ctypes.get_last_error())

    def _run(self):
        try:
            with (self.output/'NORMAL_UI_INSPECTION_SEQUENCE.jsonl').open('x',encoding='utf8') as ledger:
                for index,step in enumerate(self.plan):
                    if self.stop.is_set():break
                    self._verify();owner=ctypes.c_uint32()
                    self.user.GetWindowThreadProcessId(self.hwnd,ctypes.byref(owner))
                    if owner.value!=self.session.pid:raise ValueError('owned UI HWND changed process')
                    rect=(ctypes.c_long*4)()
                    if not self.user.GetClientRect(self.hwnd,rect) or tuple(rect)!=(0,0,2560,1440):
                        raise ValueError('actual client geometry differs from verified HUD anchors')
                    key=step['virtual_key']
                    if key is not None:
                        self._message(0x100,key,0)
                        try:time.sleep(.04)
                        finally:self._message(0x101,key,0xc0000001)
                    x,y=step['mouse_move'];self._message(0x200,0,(y<<16)|x)
                    event=dict(index=index,issued_at_unix_ns=time.time_ns(),pid=self.session.pid,
                        create_time=self.create_time,hwnd=self.hwnd,**step,
                        keydefinitions_sha256=self.definitions_sha,
                        mouse_buttons_sent=0,simulation_commands_sent=0,
                        actual_tooltip_or_selection_display_proved=False)
                    ledger.write(json.dumps(event,separators=(',',':'))+'\n');ledger.flush()
                    self.events.append(event)
                    self.stop.wait(.55)
        except Exception as error:self.error=error

    def check(self):
        if self.error:raise ValueError('normal UI inspection failed: '+str(self.error)) from self.error

    def completed(self):
        self.check()
        return not self.thread.is_alive() and len(self.events)==len(self.plan)

    def close(self):
        self.stop.set();self.thread.join(2)
        if self.thread.is_alive():raise ValueError('owned inspection thread did not stop')
        self.check()
        return dict(full_plan_steps=self.full_plan_count,requested_steps=len(self.plan),issued_steps=len(self.events),
            source=str(Path(__file__).resolve()),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            all_requested_actions_issued=len(self.events)==len(self.plan),
            actual_display_coverage_requires_render_replay=True,all_player_information_certified=False,
            mouse_buttons_sent=0,simulation_commands_sent=0,thread_stopped=True)
