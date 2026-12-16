"""Read-only MJA4 shadow. One thread owns every stream in this worker."""
from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

MODES = ("silent", "speak", "continue", "yield_barge_in", "pivot_ack")
CHINESE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff01-\uff0f\uff1a-\uff20]{1,1024}")


def runtime():
    lib = ct.CDLL(str(Path(__file__).with_suffix(".dll")))
    ptr = ct.c_void_p
    lib.live_open.argtypes = [ct.c_char_p,ct.c_char_p]
    lib.live_push.argtypes = [ptr,ct.c_char_p,ct.c_int,ct.c_float,ct.c_int]
    for fn in (lib.live_poll,lib.live_next,lib.live_state):
        fn.argtypes = [ptr,ptr]
    for fn in (lib.live_observe,lib.live_init,lib.live_count):
        fn.argtypes = [ptr]
    lib.live_margin.argtypes = [ptr]
    lib.live_margin.restype = ct.c_float
    lib.live_state.restype = lib.live_close.restype = None
    return lib


class Inbox:
    """Follow complete lines only. Bound even a malformed line with no newline."""
    def __init__(self, path):
        self.path = path
        self.start = 0
        self.discard = False

    def read(self):
        if not self.path or not self.path.exists():
            return None
        with self.path.open("rb") as f:
            if f.seek(0,2) < self.start:
                self.start, self.discard = 0, False
            f.seek(self.start)
            raw = f.readline(3080)
            if not raw.endswith(b"\n"):
                if len(raw)==3080:
                    self.start, self.discard = f.tell(), True
                return None
            self.start = f.tell()
        if self.discard:
            self.discard = False
            return ""
        try:
            line = raw.rstrip(b"\r\n").decode("utf-8-sig")
        except UnicodeError:
            return ""
        # Optional squad address is transport metadata, never language input.
        addr, sep, body = line.partition("\t")
        if sep and re.fullmatch(r"[0-9]{1,10}",addr) and CHINESE.fullmatch(body):
            return (int(addr),body)
        return line if CHINESE.fullmatch(line) else ""


class Shadow:
    def __init__(self, weights, output, inbox=None, *, group_text=False):
        self.lib = runtime()
        name = "Local\\GymDuplex_" + uuid.uuid4().hex
        if not self.lib.live_open(str(weights).encode("mbcs"), name.encode("ascii")):
            raise ValueError("unable to load MJA4 or create shadow queue")
        os.environ["COH2_GYM_SHADOW_QUEUE"] = name
        self.inbox = Inbox(inbox)
        self.output = output
        self.shutdown = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="duplex-shadow")
        self.streams = {}
        self.speakers = {}
        self.meta = {}
        self.utterances = {} if group_text else None
        self.last = None
        self.ep = 0
        self.chunk = ct.create_string_buffer(3)
        self.thread.start()

    def state(self, sq):
        v = (ct.c_int*9)()
        self.lib.live_state(self.streams[sq],v)
        return dict(action=v[:3], mode=MODES[v[3]], epoch=v[4], yielded=v[5], cursor=v[6],
                    speaking=bool(v[7]), receiving=bool(v[8]))

    def emit(self, event, sq, **data):
        row = dict(event=event, ep=self.ep, squad=sq, **self.meta[sq], **self.state(sq), **data)
        # Two squads may publish alternating characters on the same frame.
        # Only concatenate bytes that passed the existing per-character gate.
        if self.utterances is not None and event in ("text","low_margin","end_text"):
            epoch,chars,filtered = self.utterances.get(sq,(None,[],False))
            if epoch != row["epoch"]:
                chars,filtered = [],False
            if event=="end_text":
                row.update(utterance="".join(chars),filtered=filtered)
                self.utterances.pop(sq,None)
            else:
                if event=="text":
                    chars.append(data["text"])
                self.utterances[sq] = (row["epoch"],chars,filtered or event=="low_margin")
        self.log.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")

    def input(self, sq, line):
        if not line:
            self.emit("invalid_input",sq)
            return
        raw = line.encode("utf8")
        before = self.state(sq)
        start = time.perf_counter_ns()
        # A real first-byte event must stop old output even before a scalar is complete.
        blocks = [raw[:1]] + [raw[i:i+96] for i in range(1,len(raw),96)]
        for i, block in enumerate(blocks):
            final = i==len(blocks)-1
            if not self.lib.live_push(self.streams[sq],block,len(block),.002 if i==0 else .021,final):
                raise RuntimeError("MJA4 rejected validated input")
            if i==0:
                first = self.state(sq)
                self.emit("first_byte",sq, before=before, user=line,
                          latency_us=(time.perf_counter_ns()-start)/1000)
                if first["mode"]=="yield_barge_in" and self.lib.live_poll(self.streams[sq],self.chunk):
                    raise RuntimeError("output after yield")
        self.emit("input_end",sq, user=line, before=before,
                  latency_us=(time.perf_counter_ns()-start)/1000)
        self.speakers[sq] = None

    def speak(self):
        for sq in list(self.speakers):
            if self.lib.live_poll(self.streams[sq],self.chunk):
                # Native running minimum across bits seen so far. Do not emit a
                # low-margin character or its suffix. No dictionary or rewriting.
                margin = self.lib.live_margin(self.streams[sq])
                char = self.chunk.raw.decode("utf8","strict")
                if margin >= 2.0:
                    self.emit("text",sq,text=char,margin=round(margin,4))
                else:
                    self.emit("low_margin",sq,margin=round(margin,4))
            else:
                self.speakers.pop(sq)
                self.emit("end_text",sq)

    def consume(self):
        key = (ct.c_int*4)()
        sec = ct.c_float()
        last_poll = last_input = 0
        while True:
            ready = self.lib.live_next(key,ct.byref(sec))
            if ready<0:
                raise RuntimeError("shadow queue overflow")
            if ready:
                ep,frame,sq,mask = key
                if ep!=self.ep:
                    self.ep = ep
                    self.last = None
                    self.streams.clear()
                    self.meta.clear()
                    self.speakers.clear()
                    if self.utterances is not None:
                        self.utterances.clear()
                if sq not in self.streams:
                    stream = ct.create_string_buffer(self.lib.live_size())
                    if not self.lib.live_init(stream):
                        raise RuntimeError("MJA4 init failed")
                    self.streams[sq] = stream
                self.meta[sq] = dict(frame=frame, seconds=round(sec.value,2), mask=mask)
                start = time.perf_counter_ns()
                if not self.lib.live_observe(self.streams[sq]):
                    raise RuntimeError("invalid shadow observation")
                state = self.state(sq)
                us = (time.perf_counter_ns()-start)/1000
                self.emit("obs",sq,inference_us=us)
                if sq>=0:
                    self.last = sq
                # Macro-only frames are ingested but have no speaking squad.
                if sq>=0 and state["speaking"]:
                    self.speakers[sq] = None
            elif self.shutdown.is_set():
                for _ in range(21):
                    if not self.speakers:
                        return
                    self.speak()
                return
            now = time.monotonic()
            if self.last is not None and now-last_input>=.001:
                last_input = now
                line = self.inbox.read()
                if line is not None:
                    # Accept on the most recently active speaking squad, falling
                    # back to the last decision when between utterances.
                    target = next((s for s in reversed(self.speakers)
                                   if s>=0 and self.state(s)["speaking"]),self.last)
                    if isinstance(line,tuple):
                        target,line = line
                        if target not in self.streams:
                            self.emit("unknown_squad",self.last,requested=target)
                            continue
                    self.input(target,line)
            if self.speakers and now-last_poll>=.002:
                self.speak()
                last_poll = now
            if not ready:
                self.shutdown.wait(.001 if self.speakers else .003)

    def _run(self):
        try:
            self.output.parent.mkdir(exist_ok=True,parents=True)
            with self.output.open("a",encoding="utf8",buffering=1) as self.log:
                self.consume()
        except Exception as exc:
            self.error = exc

    def close(self):
        self.shutdown.set()
        self.thread.join()
        counts = (ct.c_int*3)()
        ok = self.lib.live_count(counts)
        self.lib.live_close()
        os.environ.pop("COH2_GYM_SHADOW_QUEUE",None)
        print(f"[SHADOW] produced={counts[0]} consumed={counts[1]} dropped={counts[2]}",flush=True)
        if self.error:
            raise self.error
        if not ok:
            raise RuntimeError("incomplete shadow stream")
        return dict(produced=counts[0], consumed=counts[1], dropped=counts[2])

