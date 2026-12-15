"""Nonblocking reference scheduler, one owner per squad. Times in game seconds."""
import math

import cpu4
import torch

from duplex import SILENT, SPEAK, CONTINUE, YIELD_BARGE_IN, PIVOT_ACK
from stream import Frame, clocks, LIMIT, signal


def validate(data, final):
    for i in range(0, len(data), 3):
        a = data[i]
        if not 227 <= a <= 239:
            raise ValueError("仅接受中文")
        if i+1 < len(data) and not 128 <= data[i+1] < 192:
            raise ValueError("无效续字节")
        if i+2 < len(data):
            b, c = data[i+1:i+3]
            u = ((a & 15) << 12) | ((b & 63) << 6) | (c & 63)
            if not 128 <= c < 192 or not (0x4e00 <= u <= 0x9fff or 0x3000 <= u <= 0x303f
                                        or 0xff01 <= u <= 0xff0f or 0xff1a <= u <= 0xff20):
                raise ValueError("仅接受中文与全角标点")
    if final and len(data)%3:
        raise ValueError("末尾缺字节")


class Session:
    def __init__(self, net):
        self.net = net
        self.memory = self.stats = self.batch = self.context = None
        self.frame = Frame(torch.zeros(1, 128), torch.zeros(1, 64), torch.zeros(1, 256))
        self.preview = self.frame
        self.tail = b""
        self.opened = self.queued = False
        self.epoch = self.yields = self.cursor = 0
        self.mode = SILENT
        self.control = torch.zeros(1, 5)
        self.logits = torch.zeros(1, 16)
        self.margin = 0.

    def _decide(self, slow):
        self.memory, self.policy, self.ix, self.post, self.value = self.net.decide(
            self.frame, slow, self.previous, self.batch)

    def _route(self, ready, arrival, final):
        busy = self.context is not None
        flags = torch.tensor([[ready, busy, arrival, self.opened, final]], dtype=torch.float32)
        z = self.preview.z if arrival or self.opened else self.memory.slow
        self.control = self.net.turn(self.post, z, self.memory.prev, flags)
        self.mode = int(self.control.argmax())
        if self.mode == YIELD_BARGE_IN:
            self.context = None
            self.yields += 1
            self.cursor = 0
        elif self.mode in (SPEAK, PIVOT_ACK):
            self.context = self.net.voice.context(self.post)
            self.last = self.prev = torch.zeros(1, 64)
            self.cursor = 0
            self.margin = 1.e20
            self.epoch += 1

    @torch.no_grad()
    def push_obs(self, d):
        dt = float(d["dt"][0, 0, 0])
        if len(d["dt"]) != 1 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("需要一帧正时间间隔的观测")
        self.batch = d
        self.frame = self.net.observe(d, None if self.memory is None else self.memory.h)
        self.previous = d["previous"] if self.memory is None else self.memory.prev
        if self.queued:
            slow = self.net.intent(self.frame, self.stats)
            self.stats = None
        else:
            slow = self.frame.z*0 if self.memory is None else self.memory.slow*math.exp(-dt/24)
        self._decide(slow)
        self._route(True, self.queued, self.queued)
        self.queued = False

    @torch.no_grad()
    def push_utf8_chunk(self, chunk, dt, final=False):
        if not math.isfinite(dt) or dt < 0 or len(chunk) > 96 or (not chunk and not final):
            raise ValueError("时间或块长度错误")
        data = self.tail+chunk
        validate(data, final)
        n = len(data)//3
        start = not self.opened
        count = n+(0 if start or self.stats is None else int(self.stats[3]))
        if count > 1024 or (final and not count):
            raise ValueError("空句或句子过长")
        if start:
            self.stats = None
            self.preview = self.frame
            self.queued = False
        self.tail = data[3*n:]
        if n:
            raw = torch.tensor(list(data[:3*n])).view(1, n, 3)
            self.stats = self.net.accumulate(raw, self.stats)
        if self.stats is not None:
            self.preview = self.net.integrate(self.frame, self.stats, self.preview.h, dt)
        self.opened = not final
        if self.memory is None:
            self.queued = final
            return
        if not final or self.context is not None:
            self._route(False, True, final)
        if final:
            # Re-evaluate the same frame with its original incoming history, once.
            self._decide(self.net.intent(self.frame, self.stats))
            self.stats = None
            self._route(False, True, True)

    def step_action(self):
        if self.memory is None:
            return (-1, -1, -1)
        return tuple(self.ix[0].tolist())

    @torch.no_grad()
    def poll_text_chunk(self):
        if self.context is None:
            return b""
        self._route(False, False, False)
        if self.mode != CONTINUE:
            return b""
        t = clocks(torch.tensor([self.cursor]))
        self.logits = self.net.voice.read(torch.cat((self.context, self.last, self.prev, t), 1))
        y = self.logits[0]
        self.margin = min(self.margin, abs(float(y[15])))
        if y[15] >= 0:
            self.context = None
            self.mode = SILENT
            return b""
        self.margin = min(self.margin, float(y[:15].abs().amin()))
        u = 0x3000+int(((y[:15] >= 0)*(1 << torch.arange(15))).sum())
        if not (0x4e00 <= u <= 0x9fff or 0x3000 <= u <= 0x303f):
            self.context = None
            self.mode = SILENT
            self.margin = 0.
            return b""
        raw = (224+(u >> 12), 128+((u >> 6) & 63), 128+(u & 63))
        self.prev, self.last = self.last, signal(torch.tensor([raw]))
        self.cursor += 1
        if self.cursor == LIMIT:
            self.context = None
            self.mode = SILENT
            self.margin = 0.
        return bytes(raw)
