"""A single liquid sensor stream. No text commands, vocabulary, token IDs or planners."""
from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn

from legacy import Legacy, mix2

H, Z, ACT, TAPS, CLOCK = 64, 32, 19+12+16+3, 4, 8
BYTE_IN = 8*TAPS + CLOCK + 1 + 8
BYTE_DT = .65


def pack(strings, device=None):
    """Padding is -1. Byte 0 is data. End of utterance uses a separate output bit."""
    rows = [list(s.encode("utf-8")) for s in strings]
    result = torch.full((len(rows), max(map(len, rows))), -1, dtype=torch.int64, device=device)
    for i, row in enumerate(rows):
        if row:
            result[i, :len(row)] = torch.tensor(row, device=device)
    return result


def planes(data):
    shifts = torch.arange(8, device=data.device)
    return ((data.clamp_min(0).unsqueeze(-1) >> shifts) & 1).float()


def signals(data):
    """Causal FIR delay line, four clocks, presence. No dependence on future bytes."""
    b, t = data.shape
    bits = (planes(data)*2 - 1) * (data >= 0).unsqueeze(-1)
    pad = torch.nn.functional.pad(bits, (0, 0, TAPS-1, 0))
    history = torch.cat([pad[:, j:j+t] for j in range(TAPS)], -1)
    time = torch.arange(1, t+1, device=data.device, dtype=bits.dtype)
    phase = time[:, None] * bits.new_tensor([.13, .37, .81, 1.77])
    clock = torch.cat((phase.sin(), phase.cos()), -1).expand(b, -1, -1)
    # Causal integrator preserves earlier bytes of long, multi-clause instructions.
    slow = bits.cumsum(1) / time.sqrt()[None, :, None]
    return torch.cat((history, clock, (data >= 0).unsqueeze(-1).float(), slow), -1)


class State(NamedTuple):
    h: torch.Tensor
    z: torch.Tensor
    drive: torch.Tensor


class Policy(NamedTuple):
    macro: torch.Tensor
    micro: torch.Tensor
    point: torch.Tensor
    value: torch.Tensor


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = nn.Linear(52+48+64+44, 2*H)
        self.sensory = nn.Linear(BYTE_IN, 2*H, bias=False)
        self.loop = nn.Linear(H, 2*H, bias=False)
        self.router = nn.Linear(H, 4)
        self.experts = nn.Linear(H, 4*Z)
        self.project = nn.Linear(H, Z)

    def step(self, h, drive, dt):
        rate, target = (drive + self.loop(h)).chunk(2, -1)
        alpha = (-dt * (.08 + 1.92 * rate.sigmoid())).exp()
        return alpha*h + (1-alpha)*target.tanh()

    def latent(self, h):
        experts = self.experts(h).unflatten(-1, (4, Z)).tanh()
        return self.project(h) + mix2(self.router(h), experts)

    def field_drive(self, field):
        sensed = torch.cat((field[..., :100], field[..., 100:]*.15), -1)
        return self.field(sensed.clamp(-3, 3))

    def observe(self, field, dt, h=None):
        drive = self.field_drive(field)
        if h is None:
            h = drive.new_zeros(*drive.shape[:-1], H)
        h = self.step(h, drive, dt.clamp(.25, 8))
        return State(h, self.latent(h), drive)

    def sequence(self, field, dt, initial=None):
        drive = self.field_drive(field)
        h = drive.new_zeros(len(field), H) if initial is None else initial
        trace = []
        for u, delta in zip(drive.unbind(1), dt.clamp(.25, 8).unbind(1)):
            h = self.step(h, u, delta)
            trace.append(h)
        h = torch.stack(trace, 1)
        return State(h, self.latent(h), drive)

    def listen(self, state, data, trace=False):
        h, _, drive = state
        history = [h]
        acoustic = self.sensory(signals(data))
        for s, valid in zip(acoustic.unbind(1), (data >= 0).unbind(1)):
            next_h = self.step(h, drive + s, BYTE_DT)
            h = torch.where(valid[:, None], next_h, h)
            if trace:
                history.append(h)
        if trace:
            h = torch.stack(history, 1)
        return State(h, self.latent(h), drive)


def intents(z, successor, goal):
    return successor-z, goal.detach()-z


class Operator(nn.Module):
    """The exact same four slots and parameters for physical, future, and sensor intents."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(3*Z+24, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.motor = nn.Linear(64, 30+16+16)
        self.value = nn.Sequential(nn.Linear(Z, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.motor.weight)
        nn.init.zeros_(self.motor.bias)

    def forward(self, z, delta, history, prior, pf, point_prior):
        x = torch.cat((z, delta, z*delta, history), -1)
        raw = self.motor(self.trunk(x))
        mac, mic, query = raw.split((30, 16, 16), -1)
        points = point_prior + (pf.clamp(-3, 3) * query.unsqueeze(-2)).sum(-1)
        return Policy(prior[..., :30] + mac, prior[..., 30:] + mic,
                      points, self.value(z).squeeze(-1))


class Unified(nn.Module):
    def __init__(self, warm=None):
        super().__init__()
        self.base = Legacy()
        self.meta = None if warm is None else self.base.warm_start(warm)
        self.base.requires_grad_(False)
        self.online = Encoder()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.action = nn.Linear(ACT, 24, bias=False)
        self.predictor = nn.Sequential(nn.Linear(Z+24, 96), nn.SiLU(), nn.Linear(96, Z))
        self.actor = Operator()
        self.readout = nn.Sequential(nn.Linear(H+Z, 128), nn.SiLU(), nn.Linear(128, 9))

    @torch.no_grad()
    def update_target(self, decay=.98):
        if not 0 <= decay <= 1:
            raise ValueError("bad EMA coefficient")
        for slow, online in zip(self.target.parameters(), self.online.parameters(), strict=True):
            slow.lerp_(online, 1-decay)

    def predict(self, z, action):
        return z + self.predictor(torch.cat((z, self.action(action)), -1))

    def preprocess(self, mx, sx, hm, hs, dt):
        hm, ma = self.base.macro(mx, hm, dt)
        hs, mi = self.base.micro(sx, hs, dt)
        return torch.cat((mx, sx, hm, hs), -1), torch.cat((ma, mi), -1)

    def control(self, state, previous, prior, pf, point_prior, data=None, goal=None):
        if goal is not None and data is not None:
            raise ValueError("supply one endpoint")
        endpoint = state if data is None else self.online.listen(state, data)
        delta = (endpoint.z if goal is None else goal.detach()) - state.z
        return self.actor(state.z, delta, self.action(previous), prior, pf, point_prior)

    def byte_logits(self, state):
        return self.readout(torch.cat((state.h, state.z), -1))

    def teacher(self, state, question, reply):
        prompt = self.online.listen(state, question)
        stream = self.online.listen(prompt, reply, trace=True)
        return self.byte_logits(stream)

    @torch.no_grad()
    def generate(self, state, question, limit=48):
        """Greedy feedback of emitted bits. No UTF-8 repair, retrieval or string completion."""
        s = self.online.listen(state, question)
        output = []
        live = torch.ones(len(s.h), dtype=torch.bool, device=s.h.device)
        weights = 1 << torch.arange(8, device=s.h.device)
        for _ in range(limit):
            logits = self.byte_logits(s)
            live = live & (logits[:, 8] < 0)
            if not live.any():
                break
            byte = ((logits[:, :8] >= 0) * weights).sum(-1)
            output.append(torch.where(live, byte, -1))
            u = signals(torch.stack(output, 1))[:, -1]
            h = self.online.step(s.h, s.drive+self.online.sensory(u), BYTE_DT)
            s = State(h, self.online.latent(h), s.drive)
        if not output:
            return [b""] * len(s.h)
        return [bytes(b for b in row if b >= 0)
                for row in torch.stack(output, 1).cpu().tolist()]
