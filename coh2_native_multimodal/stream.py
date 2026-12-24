"""Phase 2. Causal sensor, persistent intent, one action law, efference copy, byte generation."""
from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from legacy import Legacy, mix2

from architecture import SPEC

H, Z, A, E, LIMIT = (SPEC[k] for k in ("hidden", "latent", "action", "experts", "limit"))


def packets(lines):
    """A clock tick consumes three raw UTF-8 bytes. No scalar IDs are indexed."""
    raw = [x.encode("utf8") for x in lines]
    length = max(3, max(map(len, raw)))
    if any(len(x) % 3 or any(not (224 <= a <= 239 and 128 <= b < 192 and 128 <= c < 192)
            for a, b, c in zip(x[::3], x[1::3], x[2::3])) for x in raw):
        raise ValueError("请使用中文全角输入")
    return torch.tensor([list(x)+[-1]*(length-len(x)) for x in raw]).view(len(raw), -1, 3)


def signal(raw):
    """16 payload planes, three cyclic second-order moments and a one-clock delay."""
    a, b, c = raw.unbind(-1)
    payload = ((a & 15) << 12) + ((b & 63) << 6) + (c & 63)
    bits = (2*((payload[..., None] >> torch.arange(16, device=raw.device)) & 1)-1).float()
    bits = bits * (a >= 0).unsqueeze(-1)
    return torch.cat((bits, bits*bits.roll(1, -1), bits*bits.roll(4, -1),
                      bits*bits.roll(7, -1)), -1)


def delay(x):
    return F.pad(x[:, :-1], (0, 0, 1, 0))


class Frame(NamedTuple):
    h: torch.Tensor
    z: torch.Tensor
    drive: torch.Tensor


class Choice(NamedTuple):
    macro: torch.Tensor
    micro: torch.Tensor
    point: torch.Tensor
    gates: torch.Tensor


class Loop(NamedTuple):
    h: torch.Tensor
    slow: torch.Tensor
    prev: torch.Tensor


class Liquid(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(208))
        self.register_buffer("scale", torch.ones(208))
        self.field = nn.Linear(208, H*2)
        self.loop = nn.Linear(H, H*2, bias=False)
        self.route = nn.Linear(H, E)
        self.experts = nn.Linear(H, Z*E)
        self.project = nn.Linear(H, Z)

    def step(self, h, drive, dt):
        rate, target = (self.loop(h)+drive).chunk(2, -1)
        keep = (-dt*(.08+1.92*rate.sigmoid())).exp()
        return keep*h + (1-keep)*target.tanh()

    def encode(self, h, drive):
        expert = self.experts(h).unflatten(-1, (E, Z)).tanh()
        return Frame(h, self.project(h)+mix2(self.route(h), expert), drive)

    def observe(self, x, dt, h=None):
        drive = self.field(((x-self.center)*self.scale).clamp(-3, 3))
        if h is None:
            h = torch.zeros_like(drive[..., :H])
        return self.encode(self.step(h, drive, dt.clamp(.25, 8)), drive)

    def sequence(self, x, dt):
        drive = self.field(((x-self.center)*self.scale).clamp(-3, 3))
        h = torch.zeros_like(drive[:, 0, :H])
        states = []
        for u, t in zip(drive.unbind(1), dt.clamp(.25, 8).unbind(1)):
            h = self.step(h, u, t)
            states.append(h)
        return self.encode(torch.stack(states, 1), drive)


class Law(nn.Module):
    """All four conditions use this same residual and the same prior confidence."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(3*Z+A, 192), nn.SiLU(),
                                   nn.Linear(192, 128), nn.SiLU())
        self.motor = nn.Linear(128, 19+12+16+3+3)
        nn.init.normal_(self.motor.weight, std=.008)
        nn.init.zeros_(self.motor.bias)

    def forward(self, z, delta, history, d):
        x = torch.cat((z, delta, z*delta, history), -1)
        energy = delta.square().mean(-1, keepdim=True)
        amp = .08 + energy.square()/(1+energy)
        raw = amp*self.motor(self.trunk(x))
        ma, mi, q, gate, trust = raw.split((19, 12, 16, 3, 3), -1)
        keep = 1/(1+trust.square())
        a = (d["prior"][:, :19] + d["mbias"])*keep[:, :1] + ma
        b = (d["prior"][:, 30:42] + d["sbias"])*keep[:, 1:2] + mi
        p = (d["point_prior"]+d["pbias"])*keep[:, 2:3]
        p = p + (q.unsqueeze(1)*d["pf"].clamp(-3, 3)).sum(-1)
        g = d["prior"][:, 19:22] + gate + gate.new_tensor([0., -.6, .25])
        return Choice(a, b, p, g)


def categorical(p, d, temperature=None):
    out = []
    for i, (v, name) in enumerate(zip(p[:3], ("mmask", "smask", "pmask"))):
        scale = d["temp"][:, i:i+1] if temperature is None else temperature
        mask = d[name]
        v = (v/scale).masked_fill(~mask, -1e9)
        out.append(F.log_softmax(v, -1).masked_fill(~mask, -1e9))
    return out


def greedy(p, d, straight=False):
    """Use the selected action, never the recorded action. Withhold stale point sets."""
    cats = categorical(p, d)
    parts, indices = [], []
    for v in cats:
        best = v.argmax(-1)
        ok = v.amax(-1) > -1e8
        ix = torch.where(ok, best, -1)
        hard = (torch.arange(v.size(1), device=v.device) == ix[:, None]).float()
        if straight:
            prob = v.exp()
            hard = hard+(prob-prob.detach())
        indices.append(ix)
        parts.append(hard)
    macro, micro, pt = indices
    match = (micro == d["point_order"]) & (micro >= 0) & (micro <= 3)
    pt = torch.where(match, pt, -1)
    selected = (parts[2].unsqueeze(-1)*d["pf"]).sum(1)*match[:, None]
    g = (p.gates >= 0).float()
    if straight:
        prob = (p.gates/d["temp"][:, 3:4]).sigmoid()
        g = g+(prob-prob.detach())
    return torch.stack((macro, micro, pt), 1), torch.cat(
        (parts[0], parts[1], selected, (2*g-1)*d["gmask"]), 1)


def clocks(t):
    phase = t.float().unsqueeze(-1)*t.new_tensor([.31, .71, 1.43, 2.39], dtype=torch.float)
    return torch.cat((phase.sin(), phase.cos()), -1)


class Voice(nn.Module):
    """Causal two-packet FIR decoder. Only the fused state and its own prefix are visible."""
    def __init__(self):
        super().__init__()
        self.anchor = nn.Linear(H+Z, 128)
        self.read = nn.Sequential(nn.Linear(128+128+8, 224), nn.SiLU(),
                                  nn.Linear(224, 160), nn.SiLU(), nn.Linear(160, 16))

    def context(self, post):
        return self.anchor(torch.cat((post.h[:, :50], .12*post.h[:, 50:], .12*post.z), -1)).tanh()

    def teacher(self, post, raw):
        x = F.pad(signal(raw), (0, 0, 1, 0))
        t = clocks(torch.arange(x.size(1), device=x.device))
        a = self.context(post)[:, None].expand(-1, x.size(1), -1)
        return self.read(torch.cat((a, x, delay(x), t.expand(len(x), -1, -1)), -1))

    @torch.no_grad()
    def generate(self, post, limit=LIMIT):
        a = self.context(post)
        last = prev = torch.zeros_like(a[:, :64])
        alive = torch.ones_like(a[:, 0], dtype=torch.bool)
        weights = 1 << torch.arange(15, device=a.device)
        result = []
        for clock in clocks(torch.arange(limit, device=a.device)).unbind(0):
            y = self.read(torch.cat((a, last, prev, clock.expand(len(a), -1)), -1))
            alive = alive & (y[:, 15] < 0)
            if not alive.any():
                break
            # Every possible 15-bit word maps into U+3000..U+AFFF. No repair or dictionary.
            u = 0x3000 + ((y[:, :15] >= 0)*weights).sum(-1)
            raw = torch.stack((224+(u >> 12), 128+((u >> 6) & 63), 128+(u & 63)), -1)
            result.append(torch.where(alive[:, None], raw, -1))
            prev, last = last, signal(raw)
        if not result:
            return [b""]*len(a)
        return [bytes(v for v in row if v >= 0)
                for row in torch.cat(result, 1).cpu().tolist()]


class Stream(nn.Module):
    def __init__(self, warm=None):
        super().__init__()
        self.base = Legacy()
        self.meta = self.base.warm_start(warm) if warm else None
        self.base.requires_grad_(False)
        self.online = Liquid()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.action = nn.Linear(50, A, bias=False)
        self.actor = Law()
        self.value = nn.Sequential(nn.Linear(Z, 96), nn.SiLU(), nn.Linear(96, 1))
        self.predictor = nn.Sequential(nn.Linear(Z+A, 192), nn.SiLU(), nn.Linear(192, Z))
        self.sensory = nn.Linear(128, 192)
        self.hear = nn.Linear(192, 2*H)
        self.write = nn.Linear(A, H*2, bias=False)
        self.focus = nn.Linear(Z, H*2, bias=False)
        self.voice = Voice()

    @torch.no_grad()
    def normalize(self, field):
        self.online.center.copy_(field.mean(0))
        self.online.scale.copy_(1/field.std(0, correction=0).clamp_min(.08))
        self.target.load_state_dict(self.online.state_dict())

    @torch.no_grad()
    def ema(self):
        torch._foreach_lerp_(list(self.target.parameters()), list(self.online.parameters()), .02)

    def preprocess(self, mx, sx, hm, hs, dt):
        hm, ma = self.base.macro(mx, hm, dt)
        hs, mi = self.base.micro(sx, hs, dt)
        return torch.cat((mx, sx, hm, hs), -1), torch.cat((ma, mi), -1)

    def predict(self, z, act):
        return z+self.predictor(torch.cat((z, self.action(act)), -1))

    def listen(self, state, raw):
        x = signal(raw)
        y = F.silu(self.sensory(torch.cat((x, delay(x)), -1)))
        ok = raw[..., :1] >= 0
        mean = (y*ok).sum(1)/ok.sum(1).clamp_min(1)
        peak = y.masked_fill(~ok, -1).amax(1)
        u = self.hear(peak+.35*mean)
        h = self.online.step(.10*state.h, u+.05*state.drive, 1.6)
        return 3.5*self.online.encode(h, u).z.tanh()*ok.any(1)

    def commit(self, state, act, slow, field):
        u = .22*state.drive + 5*self.write(self.action(act)) + .035*self.focus(slow)
        h = self.online.step(state.h, u, 1.45)
        # Retain continuous efference and both measured VP margins against saturation.
        h = torch.cat((4*self.action(act)+.05*h[:, :48],
                       3*field[:, 9:10]+.05*h[:, 48:49],
                       3*field[:, 43:44]+.05*h[:, 49:50], h[:, 50:]), 1)
        return self.online.encode(h, u)

    def tick(self, d, memory=None, raw=None, straight=False):
        dt = d["dt"][:, 0]
        state = self.online.observe(d["field"][:, 0], dt, None if memory is None else memory.h)
        prev = d["previous"] if memory is None else memory.prev
        slow = torch.zeros_like(state.z) if memory is None else memory.slow*(-dt/24).exp()
        if raw is not None:
            slow = torch.where((raw[..., 0] >= 0).any(1, keepdim=True), self.listen(state, raw), slow)
        policy = self.actor(state.z, slow, self.action(prev), d)
        ix, act = greedy(policy, d, straight)
        post = self.commit(state, act, slow, d["field"][:, 0])
        return Loop(post.h, slow, act), policy, ix, post, self.value(state.z).squeeze(1)

