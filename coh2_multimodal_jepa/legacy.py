"""Read-only COH2LNNMOE_V1 reader and differentiable replica of coh2_lnn_moe.h."""
from pathlib import Path
from dataclasses import dataclass
import math
import struct

import numpy as np
import torch
from torch import nn

HEADER = struct.Struct("<16s4if3f")
BASE, FULL = 96472, 97961
ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT.parent / "coh2_sim_lab" / "checkpoints_v93_sov_s3"


@dataclass(frozen=True)
class Header:
    faction: int
    generation: int
    stage: int
    n_params: int
    best: float


def point_init(faction):
    """The C upgrade path uses xorshift64* with three 16-bit fractions."""
    s = 0x517CC1B727220A95 ^ ((faction + 1) << 32)
    mask = (1 << 64) - 1
    scale = np.float32(.8) / np.sqrt(np.float32(60))
    result = np.zeros(FULL - BASE, np.float32)
    for j in range(1440):
        s ^= s >> 12
        s ^= (s << 25) & mask
        s ^= s >> 27
        u = s * 0x2545F4914F6CDD1D
        v = sum((u >> shift) & 65535 for shift in (0, 16, 32))
        result[j] = np.float32((v / 65536 - 1.5) * 2) * scale
    return result


def read_bin(path):
    with Path(path).open("rb") as fp:
        raw = fp.read(HEADER.size + FULL * 4 + 1)
    if len(raw) < HEADER.size:
        raise ValueError("truncated V1 header")
    magic, faction, gen, stage, n, best, *_ = HEADER.unpack_from(raw)
    if (magic[:13] != b"COH2LNNMOE_V1" or faction not in (0, 1)
            or n not in (BASE, FULL) or not math.isfinite(best)
            or len(raw) != HEADER.size + 4*n):
        raise ValueError("invalid V1 header or length")
    flat = np.frombuffer(raw, "<f4", offset=HEADER.size).copy()
    if not np.isfinite(flat).all():
        raise ValueError("nonfinite V1 weights")
    if n == BASE:
        flat = np.concatenate((flat, point_init(faction)))
    return Header(faction, gen, stage, n, best), torch.from_numpy(flat)


def mix2(scores, experts):
    # Stable ordering implements strict > and smaller expert index wins ties.
    order = scores.argsort(dim=-1, descending=True, stable=True)[..., :2]
    selected = scores.gather(-1, order)
    w = (selected - selected[..., :1]).clamp(-16, 0).exp()
    w = w / (w.sum(-1, keepdim=True) + 1e-6)
    y = experts.gather(-2, order.unsqueeze(-1).expand(*order.shape, experts.size(-1)))
    return (w.unsqueeze(-1) * y).sum(-2)


class Brain(nn.Module):
    def __init__(self, inputs, hidden, middle, outputs, rate):
        super().__init__()
        self.rate = rate
        self.f = nn.Linear(inputs + hidden, hidden)
        self.g = nn.Linear(inputs + hidden, hidden)
        self.router = nn.Linear(hidden, 8)
        self.w1 = nn.Parameter(torch.randn(8, middle, hidden) * (.8 / math.sqrt(hidden)))
        self.b1 = nn.Parameter(torch.zeros(8, middle))
        self.w2 = nn.Parameter(torch.randn(8, outputs, middle) * (.35 / math.sqrt(middle)))
        self.b2 = nn.Parameter(torch.zeros(8, outputs))

    def packed(self):
        yield from self.f.parameters()
        yield from self.g.parameters()
        yield from self.router.parameters()
        for e in range(8):
            for p in (self.w1, self.b1, self.w2, self.b2):
                yield p[e]

    def forward(self, x, h, dt):
        lo, slope, hi = self.rate
        u = torch.cat((x.clamp(-3, 3), h), -1)
        f = self.f(u)
        sig = torch.where(f > 14, 1., torch.where(f < -14, 0., f.sigmoid()))
        alpha = (-dt.clamp(.25, hi) * (lo + slope * sig)).exp()
        h = alpha * h + (1-alpha) * self.g(u).tanh()
        # Dense evaluation, sparse contributions. C computes just the two winners.
        hidden = (torch.einsum("bi,eji->bej", h, self.w1) + self.b1).tanh()
        outs = torch.einsum("bej,ekj->bek", hidden, self.w2) + self.b2
        return h, mix2(self.router(h), outs)


class Legacy(nn.Module):
    def __init__(self):
        super().__init__()
        self.macro = Brain(52, 64, 64, 30, (.06, 1.8, 8))
        self.micro = Brain(48, 44, 48, 16, (.15, 2.5, 5))
        self.point = nn.Sequential(nn.Linear(60, 24), nn.Tanh(), nn.Linear(24, 1))
        nn.init.zeros_(self.point[-1].weight)
        nn.init.zeros_(self.point[-1].bias)

    def packed(self):
        yield from self.macro.packed()
        yield from self.micro.packed()
        yield from self.point.parameters()

    @torch.no_grad()
    def warm_start(self, path):
        meta, flat = read_bin(path)
        at = 0
        for p in self.packed():
            p.copy_(flat[at:at+p.numel()].view_as(p))
            at += p.numel()
        assert at == FULL
        return meta

    def points(self, h, pf):
        h = h[:, None, :].expand(-1, pf.size(1), -1)
        return 6 * self.point(torch.cat((h, pf.clamp(-3, 3)), -1)).squeeze(-1).tanh()
