"""MJA4. One causal sensor and one motor loop. No string decisions."""
import cpu4
import torch
from torch import nn
from torch.nn import functional as F

from stream import Stream, Loop, Law, Voice, Choice, signal, greedy

from architecture import SPEC
SILENT, SPEAK, CONTINUE, YIELD_BARGE_IN, PIVOT_ACK = range(len(SPEC["modes"]))


class CalibratedLaw(Law):
    def __init__(self):
        super().__init__()
        self.gain = nn.Linear(64, 3)
        nn.init.zeros_(self.gain.weight)
        nn.init.constant_(self.gain.bias, 12.)
        self.floor = .5
        self.calibrated = True

    def forward(self, z, delta, history, d):
        p = super().forward(z, delta, history, d)
        power = delta.square().mean(-1, keepdim=True)
        energy = power.clamp_max(1.)
        gain = self.gain(delta)
        k = .25*(1-energy) + energy*(self.floor+(1-self.floor)*gain.sigmoid())
        m, s, q = k.split(1, -1)
        a = d["prior"][:, :19]+d["mbias"]
        b = d["prior"][:, 30:42]+d["sbias"]
        c = d["point_prior"]+d["pbias"]
        point = q*p.point+(1-q)*c
        if self.calibrated:
            # A high-confidence spatial focus attenuates changes of order.
            # Common positive temperature bounds the scale of spatial scores.
            # Preserve the original idle micro policy exactly.
            s = (s+.75*(1-energy))*(1-.97*energy*(gain[:, 2:3]-12.).sigmoid())
            point = point/(1+power)
        return Choice(m*p.macro+(1-m)*a, s*p.micro+(1-s)*b, point, p.gates)


class Narrator(Voice):
    def context(self, post):
        # Strong measured channels, small residual dependence on the full mixed state.
        x = torch.cat((post.h[:, :53], .025*post.h[:, 53:], .025*post.z), -1)
        return self.anchor(x).tanh()


class Duplex(Stream):
    def __init__(self):
        super().__init__()
        self.actor = CalibratedLaw()
        self.voice = Narrator()
        self.control = nn.Sequential(nn.Linear(64+64+48+5, 32), nn.SiLU(), nn.Linear(32, 5))

    def observe(self, d, old=None):
        x = d["field"][:, 0]
        drive = self.online.field(((x-self.online.center)*self.online.scale).clamp(-3, 3))
        h = torch.zeros_like(drive[:, :128]) if old is None else old
        return self.online.encode(self.online.step(h, drive, d["dt"][:, 0]), drive)

    def accumulate(self, raw, stats=None):
        # Merge only new packets. The FIR, sum, max and count suffice across any byte split.
        x = signal(raw)
        if stats is None:
            last = torch.zeros_like(x[:, :1])
            total = x.new_zeros((len(x), 192))
            peak = total-1.
            n = x.new_zeros((len(x), 1))
        else:
            last, total, peak, n = stats
        prev = torch.cat((last, x[:, :-1]), 1)
        ok = raw[:, :, :1] >= 0
        y = F.silu(self.sensory(torch.cat((x, prev), -1)))
        return (x[:, -1:], total+(y*ok).sum(1), torch.maximum(peak, y.masked_fill(~ok, -1).amax(1)),
                n+ok.sum(1))

    def integrate(self, state, stats, h=None, dt=1.6):
        _, total, peak, n = stats
        u = self.hear(peak+.35*(total/n.clamp_min(1)))+.05*state.drive
        h = self.online.step(.10*state.h if h is None else h, u, dt)
        return self.online.encode(h, u)

    def intent(self, state, stats):
        heard = self.integrate(state, stats)
        return 3.5*heard.z.tanh()*(stats[3] > 0)

    def listen(self, state, raw):
        return self.intent(state, self.accumulate(raw))

    def commit(self, state, act, slow, field):
        a = self.action(act)
        u = .22*state.drive + 5*self.write(a) + .035*self.focus(slow)
        h = self.online.step(state.h, u, 1.45)
        # Continuous efference, VP and selected point geometry in the recurrent state.
        feedback = torch.cat((4*a, 3*field[:, 9:10], 3*field[:, 43:44],
                              3*act[:, 31:33], 3*((act[:, 35:36]-.4)*128).tanh()), 1)
        h = torch.cat((feedback+.025*h[:, :53], h[:, 53:]), 1)
        return self.online.encode(h, u)

    def decide(self, state, slow, prev, d, straight=False):
        p = self.actor(state.z, slow, self.action(prev), d)
        ix, act = greedy(p, d, straight)
        post = self.commit(state, act, slow, d["field"][:, 0])
        return Loop(post.h, slow, act), p, ix, post, self.value(state.z).squeeze(1)

    def tick(self, d, memory=None, raw=None, straight=False):
        state = self.observe(d, None if memory is None else memory.h)
        prev = d["previous"] if memory is None else memory.prev
        slow = torch.zeros_like(state.z) if memory is None else memory.slow*(-d["dt"][:, 0]/24).exp()
        if raw is not None:
            slow = torch.where((raw[..., 0] >= 0).any(1, keepdim=True), self.listen(state, raw), slow)
        return self.decide(state, slow, prev, d, straight)

    def turn(self, post, preview, action, flags):
        # Facts on the wire: observation ready, decoder busy, arrival, open input, end of turn.
        return self.control(torch.cat((.1*post.z.tanh(), .1*preview.tanh(),
                                       self.action(action), 3*flags), 1))


def read_duplex(path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob["format"] != "MJA4" or blob["faction"] != 0:
        raise ValueError("需要苏军第四版参数")
    net = Duplex()
    net.load_state_dict(blob["weights"])
    return net.eval()
