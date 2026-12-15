"""Optional readout-only calibration. Same parameters and recurrent state as Unified."""
import torch

from model import Unified, State, signals, BYTE_DT
from train import language_loss
from data import select


class Anchored(Unified):
    """Hold the prompt's z while h evolves during an answer. No new network or weights."""
    def features(self, state, question, reply):
        prompt = self.online.listen(state, question)
        trace = self.online.listen(prompt, reply, trace=True)
        return torch.cat((trace.h, prompt.z[:, None].expand_as(trace.z)), -1)

    def teacher(self, state, question, reply):
        return self.readout(self.features(state, question, reply))

    @torch.no_grad()
    def generate(self, state, question, limit=48):
        prompt = self.online.listen(state, question)
        h = prompt.h
        live = torch.ones(len(h), dtype=torch.bool, device=h.device)
        shifts = 1 << torch.arange(8, device=h.device)
        result = []
        for _ in range(limit):
            logits = self.byte_logits(State(h, prompt.z, prompt.drive))
            live = live & (logits[:, 8] < 0)
            if not live.any():
                break
            byte = ((logits[:, :8] >= 0)*shifts).sum(-1)
            result.append(torch.where(live, byte, -1))
            sensor = self.online.sensory(signals(torch.stack(result, 1))[:, -1])
            h = self.online.step(h, prompt.drive+sensor, BYTE_DT)
        if not result:
            return [b""]*len(h)
        return [bytes(b for b in row if b >= 0)
                for row in torch.stack(result, 1).cpu().tolist()]


def calibrate(original, dataset, steps=900, seed=42):
    """Use only the same training pairs. Freeze absolutely everything except the readout."""
    net = Anchored().eval()
    net.load_state_dict(original.state_dict())
    net.requires_grad_(False)
    net.readout.requires_grad_(True)
    rng = torch.Generator().manual_seed(seed)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(dataset["mx"]), 128):
            d = select(dataset, slice(i, i+128))
            s = net.online.observe(d["field"][:, 0], d["dt"][:, 0])
            cmd, q = d["command"], d["question"]
            width = max(q.size(1), cmd.size(1))
            question = torch.where(d["ack"][:, None],
                                   torch.nn.functional.pad(cmd, (0, width-cmd.size(1)), value=-1),
                                   torch.nn.functional.pad(q, (0, width-q.size(1)), value=-1))
            chunks.append(net.features(s, question, d["reply"]))
    inputs = torch.cat(chunks)
    opt = torch.optim.AdamW(net.readout.parameters(), lr=.004, weight_decay=.001)
    for _ in range(steps):
        ids = torch.randint(len(inputs), (96,), generator=rng)
        loss = language_loss(net.readout(inputs[ids]), dataset["reply"][ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.readout.parameters(), 2., error_if_nonfinite=True)
        opt.step()
    for key, p in original.state_dict().items():
        if not key.startswith("readout."):
            assert torch.equal(p, net.state_dict()[key]), key
    return net
