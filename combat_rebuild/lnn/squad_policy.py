"""An LTC controller that can send concurrent orders and learn a squad's capture objective."""
import torch
from torch import nn

from ..actions import OPS
from .features import CANDIDATE_NAMES
from .policy import LiquidPolicy, ReplayPolicy


SQUAD_SCHEMA = "coh2_opening_multi_unit_ltc_v2"
MAX_ORDERS = 4
CAP = OPS.index(42)
POINT, NEUTRAL, OPPOSING = (CANDIDATE_NAMES.index(k) for k in ("point", "neutral", "opposing_team"))


class SquadLiquidPolicy(LiquidPolicy):
    def __init__(self, templates, width=64):
        super().__init__(templates, width)
        self.issue = nn.Linear(width, 1)
        self.objective = nn.Linear(width, 1)
        self.value = nn.Linear(width, 1)
        nn.init.constant_(self.issue.bias, -1.)
        nn.init.constant_(self.objective.bias, -2.)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def encode(self, *args, **kwargs):
        x = super().encode(*args, **kwargs)
        u = x["units"]
        x["available_points"] = u[...,POINT].bool() & (u[...,NEUTRAL].bool() | u[...,OPPOSING].bool())
        x["eligible"] = x["variant_ok"].any(-1)
        x["capture_actor"] = (x["opcode"][...,CAP] > -1e4) & x["available_points"].any(-1)[:,None]
        x["issue"] = self.issue(x["joint"]).squeeze(-1)
        x["objective"] = self.objective(x["joint"]).squeeze(-1)
        return x

    def greedy_orders(self, x):
        # Limit throughput using the original learned actor rank; this rank is fixed during PPO.
        chosen = x["eligible"] & (x["issue"] >= 0)
        return self.limit_orders(x, chosen)

    @staticmethod
    def limit_orders(x, chosen):
        k = min(MAX_ORDERS, chosen.shape[1])
        rank = x["actor"].masked_fill(~chosen,-torch.inf).topk(k, dim=-1).indices
        return chosen & torch.zeros_like(chosen).scatter_(1, rank, True)

    @staticmethod
    def ordinary_opcodes(logits):
        ordinary = logits.clone()
        ordinary[...,CAP] = -1e4
        return torch.where((ordinary > -1e4).any(-1,keepdim=True),ordinary,logits)


class SquadReplayPolicy(ReplayPolicy):
    @torch.inference_mode()
    def observe_many(self, frame, game):
        x, keys = self.encode_frame(frame, game)
        device = x["last"].device
        legal = x["eligible"]
        logits = x["issue"] / (self.temperature or 1.)
        probs = logits.sigmoid()
        if self.temperature:
            chosen = torch.rand(probs.shape,device=device,generator=self.generator) < probs
        else:
            chosen = logits >= 0
        chosen &= legal
        selected = self.model.limit_orders(x,chosen)
        eligible = legal[0]
        # Store only the features required to train the issue and value heads on this exact rollout.
        self.rollout = dict(actors=x["joint"][0,eligible].cpu().numpy().copy(),
                            selected=chosen[0,eligible].cpu().numpy().copy(),
                            state=x["last"][0].cpu().numpy().copy(),
                            old_logp=-torch.nn.functional.binary_cross_entropy_with_logits(
                                logits[0,eligible], chosen[0,eligible].float(), reduction="sum").item(),
                            value=self.model.value(x["last"]).item())
        f = torch.zeros(1, device=device, dtype=torch.long)
        results = []
        for i in selected[0].nonzero().flatten().tolist():
            actor = torch.tensor([i], device=device)
            score = x["objective"][0,i]
            strategy = False
            if x["capture_actor"][0,i]:
                if self.temperature:
                    strategy = torch.rand((),device=device,generator=self.generator) < (score/self.temperature).sigmoid()
                else:
                    strategy = score >= 0
            ordinary = self.model.ordinary_opcodes(x["opcode"][f,actor])
            op = torch.full_like(actor,CAP) if strategy else self.choose(ordinary)
            d = self.decode_actor(x,keys,f,actor,op,x["available_points"] if strategy else None)
            results.append(dict(completed_tick=self.tick, action_probability=probs[0,i].item(), decision=d))
        if not results:
            wait_probability = torch.nn.functional.logsigmoid(-logits[0,eligible]).sum().exp().item()
            results.append(dict(completed_tick=self.tick, action_probability=1-wait_probability, decision=None))
        return results
