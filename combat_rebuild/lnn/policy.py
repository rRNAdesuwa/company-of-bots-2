"""Liquid time-constant policy for irregular RTS observations and typed decisions."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..actions import DECODER, OPS
from ..alignment import RELATION
from ..bindings import FrameReader
from .features import (CANDIDATE_NAMES, EXTRA_BP_BUCKETS, GLOBAL_NAMES, TICKS_PER_SECOND,
                       WORLD_SCALE, catalogue, project, read_observation)
from .corpus import SEED, digest


SCHEMA = "coh2_player_view_ltc_v1"
CATALOGUE_PATH = Path(__file__).resolve().parents[1] / "PUBLIC_ARMY_CATALOGUE.json"
ROUTES = ("none", "position", "entity", "squad", "point", "foreign_entity", "foreign_squad", "own_squad")
ENTITY, SQUAD, POINT, OWN, FOREIGN = [CANDIDATE_NAMES.index(k) for k in
                                      ("entity", "squad", "point", "own", "visible_foreign")]


def target_route(d):
    kind, op = d["target_kind"], d["opcode"]
    if op == 42:
        return "point"
    if op == 43 and kind in ("entity", "squad"):
        return "foreign_" + kind
    if op == 49 and kind == "squad":
        return "own_squad"
    return kind


class LiquidCell(nn.Module):
    """Two positive gated conductances, a passive leak and learned capacitance.

    C dh/dt = g_leak (E_leak - h) + g_plus (1 - h) + g_minus (-1 - h).
    Each semi-implicit substep reevaluates conductances from input and state.
    """
    def __init__(self, width):
        super().__init__()
        self.input_gates = nn.Linear(width, 2 * width)
        self.recurrent_gates = nn.Linear(width, 2 * width, bias=False)
        self.capacitance = nn.Parameter(torch.linspace(.5, 7., width))
        self.leak = nn.Parameter(torch.full((width,), -2.))
        self.leak_reversal = nn.Parameter(torch.zeros(width))
        nn.init.constant_(self.input_gates.bias, -1.4)

    def forward(self, drive, state, seconds):
        stimulus = self.input_gates(drive)
        capacitance = F.softplus(self.capacitance) + 1e-4
        leak = F.softplus(self.leak)
        rest = leak * torch.tanh(self.leak_reversal)
        dt = seconds[..., None] / 2
        for _ in range(2):
            pos, neg = F.softplus(stimulus + self.recurrent_gates(state)).chunk(2, dim=-1)
            state = (capacitance * state + dt * (rest + pos - neg)) / (capacitance + dt * (leak + pos + neg))
        return state


class LiquidPolicy(nn.Module):
    def __init__(self, templates, width=64):
        super().__init__()
        self.templates = list(templates)
        self.variants = [json.loads(s) for s in self.templates]
        self.opcodes = list(OPS)
        self.width = width
        army, paths = catalogue()
        n_bp = 1 + len(paths) + EXTRA_BP_BUCKETS
        registered = torch.zeros(n_bp, len(templates), dtype=torch.bool)
        for v, d in enumerate(self.variants):
            op, symbol = d["opcode"], d["argument_symbol"]
            if d["target_kind"] not in DECODER.target_options(op):
                raise ValueError("Template outside the typed command protocol")
            if symbol is None:
                registered[:, v] = True
            else:
                for p, i in paths.items():
                    registered[i, v] = army.permits(p, RELATION[op], symbol)
        self.register_buffer("registered", registered)
        self.register_buffer("variant_op", torch.tensor([self.opcodes.index(d["opcode"]) for d in self.variants]))
        self.register_buffer("variant_to_op", F.one_hot(self.variant_op, len(OPS)).float())
        self.register_buffer("variant_actor_col", torch.tensor([
            CANDIDATE_NAMES.index(DECODER.actor_kind_for_opcode(d["opcode"])) for d in self.variants]))
        self.register_buffer("variant_route", torch.tensor([ROUTES.index(target_route(d)) for d in self.variants]))
        self.blueprint = nn.Embedding(n_bp, 16, padding_idx=0)
        self.unit_encoder = nn.Sequential(nn.Linear(len(CANDIDATE_NAMES) + 16, width), nn.LayerNorm(width),
                                          nn.SiLU(), nn.Linear(width, width))
        self.drive = nn.Sequential(nn.Linear(len(GLOBAL_NAMES) + 3 * width, width), nn.LayerNorm(width), nn.SiLU())
        self.initial = nn.Linear(width, width)
        self.liquid = LiquidCell(width)
        self.actor_state = nn.Sequential(nn.Linear(2 * width, width), nn.LayerNorm(width), nn.SiLU())
        self.event = nn.Linear(width, 1)
        self.actor = nn.Linear(width, 1)
        self.opcode = nn.Linear(width, len(OPS))
        self.op_embedding = nn.Embedding(len(OPS), width)
        self.variant = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, len(templates)))
        self.variant_embedding = nn.Embedding(len(templates), width)
        self.goal = nn.Sequential(nn.Linear(2 * width, width), nn.LayerNorm(width), nn.SiLU())
        self.pointer = nn.Linear(width, width)
        self.distance_bias = nn.Linear(width, 3)
        self.displacement = nn.Linear(width, 3)
        self.direction = nn.Linear(width, 32)
        nn.init.zeros_(self.displacement.bias)

    def encode(self, global_x, units, bp, seconds, previous=None):
        # Input axes are (independent sequences, ordered observations, candidates, features).
        b, t, c = bp.shape
        u = units.flatten(0, 1)
        candidates = self.unit_encoder(torch.cat((u, self.blueprint(bp.flatten(0, 1))), -1))
        own, foreign = u[..., OWN].bool(), u[..., FOREIGN].bool()
        entity, squad, point = (u[..., i].bool() for i in (ENTITY, SQUAD, POINT))
        pooled = []
        for mask in (own, foreign, point):
            pooled.append((candidates * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1))
        drive = self.drive(torch.cat([global_x.flatten(0, 1), *pooled], -1)).reshape(b, t, -1)
        states = []
        for i in range(t):
            if previous is None:
                previous = self.initial(drive[:, i]).tanh()
            else:
                previous = self.liquid(drive[:, i], previous, seconds[:, i])
            states.append(previous)
        h = torch.stack(states, 1).flatten(0, 1)
        joint = self.actor_state(torch.cat((candidates, h[:, None].expand(-1, c, -1)), -1))
        real = entity | squad | point
        routes = torch.stack((real, real, entity, squad, point, foreign & entity,
                              foreign & squad, own & squad), -1)
        variant_ok = (self.registered[bp.flatten(0, 1)] & own[..., None] &
                      u.index_select(-1, self.variant_actor_col).bool() &
                      routes.any(1).index_select(-1, self.variant_route)[:, None])
        op_ok = (variant_ok.float() @ self.variant_to_op) > 0
        actor_logits = self.actor(joint).squeeze(-1).masked_fill(~op_ok.any(-1), -1e4)
        op_logits = self.opcode(joint).masked_fill(~op_ok, -1e4)
        return dict(event=self.event(h).squeeze(-1), actor=actor_logits, opcode=op_logits,
                    joint=joint, candidates=candidates, units=u, variant_ok=variant_ok,
                    routes=routes, last=previous)

    def variant_logits(self, x, frame, actor, op):
        joint = x["joint"][frame, actor]
        mask = x["variant_ok"][frame, actor] & (self.variant_op[None] == op[:, None])
        return self.variant(torch.cat((joint, self.op_embedding(op)), -1)).masked_fill(~mask, -1e4)

    def goal_features(self, x, frame, actor, variant):
        return self.goal(torch.cat((x["joint"][frame, actor], self.variant_embedding(variant)), -1))

    def position(self, x, frame, actor, goal):
        xz = x["units"][frame, actor, :2]
        origin = torch.stack((xz[:, 0], torch.zeros_like(xz[:, 0]), xz[:, 1]), -1)
        return origin + self.displacement(goal)

    def target_logits(self, x, frame, actor, variant, goal):
        units = x["units"][frame]
        delta = units[..., :2] - units[torch.arange(len(frame), device=frame.device), actor, :2][:, None]
        relative = torch.cat((delta, delta.square().sum(-1, keepdim=True)), -1)
        score = (self.pointer(goal)[:, None] * x["candidates"][frame]).sum(-1) / self.width ** .5
        score += (relative * self.distance_bias(goal)[:, None]).sum(-1) * units[..., 2]
        target_mask = x["routes"][frame, :, self.variant_route[variant]]
        return score.masked_fill(~target_mask, -1e4)

    @staticmethod
    def choices(x):
        # Marginalize over every own actor. No demonstrated actor is passed to this decoder.
        joint_prob = x["actor"].softmax(-1)[..., None] * x["opcode"].softmax(-1)
        op_prob = joint_prob.sum(1)
        op = op_prob.argmax(-1)
        frame = torch.arange(len(op), device=op.device)
        actor = joint_prob[frame, :, op].argmax(-1)
        return op_prob, op, actor


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    from .squad_policy import SQUAD_SCHEMA, SquadLiquidPolicy
    if (checkpoint["schema"] not in (SCHEMA, SQUAD_SCHEMA) or checkpoint["catalogue_sha256"] != digest(CATALOGUE_PATH)
            or checkpoint["global_features"] != GLOBAL_NAMES or checkpoint["candidate_features"] != CANDIDATE_NAMES):
        raise ValueError("LTC checkpoint and player-view feature contract differ")
    cls = SquadLiquidPolicy if checkpoint["schema"] == SQUAD_SCHEMA else LiquidPolicy
    model = cls(checkpoint["templates"], checkpoint["width"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


class ReplayPolicy:
    """Stateful inference. A new game key automatically starts a new history."""
    def __init__(self, model, temperature=0., seed=SEED):
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        self.model = model
        self.temperature = temperature
        self.generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
        self.game = self.tick = self.state = None

    def choose(self, logits):
        if self.temperature == 0:
            return logits.argmax(-1)
        # Masked protocol entries stay impossible when temperature changes.
        valid = logits > -1e4
        centered = (logits - logits.amax(-1, keepdim=True)) / self.temperature
        probs = centered.masked_fill(~valid, -torch.inf).softmax(-1)
        return torch.multinomial(probs, 1, generator=self.generator).squeeze(-1)

    def encode_frame(self, frame, game):
        tick = frame["completed_tick"]
        if self.game == game and tick < self.tick:
            raise ValueError("Game clock went backwards")
        previous = self.state if self.game == game else None
        seconds = 0. if previous is None else (tick - self.tick) / TICKS_PER_SECOND
        g, u, bp, keys = project(frame)
        device = next(self.model.parameters()).device
        def tensor(v):
            return torch.as_tensor(v, device=device)[None, None]
        x = self.model.encode(tensor(g), tensor(u), tensor(bp).long(), tensor(seconds), previous)
        self.game, self.tick, self.state = game, tick, x["last"]
        return x, keys

    @torch.inference_mode()
    def observe(self, frame, game):
        x, keys = self.encode_frame(frame, game)
        device, tick = x["last"].device, self.tick
        event = x["event"].sigmoid().item()
        if self.temperature:
            fire = torch.rand((), device=device, generator=self.generator).item() < event
        else:
            fire = event >= .5
        if not fire or not x["variant_ok"].any():
            return dict(completed_tick=tick, action_probability=event, decision=None)
        f = torch.zeros(1, device=device, dtype=torch.long)
        if self.temperature:
            actor = self.choose(x["actor"])
            op = self.choose(x["opcode"][f, actor])
        else:
            _, op, actor = self.model.choices(x)
        d = self.decode_actor(x, keys, f, actor, op)
        return dict(completed_tick=tick, action_probability=event, decision=d)

    def decode_actor(self, x, keys, f, actor, op, point_mask=None):
        v = self.choose(self.model.variant_logits(x, f, actor, op))
        d = dict(self.model.variants[v.item()])
        has_direction = d.pop("has_direction")
        goal = self.model.goal_features(x, f, actor, v)
        d.update(actor_id=keys[actor.item()][1], target_id=None, position=None)
        if d["target_kind"] in ("entity", "squad"):
            logits = self.model.target_logits(x, f, actor, v, goal)
            if point_mask is not None:
                logits = logits.masked_fill(~point_mask, -1e4)
            k = self.choose(logits).item()
            d["target_id"] = keys[k][1]
        elif d["target_kind"] == "position":
            d["position"] = (self.model.position(x, f, actor, goal)[0] * WORLD_SCALE).tolist()
        if has_direction:
            d["direction_bin"] = self.choose(self.model.direction(goal)).item()
        return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict typed decisions on prior player-view observations")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.,
                        help="0 for greedy decoding, 1 to sample the learned command distributions")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    reader = FrameReader(args.compact)
    index = [json.loads(line) for line in (args.compact / "INDEX.jsonl").read_bytes().splitlines()]
    if args.start < 0 or args.frames < 1 or args.start + args.frames > len(index):
        parser.error("Requested sequence must be inside the match")
    torch.set_num_threads(2)
    from .squad_policy import SquadLiquidPolicy, SquadReplayPolicy
    loaded = load_checkpoint(args.checkpoint)
    multi = isinstance(loaded,SquadLiquidPolicy)
    policy = (SquadReplayPolicy if multi else ReplayPolicy)(loaded,args.temperature,args.seed)
    for entry in index[args.start:args.start + args.frames]:
        frame, game = read_observation(reader, entry), str(args.compact.resolve())
        print(json.dumps(policy.observe_many(frame,game) if multi else policy.observe(frame,game)))
