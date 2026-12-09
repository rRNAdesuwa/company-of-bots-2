"""Strict free-model decisions to existing typed transport. No strategy fallback."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import types

from .controlled_resources import validate_binding, require

TOOLS = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain/src/promoter_coh2")
OPCODES = (3, 38, 39, 42, 43, 44, 47, 54, 79)
UNSUPPORTED = {5: "queue_index has no learned head", 46: "queue_index has no learned head"}
ARGUMENTS = {3: "production", 15: "upgrade", 45: "upgrade", 89: "upgrade", 79: "build",
             13: "ability", 48: "ability", 86: "ability"}
TARGET_NAMES = ("none", "position", "entity", "squad")
MOVEMENT = ("move", "reverse", "move_facing", "reverse_facing")
_PROTOCOL = None


def protocol():
    global _PROTOCOL
    if _PROTOCOL is None:
        pins = json.loads((Path(__file__).parent / "TOOL_SOURCE_PINS.json").read_text())
        originals = {}
        for name in ("canonical_actions.py", "policy_action_decoder.py"):
            raw = (TOOLS / name).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == pins[name], "typed protocol source changed: " + name)
            originals[name] = raw
        canonical_name = "_trial_frozen_canonical_actions"
        spec = importlib.util.spec_from_file_location(canonical_name, TOOLS / "canonical_actions.py")
        canonical = importlib.util.module_from_spec(spec)
        sys.modules[canonical_name] = canonical
        exec(compile(originals["canonical_actions.py"], str(TOOLS / "canonical_actions.py"), "exec"), canonical.__dict__)
        # Decoder imports full_action_encoding only for DIRECTION_BINS. Preserve
        # all decoder function AST and avoid importing its NumPy feature encoder.
        tree = ast.parse(originals["policy_action_decoder.py"])
        removed = [node.module for node in tree.body if isinstance(node, ast.ImportFrom)]
        require(removed == ["canonical_actions", "full_action_encoding"], "decoder import boundary changed")
        tree.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom)]
        decoder = types.ModuleType("_trial_frozen_policy_decoder")
        decoder.__dict__.update(CanonicalAction=canonical.CanonicalAction, ROUTES=canonical.ROUTES, DIRECTION_BINS=32)
        exec(compile(tree, str(TOOLS / "policy_action_decoder.py"), "exec"), decoder.__dict__)
        _PROTOCOL = canonical, decoder
    return _PROTOCOL


def verify_roles(players, model_id=None):
    active = [player for player in players if player.get("embedded_observer_sanitized") is not True]
    require(len(active) == 2 and len({p.get("player_id") for p in active}) == 2, "exact two-player roster required")
    candidates = [p for p in active if p.get("race") == "soviet" and p.get("ai_enabled") is False
                  and (p.get("human") is True or p.get("ai_is_ai_player") is True)]
    require(len(candidates) == 1, "unique AI-disabled Soviet model owner required")
    own = candidates[0]
    require(type(own.get("player_id")) is int and own["player_id"] > 0
            and (model_id is None or own["player_id"] == model_id), "model player changed")
    enemy = next(p for p in active if p["player_id"] != own["player_id"])
    require(enemy.get("human") is False and enemy.get("ai_is_ai_player") is True
            and enemy.get("ai_enabled") is True and enemy.get("difficulty_applied") is True
            and enemy.get("ai_difficulty") == 0, "enemy native easy AI not proven")
    require(own.get("team_zero_based") in (0, 1) and enemy.get("team_zero_based") in (0, 1)
            and own["team_zero_based"] != enemy["team_zero_based"] and type(own.get("index")) is int,
            "model/enemy engine teams or player index invalid")
    return {"model_player_id": own["player_id"], "model_player_index": own["index"],
            "model_team": own["team_zero_based"] + 1, "enemy_player_id": enemy["player_id"],
            "enemy_team": enemy["team_zero_based"] + 1}


def normalize_blueprint_paths(paths):
    """Preserve symbol/PBGID; BP_Get*Blueprint takes an authenticated shortname.

    A full RGD's leading type must match its symbol namespace. Ambiguous names
    are removed from execution eligibility; an unrelated collision does not
    reject every basic action. A pre-normalized catalogue shortname is accepted
    only within the symbol's already typed namespace. No PBGID is inferred.
    """
    typed = {"sbps", "ebps", "upgrade", "abilities"}
    candidates, origins = {}, {}
    for symbol, original in paths.items():
        require(isinstance(symbol, str) and isinstance(original, str), "blueprint catalogue type invalid")
        kind, separator, identity = symbol.partition(":")
        if kind not in typed:
            continue
        require(separator and identity, "blueprint symbol identity missing")
        path = original.replace("\\", "/")
        parts = path.split("/")
        if "/" in path or path.lower().endswith(".rgd"):
            if (len(parts) < 2 or parts[0] != kind
                    or any(part in ("", ".", "..") for part in parts)
                    or not parts[-1].lower().endswith(".rgd")):
                continue
            shortname = parts[-1][:-4]
            origin = path.casefold()
        else:
            shortname, origin = path, "shortname:" + path.casefold()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", shortname):
            continue
        key = kind, shortname.casefold()
        candidates[symbol] = (key, shortname)
        origins.setdefault(key, set()).add(origin)
    return {symbol: name for symbol, (key, name) in candidates.items() if len(origins[key]) == 1}


def context_for(row, roles, blueprint_paths):
    canonical, _ = protocol()
    owner = roles["model_player_id"]
    validate_binding(row.get("own_auxiliary"), owner)
    require(row.get("game_state") == 0 and row.get("visibility", {}).get("usable") is True
            and row["visibility"].get("observer_player_id") == owner, "incomplete exact FOW frame")
    sample, completed = row.get("world_ticks"), row.get("sample_completed_world_ticks")
    require(type(sample) is int and type(completed) is int and sample <= completed, "frame completion missing")
    aux = row["own_auxiliary"]
    entities = row.get("entities", [])
    require(len({e["id"] for e in entities}) == len(entities), "duplicate entities")
    own_entities = {e["id"] for e in entities if e.get("owner_id") == owner}
    visible = set(aux["visible_entity_ids"])
    require(all(e.get("owner_id") == owner or (e["id"] in visible and e.get("visible") is True)
                for e in entities), "unfiltered hidden entity present")
    return canonical.ActionContext(roles["model_player_index"], owner,
        frozenset(s["id"] for s in aux["squads"]), frozenset(own_entities),
        frozenset(s["id"] for s in aux["visible_squads"]), frozenset(e["id"] for e in entities if e["id"] in visible),
        normalize_blueprint_paths(blueprint_paths))


def bind_prediction(prediction, frame, row, roles, vocabularies, blueprint_paths):
    canonical, decoder = protocol()
    context = context_for(row, roles, blueprint_paths)
    opcode = prediction["opcode"]
    if opcode == 79:
        from .technology_v4 import observation,SYMBOLS
        d=observation(row,roles['model_player_id'])
        actor_key=frame['keys'][prediction['actor']]
        proposal=next((p for p in d['proposals'] if actor_key==('squad',p['actor_id']) or actor_key==['squad',p['actor_id']]),None)
        require(proposal is not None,'construction lacks native legal proposal')
        require(prediction['position']==proposal['position'] and prediction['direction']==0 and prediction['queue']==0 and prediction['target_kind']==1,'construction candidate parameters changed')
        require(vocabularies['build'][SYMBOLS[proposal['blueprint']]]==prediction['build'],'construction blueprint changed')
    require(type(opcode) is int and opcode in OPCODES, "unregistered predicted opcode")
    require(opcode not in UNSUPPORTED, UNSUPPORTED.get(opcode, "unsupported operation"))
    keys, present, types_ = frame["keys"], frame["present"], frame["actor_types"]
    require(len(present) == len(types_) and len(keys) <= len(present) and len(keys) == len(set(map(tuple, keys))),
            "candidate frame changed")
    actor_kind = decoder.actor_kind_for_opcode(opcode)
    actor = prediction["actor"]
    require(type(actor) is int, "actor index not integer")
    if actor_kind == "player":
        require(actor == len(present), "player sentinel not selected")
        actor_id = context.player_id
    else:
        require(0 <= actor < len(keys) and bool(present[actor])
                and types_[actor] == {"entity": 1, "squad": 2}[actor_kind]
                and keys[actor][0] == actor_kind, "masked/foreign/wrong-type actor prediction")
        actor_id = int(keys[actor][1])
    target_choice = prediction["target_kind"]
    require(type(target_choice) is int and 0 <= target_choice < len(TARGET_NAMES), "target kind invalid")
    target_kind = TARGET_NAMES[target_choice]
    require(target_kind in decoder.target_options(opcode), "target variant invalid for opcode")
    target_id, position = None, None
    if target_kind in ("entity", "squad"):
        target = prediction["target"]
        require(type(target) is int and 0 <= target < len(keys) and bool(present[target])
                and keys[target][0] == target_kind, "masked/wrong-type target prediction")
        target_id = int(keys[target][1])
    elif target_kind == "position":
        pos = prediction["position"]
        require(len(pos) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in pos), "position prediction invalid")
        # bc_v1.predict.cpu_decisions already converts normalized x,z by *256.
        # This interface receives WORLD x,z. Y=0 is retained transport convention
        # rather than a learned terrain-height component. Never scale twice.
        position = (float(pos[0]), 0.0, float(pos[1]))
    argument = None
    if opcode in ARGUMENTS:
        head = ARGUMENTS[opcode]
        index = prediction[head]
        reverse = {value: name for name, value in vocabularies[head].items()}
        require(len(reverse) == len(vocabularies[head]) and type(index) is int and index in reverse, "argument index unknown")
        argument = reverse[index]
        require(argument in context.blueprint_paths, "argument blueprint shortname absent, ambiguous or wrong-type")
    variant, direction = "move", None
    if opcode == 38:
        index = prediction["movement_variant"]
        require(type(index) is int and 0 <= index < 4, "movement variant invalid")
        variant = MOVEMENT[index]
    direction_needed = opcode == 79 or (opcode == 38 and variant in ("move_facing", "reverse_facing"))
    if direction_needed:
        direction = prediction["direction"]
    queue = prediction["queue"]
    require(type(queue) is int and queue in (0, 1), "queue prediction invalid")
    # These native routes do not accept a queue modifier. Their unsupervised
    # queue head is irrelevant, rather than a fabricated queue decision.
    queue_not_applicable = opcode in (3, 11, 15, 39, 44, 45, 89, 86)
    effective_queue = False if queue_not_applicable else bool(queue)
    action = decoder.decode_policy_action(opcode=opcode, player_id=context.player_id, actor_kind=actor_kind,
        actor_id=actor_id, target_kind=target_kind, target_id=target_id, position=position,
        blueprint_symbol=argument, direction_bin=direction, queued=effective_queue, count=1, movement_variant=variant)
    command, fields = canonical.compile_action(action, context)
    return action, context, {"opcode": opcode, "transport": command, "fields": fields,
        "wire_parameter_policy": "9_op_actor_with_explicit_engine_legal_technology_curriculum; reinforcement_count_fixed_single; no_cancel_queue_index; no_flags_value_completion",
        "construction_builder_policy": "single_predicted_actor; multi_builder_group_not_executed",
        "queue_head_applicable": not queue_not_applicable,
        "gradient_eligible": False, "effect_verified": False}


def submit(channel, action, context, *, timeout=3.0):
    canonical, _ = protocol()
    # Original route checks execute before the transport. ACK is recorded only;
    # it never increments a verified-effect or model-win counter.
    return canonical.execute_action(channel, action, context, timeout=timeout)
