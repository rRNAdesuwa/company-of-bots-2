"""Pure parser for the trial's AI-disabled Soviet owner; legacy v4 is unchanged."""
from __future__ import annotations

import hashlib
import json
import math

SCHEMA = "controlled_soviet_resource_auxiliary_v5"
PRODUCER = "controlled_soviet_resource_owner_v5"
MODE = "trial_model_controlled"
INFORMATION_SCHEMA = "controlled_player_information_v1"
INFORMATION_LIMIT = 1024 * 1024
ACK_LIMIT = 5 * 1024 * 1024
NAMES = ("manpower", "munition", "fuel")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def integer(value, name, *, positive=True):
    require(isinstance(value, str) and value.isdecimal(), name + " invalid integer")
    result = int(value)
    require(result > 0 if positive else result >= 0, name + " out of range")
    return result


def number(value, name, *, nonnegative=False):
    result = float(value)
    require(math.isfinite(result) and (not nonnegative or result >= 0), name + " nonfinite/negative")
    return result


def bit(value, name):
    require(value in ("0", "1"), name + " unknown flag")
    return value == "1"


def parse_fields(message):
    require(isinstance(message, str) and len(message.encode("utf-8")) <= ACK_LIMIT, "ACK exceeds bound")
    result = {}
    for item in message.split(";"):
        if not item:
            continue
        require("=" in item, "malformed ACK item")
        key, value = item.split("=", 1)
        require(key and key not in result, "duplicate/missing ACK key")
        result[key] = value
    return result


def unique_json(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate information JSON key")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError("nonfinite information JSON " + value)


def parse_information(fields, owner, clock):
    require(fields.get("aux_information_schema") == INFORMATION_SCHEMA, "information schema missing")
    encoded = fields.get("aux_information_hex")
    require(isinstance(encoded, str) and 0 < len(encoded) <= INFORMATION_LIMIT * 2
            and len(encoded) % 2 == 0, "information hex size invalid")
    raw = bytes.fromhex(encoded)
    require(len(raw) <= INFORMATION_LIMIT, "information exceeds bound")
    result = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_json, parse_constant=reject_constant)
    require(isinstance(result, dict) and result.get("schema") == INFORMATION_SCHEMA
            and type(result.get("player_id")) is int and result["player_id"] == owner
            and type(result.get("game_time")) in (int, float) and result["game_time"] == clock,
            "information owner/clock mismatch")
    # Finite recursive primitives; unavailable domain values remain null with
    # their original availability flags. No missing value is filled with zero.
    nodes = [result]
    visited = 0
    while nodes:
        value = nodes.pop(); visited += 1
        require(visited <= 100000, "information node bound")
        if isinstance(value, dict):
            nodes.extend(value.values())
        elif isinstance(value, list):
            nodes.extend(value)
        elif type(value) is float:
            require(math.isfinite(value), "nonfinite information value")
        else:
            require(value is None or type(value) in (bool, int, str), "unknown information type")
    return result, hashlib.sha256(raw).hexdigest()


def parse_auxiliary(message, *, owner, expected_token, ack_sequence, ack_status,
                    request_points_payload, command_path, ack_path):
    """Bind actual wire getters to the independently registered episode owner."""
    return _parse_auxiliary(message, owner=owner, expected_token=expected_token,
        ack_sequence=ack_sequence, ack_status=ack_status, request_points_payload=request_points_payload,
        command_path=command_path, ack_path=ack_path)


def _parse_auxiliary(message, *, owner, expected_token, ack_sequence, ack_status,
                     request_points_payload, command_path, ack_path, collection_context=None):
    """Shared wire decoding; an explicit collection context supplies its role contract."""
    schema, producer, mode = SCHEMA, PRODUCER, MODE
    if collection_context is not None:
        schema, producer, mode = collection_context.schema, collection_context.producer, collection_context.mode
    require(type(owner) is int and owner > 0 and isinstance(expected_token, str) and expected_token,
            "registered owner/token missing")
    require(type(ack_sequence) is int and ack_sequence > 0 and ack_status.casefold() in ("ok", "ready"),
            "request ACK not accepted")
    fields = parse_fields(message)
    for name in ("observer_id", "aux_observer_id", "aux_resource_player_id", "aux_resource_request_observer_id"):
        require(integer(fields[name], name) == owner, "resource getter/request owner mismatch")
    require(fields.get("aux_available") == "1" and fields.get("aux_resource_available") == "1",
            "resource callback unavailable")
    require(fields.get("aux_resource_producer_version") == producer
            and fields.get("aux_resource_owner_mode") == mode, "resource producer contract mismatch")
    require(fields.get("aux_resource_player_race") == "soviet", "model owner not Soviet")
    ai = bit(fields["aux_resource_player_is_ai"], "AI slot")
    human = bit(fields["aux_resource_player_is_human"], "human slot")
    enabled = bit(fields["aux_resource_player_ai_enabled"], "AI enabled")
    if collection_context is None:
        require(not enabled and (ai or human), "model owner has enabled native AI or unknown role")
    else:
        collection_context.validate_wire(fields, owner=owner, expected_token=expected_token,
            ack_sequence=ack_sequence, command_path=command_path, ack_path=ack_path,
            ai=ai, human=human, enabled=enabled)
    require(fields["aux_resource_callback_token"] == expected_token
            and integer(fields["aux_resource_callback_sequence"], "callback sequence") == ack_sequence,
            "callback token/sequence mismatch")
    clock = number(fields["aux_game_time"], "game clock", nonnegative=True)
    require(number(fields["aux_resource_callback_game_time"], "callback clock", nonnegative=True) == clock,
            "callback clock mismatch")
    required = {"aux_resource_balance_getter": "Player_GetResource",
                "aux_resource_income_getter": "Player_GetResourceRate",
                "aux_resource_clock_getter": "World_GetGameTime",
                "aux_resource_clock_units": "game_seconds",
                "aux_resource_income_units": "resource_per_game_second",
                "aux_resource_income_semantics": "engine_Player_GetResourceRate_not_independently_upkeep_adjusted",
                "aux_resource_income_units_source": "local_official_BIA_ScarFunctions_API_Player_GetResourceRate_per_second"}
    require(all(fields.get(key) == value for key, value in required.items()), "resource getter/units missing")
    stocks = {name: number(fields["aux_" + name], name, nonnegative=True) for name in NAMES}
    rates = {name: number(fields["aux_" + name + "_rate"], name + " rate") for name in NAMES}
    squads, seen, members_seen = [], set(), set()
    for raw in fields["aux_squads"].split("/"):
        if not raw:
            continue
        identity, member_text = raw.split(":", 1)
        sid = integer(identity, "squad")
        members = [integer(value, "member") for value in member_text.split(",") if value]
        require(sid not in seen and len(members) == len(set(members))
                and not members_seen.intersection(members), "conflicting own squad census")
        seen.add(sid); members_seen.update(members)
        squads.append({"id": sid, "entity_ids": members})
    require(len(squads) == integer(fields["aux_squad_count"], "squad count", positive=False), "own census count mismatch")
    if "aux_squad_motion" in fields:
        by_id, motion_seen = {entry["id"]: entry for entry in squads}, set()
        for text in fields["aux_squad_motion"].split("/"):
            if not text:
                continue
            parts = text.split(",")
            require(len(parts) == 10, "squad motion field count")
            sid = integer(parts[0], "motion squad")
            require(sid in by_id and sid not in motion_seen, "motion census identity")
            position = [number(v, "motion position") for v in parts[1:4]]
            flags = [bit(v, "motion flag") for v in parts[4:7]]
            destination = [number(v, "motion destination") for v in parts[7:10]]
            by_id[sid].update(position=position, has_destination=flags[1] if flags[0] else None,
                              destination=destination if all(flags) else None)
            motion_seen.add(sid)
        require(motion_seen == seen, "motion census incomplete")
    require(fields.get("aux_entity_visibility_verified") == "1", "exact FOW unavailable")
    visible = [integer(v, "visible entity") for v in fields["aux_visible_entities"].split(",") if v]
    require(len(visible) == len(set(visible)), "duplicate visible identities")
    visible_squads, seen_foreign, seen_members = [], set(), set()
    for text in fields["aux_visible_squads"].split("/"):
        if not text:
            continue
        sid, foreign_owner, member_text = text.split(":")
        sid, foreign_owner = integer(sid, "foreign squad"), integer(foreign_owner, "foreign owner")
        members = [integer(v, "foreign member") for v in member_text.split(",") if v]
        require(sid not in seen and sid not in seen_foreign and foreign_owner != owner and members
                and len(members) == len(set(members)) and set(members) <= set(visible)
                and not seen_members.intersection(members) and not members_seen.intersection(members),
                "invalid/hidden foreign squad membership")
        seen_foreign.add(sid); seen_members.update(members)
        visible_squads.append({"id": sid, "owner_id": foreign_owner, "visible_entity_ids": members})
    population = {"available": False, "used": None, "cap": None}
    if fields.get("aux_resource_population_available") == "1":
        population = {"available": True,
                      "used": number(fields["aux_resource_population_used"], "population", nonnegative=True),
                      "cap": number(fields["aux_resource_population_cap"], "population cap", nonnegative=True)}
    else:
        require(fields.get("aux_resource_population_available") == "0", "population availability unknown")
    information, information_sha = parse_information(fields, owner, clock)
    source = {"command": "GET_VISIBILITY", "request_target_id": owner,
              "request_observer_player_id": owner, "expected_session_token": expected_token,
              "ack_sequence": ack_sequence, "ack_status": ack_status.casefold(),
              "command_path": str(command_path), "ack_path": str(ack_path),
              "ack_message": message, "ack_message_sha256": hashlib.sha256(message.encode()).hexdigest(),
              "request_points_payload": request_points_payload,
              "request_points_sha256": hashlib.sha256(request_points_payload.encode()).hexdigest(),
              "raw_resource_fields": {key: value for key, value in fields.items()
                                      if key.startswith("aux_resource_") or key.startswith("aux_information_")
                                      or key in ("aux_available", "aux_observer_id", "aux_game_time")
                                      or key in {"aux_" + n for n in NAMES} or key in {"aux_" + n + "_rate" for n in NAMES}}}
    return {"schema": schema, "available": True, "observer_player_id": owner,
            "game_time": clock, "resources": stocks, "squads": squads,
            "entity_visibility_verified": True, "visible_entity_ids": visible, "visible_squads": visible_squads,
            "resource_player_id": owner, "resource_player_race": "soviet", "resource_player_is_ai": ai,
            "resource_player_is_human": human, "resource_player_ai_enabled": enabled,
            "resource_binding_verified": True, "resource_owner_mode": mode,
            "resource_producer_version": producer, "resource_income_rates": rates,
            "resource_income_units": required["aux_resource_income_units"],
            "resource_income_semantics": required["aux_resource_income_semantics"],
            "resource_callback_token": expected_token, "resource_callback_sequence": ack_sequence,
            "resource_callback_game_time": clock, "resource_clock_units": "game_seconds",
            "resource_runtime_units_calibrated": False, "resource_tick_mapping_proved": False,
            "resource_population": population, "resource_source": source,
            "player_information": information, "player_information_sha256": information_sha}


def validate_binding(auxiliary, observer):
    """Reparse retained ACK bytes, rather than trusting a declared proved flag."""
    require(isinstance(auxiliary, dict) and auxiliary.get("schema") == SCHEMA, "trial v5 schema required")
    source = auxiliary.get("resource_source") or {}
    require(source.get("command") == "GET_VISIBILITY" and source.get("request_target_id") == observer
            and source.get("request_observer_player_id") == observer, "resource request context mismatch")
    message, points = source["ack_message"], source["request_points_payload"]
    require(hashlib.sha256(message.encode()).hexdigest() == source.get("ack_message_sha256")
            and hashlib.sha256(points.encode()).hexdigest() == source.get("request_points_sha256"), "resource source hash mismatch")
    expected = parse_auxiliary(message, owner=observer, expected_token=source["expected_session_token"],
                               ack_sequence=source["ack_sequence"], ack_status=source["ack_status"],
                               request_points_payload=points, command_path=source["command_path"], ack_path=source["ack_path"])
    require(auxiliary == expected, "resource decoded fields differ from actual ACK")
