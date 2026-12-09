"""Undeployed host decoder for a read-only diagnostic callback, with no action.

This decoder authenticates neither a game process nor native API semantics.
The caller must first authenticate the original callback, native lifetime,
OWN roles, source manifest and frame stamps. The receipt preserves diagnostic
bytes and external bindings; it never returns a production availability mask.
ResourceAmount fields remain uninterpreted, including apparently named costs.
Observed query start/completion ticks do not establish a past-information
binding for a policy action. No future action tick is invented.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

MAX_ACK_BYTES = 5 * 1024 * 1024
MAX_SHAPE_BYTES = 65536
SCHEMA = "owned_production_cost_shape_probe_v1"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "external SHA required")
    return value


def positive_int(value):
    return type(value) is int and value > 0


def amount(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def unique_pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON field")
        result[key] = value
    return result


def decode_cost_callback(ack_bytes, *, ack_sha256, source_sha256, owner, token,
                      request_sequence, query_started_tick, query_completed_tick,
                      blueprints, native_pid, native_create_time,
                      query_started_game_time, query_completed_game_time):
    require(type(ack_bytes) is bytes and 0 < len(ack_bytes) <= MAX_ACK_BYTES,
            "bounded original ACK bytes required")
    require(sha(ack_bytes) == digest(ack_sha256), "original ACK SHA mismatch")
    digest(source_sha256)
    require(owner == 1003 and type(owner) is int and positive_int(request_sequence), "OWN request identity")
    require(type(token) is str and 0 < len(token) <= 256 and not any(c in token for c in ";|\r\n"), "episode token")
    require(all(positive_int(x) for x in (query_started_tick, query_completed_tick)) and
            query_started_tick <= query_completed_tick, "external observed query-frame stamps")
    require(positive_int(native_pid) and amount(native_create_time) and native_create_time > 0,
            "external native lifetime")
    require(type(blueprints) is list and 1 <= len(blueprints) <= 8 and
            all(type(bp) is str and re.fullmatch(r"[a-z0-9_]{1,128}", bp) for bp in blueprints) and
            len(set(blueprints)) == len(blueprints), "external blueprint order")
    fields = {}
    for item in ack_bytes.decode("utf-8").split(";"):
        if not item:
            continue
        require("=" in item, "malformed ACK field")
        key, value = item.split("=", 1)
        require(key and key not in fields, "duplicate ACK field")
        fields[key] = value
    require(fields.get("aux_resource_available") == "1" and
            fields.get("aux_observer_id") == str(owner), "base OWN resource callback unavailable")
    require(all(fields.get(name) == str(owner) for name in
                ("observer_id", "aux_resource_player_id", "aux_resource_request_observer_id")),
            "base resource getter/request owner mismatch")
    require(fields.get("aux_available") == "1" and
            fields.get("aux_resource_owner_mode") == "trial_model_controlled" and
            fields.get("aux_resource_producer_version") == "controlled_soviet_resource_owner_v5" and
            fields.get("aux_resource_player_race") == "soviet" and
            fields.get("aux_resource_player_is_ai") == "0" and
            fields.get("aux_resource_player_ai_enabled") == "0" and
            fields.get("aux_resource_player_is_human") == "1" and
            fields.get("aux_resource_callback_token") == token and
            fields.get("aux_resource_callback_sequence") == str(request_sequence),
            "base controlled OWN role/episode/source mismatch")
    require(fields.get("production_cost_shape_schema") == SCHEMA, "cost-shape schema missing")
    encoded = fields.get("production_cost_shape_hex", "")
    require(0 < len(encoded) <= 2 * MAX_SHAPE_BYTES and len(encoded) % 2 == 0 and
            re.fullmatch(r"[0-9a-f]+", encoded), "bounded canonical payload hex")
    raw = bytes.fromhex(encoded)
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_pairs,
                         parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    require(type(payload) is dict and payload.get("schema") == SCHEMA and
            payload.get("diagnostic_only") is True and payload.get("availability_proven") is False,
            "diagnostic-only payload required")
    require(type(payload.get("owner")) is int and payload["owner"] == owner and
            payload.get("token") == token and payload.get("source_sha256") == source_sha256 and
            type(payload.get("completed_sequence")) is int and payload["completed_sequence"] == request_sequence,
            "callback source/episode/request mismatch")
    require(all(amount(x) for x in (query_started_game_time, query_completed_game_time)),
            "authenticated observed query clocks required")
    require(fields.get("aux_resource_clock_getter") == "World_GetGameTime" and
            fields.get("aux_resource_clock_units") == "game_seconds", "base native clock provenance")
    try:
        aux_clock = float(fields["aux_game_time"])
        base_clock = float(fields["aux_resource_callback_game_time"])
    except (KeyError, ValueError):
        raise ValueError("base callback clock missing or invalid")
    cost_clock = payload.get("game_time")
    require(amount(aux_clock) and amount(base_clock) and amount(cost_clock) and
            aux_clock == base_clock and
            query_started_game_time <= base_clock <= cost_clock <= query_completed_game_time,
            "base/cost callback clocks outside authenticated observed query")

    resources, population = payload.get("resources"), payload.get("population")
    require(type(resources) is dict and set(resources) == {"manpower", "munition", "fuel"} and
            all(amount(x) for x in resources.values()), "OWN resource amounts unknown")
    require(type(population) is dict and set(population) == {"used", "cap"} and
            all(amount(x) for x in population.values()), "OWN population unknown")
    items = payload.get("items")
    require(type(items) is list and len(items) == len(blueprints) and
            all(type(item) is dict for item in items), "cost item count")
    require([item.get("blueprint") for item in items] == blueprints, "blueprint order changed")
    for item in items:
        require(type(item.get("exists")) is bool and type(item.get("cost_getter_ok")) is bool and
                item.get("production_available") is False and item.get("availability_semantics") == "UNKNOWN",
                "item must not enable production")
        cost = item.get("cost_shape")
        if item["cost_getter_ok"]:
            require(item["exists"] and item.get("resolved_blueprint") == item["blueprint"] and
                    type(cost) is dict and cost.get("component_semantics") == "UNKNOWN" and
                    type(cost.get("fields")) is list and len(cost["fields"]) <= 32 and
                    cost.get("return_type") in {"nil", "number", "string", "boolean", "table", "userdata", "function", "thread"},
                    "uninterpreted getter shape required")
            require(cost["return_type"] == "table" or cost["fields"] == [], "non-table cost must not be indexed")
        else:
            require(cost is None, "failed getter cannot provide cost")
    return dict(schema="production_cost_diagnostic_receipt_v3", diagnostic_only=True,
                availability_proven=False, native_authentication_verified_by_codec=False,
                native_pid=native_pid, native_create_time=native_create_time,
                owner=owner, token=token, request_sequence=request_sequence,
                query_started_tick=query_started_tick, query_completed_tick=query_completed_tick,
                action_tick=None, decision_past_frame_binding="UNKNOWN_DIAGNOSTIC_NO_ACTION",
                external_frame_binding_requires_authenticated_caller=True,
                source_sha256=source_sha256, ack_sha256=ack_sha256,
                original_ack_message_hex=ack_bytes.hex(), callback_game_time=base_clock,
                cost_query_game_time=cost_clock, query_started_game_time=query_started_game_time,
                query_completed_game_time=query_completed_game_time,
                original_shape_hex=encoded, shape_sha256=sha(raw), payload=payload,
                production_mask="UNAVAILABLE_DIAGNOSTIC_ONLY",
                runtime_cost_resource_component_semantics="UNKNOWN")


def decode_original_ack_file(raw, *, original_ack_file_sha256, request_sequence,
                             **bindings):
    """Preserve the exact envelope and slice its message without reconstruction.

    Single-line UTF-8 ACK format is sequence|status|message. A final LF or CRLF
    is retained in the file digest. A foreign sequence, rejected status or a
    multi-line/multiple acknowledgement file is never accepted as success.
    OS file/process/source authentication still belongs to the caller.
    """
    require(type(raw) is bytes and 0 < len(raw) <= MAX_ACK_BYTES, "bounded original ACK file")
    require(sha(raw) == digest(original_ack_file_sha256), "original ACK file SHA mismatch")
    line = raw[:-2] if raw.endswith(b"\r\n") else raw[:-1] if raw.endswith(b"\n") else raw
    if line.startswith(b"\xef\xbb\xbf"):
        line = line[3:]
    require(b"\r" not in line and b"\n" not in line, "single original ACK required")
    fields = line.split(b"|", 2)
    require(len(fields) == 3 and positive_int(request_sequence) and
            fields[0] == str(request_sequence).encode("ascii") and
            fields[1] == b"ok", "original ACK sequence/status mismatch")
    message = fields[2]
    result = decode_cost_callback(message, ack_sha256=sha(message),
                                  request_sequence=request_sequence, **bindings)
    result.update(original_ack_file_sha256=original_ack_file_sha256,
                  original_ack_file_hex=raw.hex(), original_ack_file_bytes=len(raw),
                  original_ack_sequence=request_sequence, original_ack_status="ok",
                  ack_message_is_original_byte_slice=True)
    return result
