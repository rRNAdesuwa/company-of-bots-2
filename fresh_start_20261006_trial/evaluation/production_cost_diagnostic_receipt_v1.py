"""Undeployed host decoder for the cost-shape callback candidate.

This decoder authenticates neither a game process nor native API semantics.
The caller must first authenticate the original callback, native lifetime,
OWN roles, source manifest and frame stamps. The receipt preserves diagnostic
bytes and external bindings; it never returns a production availability mask.
ResourceAmount fields remain uninterpreted, including apparently named costs.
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


def decode_cost_shape(ack_bytes, *, ack_sha256, source_sha256, owner, token,
                      request_sequence, sample_tick, completed_tick, action_tick,
                      blueprints, native_pid, native_create_time):
    require(type(ack_bytes) is bytes and 0 < len(ack_bytes) <= MAX_ACK_BYTES,
            "bounded original ACK bytes required")
    require(sha(ack_bytes) == digest(ack_sha256), "original ACK SHA mismatch")
    digest(source_sha256)
    require(owner == 1003 and type(owner) is int and positive_int(request_sequence), "OWN request identity")
    require(type(token) is str and 0 < len(token) <= 256 and not any(c in token for c in ";|\r\n"), "episode token")
    require(all(positive_int(x) for x in (sample_tick, completed_tick, action_tick)) and
            sample_tick <= completed_tick < action_tick, "external past-frame stamps")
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
    require(amount(payload.get("game_time")), "game clock unknown")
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
    return dict(schema="production_cost_diagnostic_receipt_v1", diagnostic_only=True,
                availability_proven=False, native_authentication_verified_by_codec=False,
                native_pid=native_pid, native_create_time=native_create_time,
                owner=owner, token=token, request_sequence=request_sequence,
                sample_tick=sample_tick, completed_tick=completed_tick, action_tick=action_tick,
                external_frame_binding_requires_authenticated_caller=True,
                source_sha256=source_sha256, ack_sha256=ack_sha256,
                original_shape_hex=encoded, shape_sha256=sha(raw), payload=payload,
                production_mask="UNAVAILABLE_DIAGNOSTIC_ONLY",
                runtime_cost_resource_component_semantics="UNKNOWN")
