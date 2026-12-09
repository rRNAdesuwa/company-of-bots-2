"""SOURCE_ONLY decoder for the unhooked OWN queue census v2 payload.

This accepts payload bytes, not an authenticated ACK. The future private runner
must validate the original ACK envelope, roles, source pins and native lifetime.
No launching, file access, production mask, command or causal inference occurs.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

MAX_BYTES = 262144
MAX_DEPTH = 8
SCHEMA = "owned_production_queue_census_v2"
FIELDS = {
    "schema", "diagnostic_only", "atomic_snapshot", "availability_proven",
    "producer_spawn_causation", "new_id_is_birth_proof", "absence_is_loss_proof",
    "owner", "token", "completed_sequence", "source_sha256",
    "sample_start_game_seconds", "sample_complete_game_seconds",
    "entity_count", "squad_count", "producers", "own_squads",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def bounded_json(raw):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES, "bounded payload bytes")
    # Reject nesting before json.loads allocates or recurses. Brackets in strings
    # and escaped quotes are not structural tokens. The JSON parser checks syntax.
    depth = 0
    quoted = escaped = False
    for byte in raw:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            depth += 1
            require(depth <= MAX_DEPTH, "payload JSON depth")
        elif byte in (93, 125):
            depth -= 1
            require(depth >= 0, "payload JSON nesting")
    require(depth == 0 and not quoted, "payload JSON incomplete")

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON field")
            result[key] = value
        return result

    def constant(_):
        raise ValueError("nonfinite JSON constant")

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                          parse_constant=constant)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("invalid bounded UTF-8 JSON") from exc


def integer(value, maximum, minimum=0):
    return type(value) is int and minimum <= value <= maximum


def text(value):
    if type(value) is not str:
        return False
    try:
        return 1 <= len(value.encode("utf-8")) <= 256
    except UnicodeError:
        return False


def digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def clock(value):
    if type(value) not in (int, float) or value < 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def decode_owned_queue_payload(raw, *, payload_sha256, owner, token,
                               source_sha256, request_sequence):
    """Validate the candidate schema against externally supplied request values.

    Matching these values proves consistency only. A caller must authenticate
    those values and the ACK/source/role/lifetime before using this as evidence.
    The serialized queue index convention still requires actual native testing.
    """
    require(digest(payload_sha256) and digest(source_sha256), "expected SHA format")
    require(integer(owner, 1003, 1003) and integer(request_sequence, 2147483647, 1),
            "expected OWN request")
    require(text(token) and not any(c in token for c in ";|\r\n"), "expected episode token")
    payload = bounded_json(raw)
    require(hashlib.sha256(raw).hexdigest() == payload_sha256, "payload SHA mismatch")
    require(type(payload) is dict and set(payload) == FIELDS, "exact census schema fields")
    require(payload["schema"] == SCHEMA and payload["diagnostic_only"] is True and
            payload["atomic_snapshot"] is False and payload["availability_proven"] is False and
            payload["producer_spawn_causation"] == "UNKNOWN" and
            payload["new_id_is_birth_proof"] is False and payload["absence_is_loss_proof"] is False,
            "diagnostic interval with unknown causation required")
    require(type(payload["owner"]) is int and payload["owner"] == owner and
            payload["token"] == token and payload["source_sha256"] == source_sha256 and
            type(payload["completed_sequence"]) is int and
            payload["completed_sequence"] == request_sequence, "payload request binding")
    require(clock(payload["sample_start_game_seconds"]) and
            clock(payload["sample_complete_game_seconds"]) and
            payload["sample_start_game_seconds"] <= payload["sample_complete_game_seconds"],
            "monotonic native sample interval")
    require(integer(payload["entity_count"], 256) and integer(payload["squad_count"], 512),
            "OWN census count bounds")
    producers, squads = payload["producers"], payload["own_squads"]
    require(type(producers) is list and len(producers) <= payload["entity_count"] and
            type(squads) is list and len(squads) == payload["squad_count"], "census list counts")
    entity_ids, squad_ids = set(), set()
    total_queue = 0
    for producer in producers:
        require(type(producer) is dict and set(producer) == {
            "entity_id", "blueprint_short_name", "queue_size", "items"}, "producer fields")
        entity_id = producer["entity_id"]
        require(integer(entity_id, 4294967295, 1) and entity_id not in entity_ids and
                text(producer["blueprint_short_name"]), "unique producer native identity")
        entity_ids.add(entity_id)
        size, items = producer["queue_size"], producer["items"]
        require(integer(size, 64) and type(items) is list and len(items) == size, "queue count")
        total_queue += size
        require(total_queue <= 512, "total queue bound")
        for index, item in enumerate(items):
            require(type(item) is dict and set(item) == {
                "index", "type_name", "is_spawn", "blueprint_short_name"}, "queue item fields")
            require(type(item["index"]) is int and item["index"] == index and
                    type(item["is_spawn"]) is bool and text(item["type_name"]) and
                    text(item["blueprint_short_name"]), "candidate index and raw enum/BP fields")
    for squad in squads:
        require(type(squad) is dict and set(squad) == {"squad_id", "blueprint_short_name"},
                "OWN squad fields")
        squad_id = squad["squad_id"]
        require(integer(squad_id, 4294967295, 1) and squad_id not in squad_ids and
                text(squad["blueprint_short_name"]), "unique OWN squad native identity")
        squad_ids.add(squad_id)
    return {
        "schema": "owned_queue_payload_validation_v1",
        "source_only": True,
        "payload_sha256": payload_sha256,
        "payload_bytes": len(raw),
        "original_payload_hex": raw.hex(),
        "payload": payload,
        "external_ACK_OS_role_source_lifetime_authentication": "REQUIRED_NOT_PERFORMED",
        "native_queue_getter_index_convention": "UNKNOWN_PENDING_NATIVE_VALIDATION",
        "external_query_clock": None,
        "past_policy_frame_binding": "UNKNOWN",
        "producer_spawn_causation": "UNKNOWN",
        "availability": "UNKNOWN",
        "new_id_is_birth_proof": False,
        "absence_is_loss_proof": False,
        "total_observed_queue_items": total_queue,
    }
