"""Undeployed decision/cache receipt for the production legality candidate.

This codec does not authenticate a native process or prove getter semantics.
Its caller must first authenticate original callback bytes, native lifetime,
roles and pinned query source. The future native domain is not yet validated.
The same original bytes and actor/vocabulary order must accompany cache use;
neither current resources nor an all-true fallback may rebuild past support.
"""
from __future__ import annotations

import hashlib
import json
import re

from .production_availability_v1 import availability, production_support

MAX_CALLBACK_BYTES = 65536
MAX_RECEIPT_BYTES = 2 * 1024 * 1024


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("missing external SHA binding")
    return value


def _pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError("duplicate JSON field")
        value[key] = item
    return value


def _decode(raw, expected_sha, limit):
    if type(raw) is not bytes or not 0 < len(raw) <= limit:
        raise ValueError("bounded original bytes required")
    if digest(raw) != _sha(expected_sha):
        raise ValueError("original bytes SHA mismatch")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    if type(value) is not dict:
        raise ValueError("object callback required")
    return value


def _identities(keys, vocabulary, tokens):
    if type(tokens) is not int or not 1 <= tokens <= 1024:
        raise ValueError("actor token bound")
    if type(keys) is not list or not 0 < len(keys) <= tokens:
        raise ValueError("actor order required")
    normalized = []
    for key in keys:
        if (type(key) not in (list, tuple) or len(key) != 2 or
                key[0] not in ("entity", "squad") or type(key[1]) is not int or key[1] <= 0):
            raise ValueError("typed own actor identity required")
        normalized.append(list(key))
    if len(set(map(tuple, normalized))) != len(normalized):
        raise ValueError("duplicate actor identity")
    if (type(vocabulary) is not list or not 0 < len(vocabulary) <= 256 or
            any(type(v) is not str or not 0 < len(v) <= 256 for v in vocabulary) or
            len(set(vocabulary)) != len(vocabulary)):
        raise ValueError("production vocabulary required")
    return normalized


def build_receipt(callback_bytes, *, callback_sha256, query_source_sha256,
                  owner, token, completed_tick, action_tick, keys, vocabulary, tokens):
    """Stage a receipt only after the trusted caller authenticates the callback.

    The proposed callback contains exactly the availability snapshot contract;
    no dictionary assembled from nominal costs is an authenticated substitute.
    """
    _sha(query_source_sha256)
    if type(token) is not str or not 0 < len(token) <= 256:
        raise ValueError("episode token required")
    normalized = _identities(keys, vocabulary, tokens)
    snapshot = _decode(callback_bytes, callback_sha256, MAX_CALLBACK_BYTES)
    if (snapshot.get("schema") != "owned_production_availability_v1" or
            snapshot.get("query_source_sha256") != query_source_sha256):
        raise ValueError("unbound future native query schema/source")
    decisions = availability(snapshot, owner=owner, token=token,
                             completed_tick=completed_tick, action_tick=action_tick)
    support = production_support(decisions, normalized, vocabulary)
    support += [[False] * len(vocabulary) for _ in range(tokens - len(normalized))]
    record = dict(schema="production_support_receipt_v1", callback_sha256=callback_sha256,
                  query_source_sha256=query_source_sha256, owner=owner, token=token,
                  completed_tick=completed_tick, action_tick=action_tick,
                  keys=normalized, vocabulary=vocabulary, tokens=tokens,
                  decisions=decisions, production_support=support)
    raw = json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("ascii")
    if len(raw) > MAX_RECEIPT_BYTES:
        raise ValueError("support receipt bound")
    return raw


def restore_receipt(receipt_bytes, callback_bytes, *, receipt_sha256, **bindings):
    """Verify cached support against original callback and external live bindings.

    Callers supply the externally frozen SHA and original decision identities;
    values inside an untrusted receipt never choose the source/owner/time/order.
    """
    record = _decode(receipt_bytes, receipt_sha256, MAX_RECEIPT_BYTES)
    rebuilt = build_receipt(callback_bytes, **bindings)
    if receipt_bytes != rebuilt:
        raise ValueError("decision/cache support binding mismatch")
    return record


def attach_support(batch, records):
    """Attach already verified receipts to a source-only CPU/CUDA batch.

    Original feature/actor key ordering must have been checked by restore_receipt.
    The policy additionally rejects support on absent, foreign or squad actors.
    """
    import torch
    shape = batch["present"].shape
    if len(shape) != 2 or len(records) != shape[0] or not records:
        raise ValueError("support batch identity count")
    if any(record.get("schema") != "production_support_receipt_v1" or
           record.get("tokens") != shape[1] for record in records):
        raise ValueError("support batch actor dimension")
    vocabulary = records[0]["vocabulary"]
    if any(record["vocabulary"] != vocabulary for record in records):
        raise ValueError("support batch vocabulary order")
    masks = [record["production_support"] for record in records]
    if any(len(mask) != shape[1] or any(len(row) != len(vocabulary) or
           any(type(flag) is not bool for flag in row) for row in mask) for mask in masks):
        raise ValueError("boolean support batch required")
    result = dict(batch)
    result["production_support"] = torch.tensor(masks, dtype=torch.bool,
                                                device=batch["present"].device)
    return result
