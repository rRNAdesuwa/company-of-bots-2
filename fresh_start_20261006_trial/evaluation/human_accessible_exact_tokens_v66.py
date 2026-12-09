"""Unreleased exact transport of admitted V65 facts, before trainable SE.

This compiler is not a native/UI evidence verifier or a production adapter.
It preserves the canonical admitted scalar values, not unavailable display
formatting or source precision. Subject identities remain journal bindings.
Every packet byte and ordinal byte has an exact uint8-valued float32 channel;
there are no whole-string hashes, numeric log transforms or pooled tokens.
Existing V65 sources, ACTIVE, optimizer state and old trajectories stay intact.
"""
from __future__ import annotations

import hashlib
import json
import math
import numpy as np

from .human_accessible_input_v65 import REQUIRED_DOMAINS, ACCESS, PRECISION, FORBIDDEN

SCHEMA = 'human_accessible_exact_byte_transport_v66_global_objects_candidate_2'
KEYS = ('field', 'value', 'unit', 'precision', 'access', 'knowledge', 'age_seconds')
FACT_KEYS = {'domain', 'subject', *KEYS}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf8')


def _validate(fact):
    _require(type(fact) is dict and set(fact) == FACT_KEYS, 'admitted semantic fields required')
    _require(fact['domain'] in REQUIRED_DOMAINS, 'semantic domain')
    _require(type(fact['subject']) is str and bool(fact['subject']), 'object binding')
    _require(type(fact['field']) is str and bool(fact['field']) and
             fact['field'] not in FORBIDDEN, 'semantic field')
    _require(fact['access'] in ACCESS and fact['precision'] in PRECISION, 'access/precision')
    _require(fact['knowledge'] in ('current', 'public_static', 'last_seen', 'unknown'), 'knowledge')
    for key in ('value', 'unit'):
        value = fact[key]
        _require(value is None or type(value) in (str, bool, int, float), 'scalar payload')
        if type(value) is float:
            _require(math.isfinite(value), 'nonfinite scalar')
    age = fact['age_seconds']
    _require(type(age) in (int, float) and math.isfinite(age) and age >= 0, 'observation age')
    if fact['knowledge'] == 'unknown':
        _require(fact['value'] is None, 'unknown value cannot be guessed')
    _require((fact['knowledge'] == 'last_seen') == (fact['access'] == 'last_seen'), 'history/current mismatch')
    if fact['access'] == 'public_static':
        _require(fact['knowledge'] == 'public_static', 'static/dynamic mismatch')
    if fact['value'] is not None and fact['precision'] == 'display_integer':
        _require(type(fact['value']) is int, 'displayed integer')
    if fact['value'] is not None and fact['precision'] == 'display_fraction':
        _require(type(fact['value']) in (int, float) and 0 <= fact['value'] <= 1, 'displayed fraction')


def _ordinal(number, width):
    _require(type(number) is int and 0 <= number < (1 << (8 * width)), 'ordinal overflow; never truncate')
    return np.frombuffer(number.to_bytes(width, 'little'), dtype=np.uint8)


def _features(packet, *, domain_index, object_index, fact_index, payload_size):
    count = len(packet)
    features = np.zeros((count, 24), np.float32)
    features[:, 0] = np.frombuffer(packet, dtype=np.uint8)
    features[:, 1] = 1  # Exact-byte protocol marker, not the legacy log-scalar codec.
    for first in range(0, count, 65536):
        indices = np.arange(first, min(first + 65536, count), dtype=np.uint64)
        features[first:first + len(indices), 2:10] = ((indices[:, None] >>
            (8 * np.arange(8, dtype=np.uint64))) & 255).astype(np.float32)
    features[:, 10:18] = _ordinal(object_index, 8)
    features[:, 18:22] = _ordinal(fact_index, 4)
    features[8:, 22] = 1
    features[:, 23] = domain_index
    _require(count == payload_size + 8, 'packet length')
    return features


def compile_exact_facts(facts):
    """Transport only. The caller must separately qualify native admission.

Input order within each subject is retained. Domains and first-seen subjects
have explicit ordinals; subject handles do not become semantic feature values.
No production cache/trainer is connected by calling this function.
"""
    grouped = {domain: {} for domain in REQUIRED_DOMAINS}
    global_subjects = {}
    seen = set()
    for fact in facts:
        _validate(fact)
        key = tuple(fact[k] for k in ('domain', 'subject', 'field', 'knowledge'))
        _require(key not in seen, 'duplicate semantic fact')
        seen.add(key)
        if fact['subject'] not in global_subjects:
            global_subjects[fact['subject']] = len(global_subjects)
        grouped[fact['domain']].setdefault(fact['subject'], []).append(fact)
    domains = {}
    receipt = dict(schema=SCHEMA, domains={}, global_subject_bindings=list(global_subjects), dropped_tokens=0,
        cache_stage='before_trainable_SE', production_connected=False,
        native_admission_qualified=False, source_ready=False, formal_training_allowed=False,
        canonical_admitted_scalar_bytes_preserved=True,
        unavailable_original_display_format_not_reconstructed=True)
    for domain_index, (domain, subjects) in enumerate(grouped.items()):
        parts, ranges, bindings, object_ordinals, fact_counts, offset = [], [], [], [], [], 0
        for subject, rows in subjects.items():
            object_index = global_subjects[subject]
            first = offset
            for fact_index, fact in enumerate(rows):
                payload = _canonical([fact[k] for k in KEYS])
                packet = len(payload).to_bytes(8, 'little') + payload
                part = _features(packet, domain_index=domain_index, object_index=object_index,
                                 fact_index=fact_index, payload_size=len(payload))
                parts.append(part)
                offset += len(part)
            ranges.append([first, offset])
            bindings.append(subject)
            object_ordinals.append(object_index)
            fact_counts.append(len(rows))
        f = np.concatenate(parts) if parts else np.empty((0, 24), dtype=np.float32)
        bp = np.full(len(f), domain_index + 1, dtype=np.int64)
        domains[domain] = dict(features=f, blueprints=bp,
            object_ranges=np.asarray(ranges, dtype=np.int64).reshape(-1, 2))
        receipt['domains'][domain] = dict(tokens=len(f), facts=sum(fact_counts),
            subject_bindings=bindings, object_ordinals=object_ordinals, object_fact_counts=fact_counts,
            bytes_sha256=hashlib.sha256(f.tobytes() + bp.tobytes()).hexdigest())
    return domains, receipt


def decode_exact_facts(domains, receipt):
    """Strict transport roundtrip; never confers player visibility permission."""
    _require(receipt.get('schema') == SCHEMA, 'byte transport schema')
    _require(set(domains) == set(REQUIRED_DOMAINS) == set(receipt['domains']), 'domain closure')
    subjects = receipt['global_subject_bindings']
    _require(type(subjects) is list and len(set(subjects)) == len(subjects) and
             all(type(s) is str and s for s in subjects), 'global subject bindings')
    result = []
    for domain_index, domain in enumerate(REQUIRED_DOMAINS):
        d, meta = domains[domain], receipt['domains'][domain]
        f, bp, ranges = d['features'], d['blueprints'], d['object_ranges']
        _require(f.dtype == np.float32 and f.shape == (len(bp), 24), 'feature shape/dtype')
        _require(bp.dtype == np.int64 and np.all(bp == domain_index + 1), 'domain vocabulary')
        _require(np.isfinite(f).all() and np.all((f >= 0) & (f <= 255)) and
                 np.array_equal(f, np.floor(f)), 'exact byte channels')
        _require(ranges.dtype == np.int64 and ranges.shape == (len(meta['subject_bindings']), 2), 'object ranges')
        _require(len(meta['object_fact_counts']) == len(meta['object_ordinals']) == len(ranges), 'fact counts')
        _require(meta['tokens'] == len(f) and meta['facts'] == sum(meta['object_fact_counts']), 'token/fact count')
        _require(meta['bytes_sha256'] == hashlib.sha256(f.tobytes() + bp.tobytes()).hexdigest(), 'transport bytes changed')
        end = 0
        for (first, last), subject, object_index, n_facts in zip(
                ranges, meta['subject_bindings'], meta['object_ordinals'], meta['object_fact_counts']):
            _require(type(object_index) is int and 0 <= object_index < len(subjects) and
                     subjects[object_index] == subject, 'cross-domain object binding')
            _require(first == end and last > first and last <= len(f), 'object gap/overlap/empty')
            _require(type(n_facts) is int and n_facts > 0, 'object fact count')
            pos = int(first)
            for fact_index in range(n_facts):
                _require(pos + 8 <= last, 'truncated length')
                size = int.from_bytes(bytes(f[pos:pos + 8, 0].astype(np.uint8)), 'little')
                stop = pos + 8 + size
                _require(stop <= last, 'truncated payload')
                packet = bytes(f[pos:stop, 0].astype(np.uint8))
                _require(np.array_equal(f[pos:stop], _features(packet,
                    domain_index=domain_index, object_index=object_index,
                    fact_index=fact_index, payload_size=size)), 'packet ordinal/marker mismatch')
                payload = packet[8:]
                values = json.loads(payload)
                _require(type(values) is list and len(values) == len(KEYS) and
                         _canonical(values) == payload, 'noncanonical semantic payload')
                fact = dict(zip(KEYS, values), domain=domain, subject=subject)
                _validate(fact)
                result.append(fact)
                pos = stop
            _require(pos == last, 'unread semantic bytes')
            end = int(last)
        _require(end == len(f), 'unbound trailing tokens')
    return result
