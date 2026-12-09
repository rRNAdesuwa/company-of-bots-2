"""SOURCE_ONLY opaque resource-counter payload decoder; no IO or native control.

Caller-supplied OWN bindings establish consistency. Original ACK, OS identity,
loaded source, role and native lifetime authentication remain caller duties.
"""
from __future__ import annotations

import hashlib
from .production_own_queue_receipt_v1 import bounded_json, require, clock, digest, integer

MAX_BYTES = 65536
SCHEMA = 'owned_resource_counter_shape_v1'
LUA_TYPES = {'nil', 'boolean', 'number', 'string', 'table', 'function', 'thread', 'userdata'}
PRIMITIVES = {'number', 'string', 'boolean'}
FIELDS = {'schema', 'diagnostic_only', 'owner', 'token', 'completed_sequence',
          'source_sha256', 'spent', 'gathered', 'component_semantics',
          'command_specific_debit', 'refund_and_concurrent_spending_attribution',
          'native_capability_verified'}


def text(value, maximum, minimum=0):
    if type(value) is not str:
        return False
    try:
        return minimum <= len(value.encode('utf-8')) <= maximum
    except UnicodeError:
        return False


def primitive(kind, value):
    if kind == 'boolean':
        return type(value) is bool
    if kind == 'number':
        # Resource amounts may be negative raw observations. clock() checks
        # finiteness with strict numeric types; its nonnegative rule is avoided.
        return type(value) in (int, float) and clock(abs(value))
    return kind == 'string' and text(value, 512)


def validate_shape(value):
    require(type(value) is dict and set(value) == {
        'return_type', 'fields', 'component_semantics', 'opaque_return'}, 'exact shape fields')
    kind = value['return_type']
    require(type(kind) is str and kind in LUA_TYPES and
            value['component_semantics'] == 'UNKNOWN' and
            type(value['opaque_return']) is bool and value['opaque_return'] == (kind != 'table'),
            'opaque return semantics')
    fields = value['fields']
    require(type(fields) is list and len(fields) <= 32 and
            (kind == 'table' or not fields), 'bounded raw table fields only')
    keys = set()
    for item in fields:
        require(type(item) is dict and set(item) == {
            'key_type', 'key', 'value_type', 'value', 'opaque_value'}, 'exact raw field shape')
        kt, vt = item['key_type'], item['value_type']
        require(type(kt) is str and kt in PRIMITIVES and primitive(kt, item['key']),
                'raw primitive key')
        # Type belongs to identity: Lua true and numeric 1 are different keys.
        identity = (kt, item['key'])
        require(identity not in keys, 'duplicate raw table key')
        keys.add(identity)
        require(type(vt) is str and vt in LUA_TYPES and type(item['opaque_value']) is bool,
                'raw value type')
        if vt in PRIMITIVES:
            require(item['opaque_value'] is False and primitive(vt, item['value']),
                    'raw primitive value')
        else:
            require(item['opaque_value'] is True and item['value'] is None,
                    'unsupported raw value must remain opaque null')


def validate_sample(sample, name):
    require(type(sample) is dict and set(sample) == {
        'getter', 'getter_ok', 'clock_before', 'clock_after', 'sampling_is_atomic',
        'shape', 'error'}, 'exact getter sample fields')
    require(sample['getter'] == name and type(sample['getter_ok']) is bool and
            sample['sampling_is_atomic'] is False and clock(sample['clock_before']) and
            clock(sample['clock_after']) and sample['clock_before'] <= sample['clock_after'],
            'non-atomic monotonic getter brackets')
    if sample['getter_ok']:
        require(sample['error'] is None, 'successful getter has no error')
        validate_shape(sample['shape'])
    else:
        require(sample['shape'] is None and text(sample['error'], 256),
                'failed getter retains bounded error and unknown shape')


def decode_owned_resource_counter_payload(raw, *, payload_sha256, owner, token,
                                           source_sha256, request_sequence):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES, 'bounded counter payload')
    require(digest(payload_sha256) and digest(source_sha256), 'expected SHA format')
    require(integer(owner, 1003, 1003) and integer(request_sequence, 2147483647, 1),
            'expected OWN request')
    require(text(token, 256, 1) and not any(c in token for c in ';|\r\n'), 'expected token')
    payload = bounded_json(raw)  # shared duplicate-key, UTF-8 and depth guards
    require(hashlib.sha256(raw).hexdigest() == payload_sha256, 'payload SHA mismatch')
    require(type(payload) is dict and set(payload) == FIELDS, 'exact counter schema fields')
    require(payload['schema'] == SCHEMA and payload['diagnostic_only'] is True and
            payload['native_capability_verified'] is False and
            all(payload[n] == 'UNKNOWN' for n in (
                'component_semantics', 'command_specific_debit',
                'refund_and_concurrent_spending_attribution')), 'unknown diagnostic semantics')
    require(type(payload['owner']) is int and payload['owner'] == owner and
            payload['token'] == token and payload['source_sha256'] == source_sha256 and
            type(payload['completed_sequence']) is int and
            payload['completed_sequence'] == request_sequence, 'counter request binding')
    validate_sample(payload['spent'], 'Stats_ResSpent')
    validate_sample(payload['gathered'], 'Stats_ResGathered')
    require(payload['spent']['clock_after'] <= payload['gathered']['clock_before'],
            'ordered sequential getter brackets')
    return dict(schema='owned_resource_counter_payload_validation_v1', source_only=True,
                payload_sha256=payload_sha256, payload_bytes=len(raw),
                original_payload_hex=raw.hex(), payload=payload, diagnostic_only=True,
                training_eligible=False, native_authentication_verified_by_codec=False,
                external_ACK_OS_role_source_lifetime_authentication='REQUIRED_NOT_PERFORMED',
                atomic_snapshot=False, external_query_clock=None,
                past_policy_frame_binding='UNKNOWN', component_semantics='UNKNOWN',
                command_specific_debit='UNKNOWN', availability='UNKNOWN',
                resource_value_exchange='UNKNOWN', producer_spawn_causation='UNKNOWN')
