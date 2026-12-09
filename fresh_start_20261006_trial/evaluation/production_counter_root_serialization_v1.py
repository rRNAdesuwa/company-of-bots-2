"""SOURCE_ONLY exact bounded root serialization; no files, hooks or native calls.

The future publisher must write these exact bytes, without wrapping or appending
another copy of the receipt. This component alone is not a runner/publisher gate.
"""
import hashlib
import json
from .production_cost_diagnostic_receipt_v4 import require
from .production_own_resource_counter_ack_receipt_v1 import decode_owned_resource_counter_sequence

MAX_ACK_BYTES = 5 * 1024**2
MAX_ROOT_BYTES = 64 * 1024**2


def _validate_json(value, ancestors=None, depth=0):
    require(depth <= 64, 'root JSON nesting cap')
    if type(value) in (str, int, float, bool) or value is None:
        return
    require(type(value) in (dict, list), 'root JSON primitive/list/object only')
    ancestors = set() if ancestors is None else ancestors
    require(id(value) not in ancestors, 'root JSON cycle')
    ancestors.add(id(value))
    try:
        if type(value) is dict:
            require(all(type(key) is str for key in value), 'root JSON string keys only')
            children = value.values()
        else:
            children = value
        for child in children:
            _validate_json(child, ancestors, depth+1)
    finally:
        ancestors.remove(id(value))


def encode_bounded_json(value, *, max_bytes=MAX_ROOT_BYTES):
    require(type(max_bytes) is int and 0 < max_bytes <= MAX_ROOT_BYTES,
            'root limit cannot exceed the fixed 64MiB budget')
    _validate_json(value)
    output = bytearray()
    encoder = json.JSONEncoder(ensure_ascii=True, allow_nan=False, check_circular=True,
                               separators=(',', ':'), sort_keys=True)
    for chunk in encoder.iterencode(value):
        encoded = chunk.encode('ascii')
        require(len(encoded) <= max_bytes - len(output), 'aggregate root JSON byte cap')
        output.extend(encoded)
    require(len(output) < max_bytes, 'root JSON newline byte cap')
    output.append(10)
    return bytes(output)


def encode_counter_diagnostic_root(records, *, context, **bindings):
    require(type(records) is list and len(records) == 3, 'exactly three private callbacks')
    require(type(context) is dict, 'root context must be an object')
    require(all(type(row) is dict and type(row.get('raw')) is bytes and
                0 < len(row['raw']) <= MAX_ACK_BYTES for row in records),
            'all original callback bytes individually bounded before decoding')
    require(sum(len(row['raw']) for row in records) <= 3 * MAX_ACK_BYTES,
            'aggregate original callback byte cap')
    # Preserve all original consistency checks; count every repeated cost/queue
    # representation in the actual serialized root, rather than estimating it.
    receipt = decode_owned_resource_counter_sequence(records, **bindings)
    value = dict(schema='private_counter_bounded_root_source_only_v1', diagnostic_only=True,
                 training_eligible=False, native_authentication_verified=False,
                 full_runner_source_closure_verified=False, context=context,
                 complete_receipt=receipt, component_semantics='UNKNOWN',
                 command_specific_debit='UNKNOWN', availability='UNKNOWN',
                 producer_spawn_causation='UNKNOWN', resource_value_exchange='UNKNOWN')
    raw = encode_bounded_json(value)
    return dict(serialized_root_bytes=raw, serialized_root_sha256=hashlib.sha256(raw).hexdigest(),
                serialized_root_byte_count=len(raw), fixed_root_byte_cap=MAX_ROOT_BYTES,
                exact_bytes_must_be_published_without_rewrapping=True,
                native_execution=False, full_runner_source_closure_verified=False)
