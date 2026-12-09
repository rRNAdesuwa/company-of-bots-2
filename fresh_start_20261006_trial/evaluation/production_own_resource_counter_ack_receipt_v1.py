"""SOURCE_ONLY cost + OWN queue + raw counter full ACK consistency decoder.

No OS/source/lifetime authentication, native call, file access or causal debit.
"""
import hashlib
import re
from .production_own_queue_ack_receipt_v2 import decode_owned_queue_ack, decode_owned_queue_sequence
from .production_own_resource_counter_receipt_v1 import (
    decode_owned_resource_counter_payload, MAX_BYTES, SCHEMA)
from .production_cost_diagnostic_receipt_v4 import require


def decode_owned_resource_counter_ack(raw, *, original_ack_file_sha256, request_sequence, **bindings):
    queue = decode_owned_queue_ack(raw, original_ack_file_sha256=original_ack_file_sha256,
                                   request_sequence=request_sequence, **bindings)
    cost = queue['complete_cost_ACK_receipt']
    message = bytes.fromhex(cost['original_ack_message_hex'])
    fields = {}
    for item in message.decode('utf-8').split(';'):
        if item:
            key, value = item.split('=', 1)
            require(key not in fields, 'duplicate complete ACK field')
            fields[key] = value
    require(not any(key.startswith('production_') and key.endswith('_error_hex') for key in fields),
            'mixed success and any diagnostic failure marker refused')
    require(fields.get('production_own_resource_counter_schema') == SCHEMA, 'counter schema required')
    encoded = fields.get('production_own_resource_counter_hex', '')
    require(type(encoded) is str and 0 < len(encoded) <= 2*MAX_BYTES and len(encoded)%2 == 0 and
            re.fullmatch('[0-9a-f]+', encoded) is not None, 'bounded canonical counter hex')
    payload = bytes.fromhex(encoded)
    counter = decode_owned_resource_counter_payload(
        payload, payload_sha256=hashlib.sha256(payload).hexdigest(), owner=bindings['owner'],
        token=bindings['token'], source_sha256=bindings['source_sha256'], request_sequence=request_sequence)
    require(queue['owned_queue_payload_receipt']['payload']['sample_complete_game_seconds'] <=
            counter['payload']['spent']['clock_before'], 'queue must precede counter getter brackets')
    return dict(schema='owned_resource_counter_complete_ack_validation_v1', diagnostic_only=True,
                training_eligible=False, native_authentication_verified_by_codec=False,
                complete_queue_ACK_receipt=queue, resource_counter_payload_receipt=counter,
                component_semantics='UNKNOWN', command_specific_debit='UNKNOWN', availability='UNKNOWN',
                resource_value_exchange='UNKNOWN', producer_spawn_causation='UNKNOWN',
                external_query_clock=None, past_policy_frame_binding='UNKNOWN')


def decode_owned_resource_counter_sequence(records, **bindings):
    queue = decode_owned_queue_sequence(records, **bindings)
    callbacks = [decode_owned_resource_counter_ack(**row, **bindings) for row in records]
    for previous, current in zip(callbacks, callbacks[1:]):
        require(previous['resource_counter_payload_receipt']['payload']['gathered']['clock_after'] <=
                current['complete_queue_ACK_receipt']['complete_cost_ACK_receipt']['callback_game_time'],
                'counter completion exceeds subsequent native callback start')
    return dict(schema='owned_resource_counter_complete_ack_sequence_v1', diagnostic_only=True,
                training_eligible=False, native_authentication_verified_by_codec=False,
                retained_queue_sequence=queue, callbacks=callbacks, atomic_snapshot=False,
                final_callback_later_clock_bound=None, external_query_clock=None,
                past_policy_frame_binding='UNKNOWN', component_semantics='UNKNOWN',
                command_specific_debit='UNKNOWN', availability='UNKNOWN',
                resource_value_exchange='UNKNOWN', producer_spawn_causation='UNKNOWN')
