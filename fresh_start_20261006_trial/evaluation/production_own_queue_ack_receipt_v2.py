"""SOURCE_ONLY full cost + OWN queue ACK codec; no file access or native launch.

The retained cost codec checks original envelope and controlled OWN fields.
The caller must authenticate original OS files, loaded sources, roster/lifetime
and scalar stamps. Codec consistency checks do not supply those proofs.
"""
import hashlib
import re
from .production_cost_diagnostic_receipt_v4 import (
    decode_original_ack_file, decode_callback_sequence, require)
from .production_own_queue_receipt_v1 import decode_owned_queue_payload, MAX_BYTES, SCHEMA


def decode_owned_queue_ack(raw, *, original_ack_file_sha256, request_sequence, **bindings):
    cost = decode_original_ack_file(raw, original_ack_file_sha256=original_ack_file_sha256,
                                    request_sequence=request_sequence, **bindings)
    message = bytes.fromhex(cost['original_ack_message_hex'])
    # The cost decoder has already rejected every duplicate message key. Parse
    # the preserved exact slice, never reconstruct it from an ACK object.
    fields = {}
    for item in message.decode('utf-8').split(';'):
        if item:
            key, value = item.split('=', 1)
            require(key not in fields, 'duplicate complete ACK field')
            fields[key] = value
    # Failure marker presence wins even with empty hex or otherwise valid success fields.
    require(not any(key.endswith('_error_hex') and
                    (key.startswith('production_cost_') or key.startswith('production_own_queue_'))
                    for key in fields), 'mixed success and diagnostic failure ACK refused')
    require(fields.get('production_own_queue_schema') == SCHEMA, 'OWN census schema required')
    encoded = fields.get('production_own_queue_hex', '')
    require(type(encoded) is str and 0 < len(encoded) <= 2 * MAX_BYTES and
            len(encoded) % 2 == 0 and re.fullmatch('[0-9a-f]+', encoded) is not None,
            'bounded OWN census hex required')
    payload = bytes.fromhex(encoded)
    queue = decode_owned_queue_payload(
        payload, payload_sha256=hashlib.sha256(payload).hexdigest(), owner=bindings['owner'],
        token=bindings['token'], source_sha256=bindings['source_sha256'],
        request_sequence=request_sequence)
    require(cost['cost_query_game_time'] <= queue['payload']['sample_start_game_seconds'],
            'cost timestamp and subsequent OWN census interval reversed')
    return dict(schema='owned_queue_complete_ack_validation_v2', diagnostic_only=True,
                training_eligible=False, native_authentication_verified_by_codec=False,
                complete_cost_ACK_receipt=cost, owned_queue_payload_receipt=queue,
                external_query_clock=None, past_policy_frame_binding='UNKNOWN',
                producer_spawn_causation='UNKNOWN', availability='UNKNOWN')


def decode_owned_queue_sequence(records, **bindings):
    # Validate all original envelope/base/cost callbacks and scalar windows
    # with the retained codec, then validate OWN census in every full ACK.
    cost = decode_callback_sequence(records, **bindings)
    decoded = [decode_owned_queue_ack(**row, **bindings) for row in records]
    for previous, current in zip(decoded, decoded[1:]):
        require(previous['owned_queue_payload_receipt']['payload']['sample_complete_game_seconds'] <=
                current['complete_cost_ACK_receipt']['callback_game_time'],
                'OWN census completion exceeds the next native callback start')
    return dict(schema='owned_queue_complete_ack_sequence_v2', diagnostic_only=True,
                training_eligible=False, native_authentication_verified_by_codec=False,
                retained_cost_sequence=cost, callbacks=decoded,
                external_query_clock=None, past_policy_frame_binding='UNKNOWN',
                final_callback_later_clock_bound=None, atomic_snapshot=False,
                availability='UNKNOWN', producer_spawn_causation='UNKNOWN',
                new_id_is_birth_proof=False, absence_is_loss_proof=False)
