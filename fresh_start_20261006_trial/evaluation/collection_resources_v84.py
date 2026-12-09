"""Explicit local-owner native-AI capture; ordinary model control stays strict.

The context is bound by the owned native lifecycle before sampling. Neither a
saved auxiliary dictionary nor its mode string can authorize this capture mode.
"""
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import time
from typing import ClassVar

from . import controlled_resources as controlled

_CAPTURE = ContextVar('native_ai_capture_v84', default=None)
require = controlled.require
parse_fields = controlled.parse_fields


@dataclass(frozen=True)
class CaptureContext:
    pid: int
    create_time: float
    episode: str
    owner: int
    player_index: int
    command_path: str
    ack_path: str
    output: str
    phase: str = 'before_enable'
    enable_ack_sequence: int = 0
    enable_after_tick: int = -1
    schema: ClassVar[str] = 'human_origin_ai_resource_auxiliary_v84'
    producer: ClassVar[str] = 'human_origin_ai_resource_owner_v84'
    mode: ClassVar[str] = 'human_origin_ai_collection_v84'

    @classmethod
    def from_live(cls, adapter, session, roles, attachment, output):
        import psutil
        process = psutil.Process(session.pid)
        output = Path(output).resolve()
        require(process.create_time() == session.create_time and
            Path(process.exe()).resolve() == output/'physical_instance/engine/Coh2Battle.exe',
            'collection requires original private native lifetime')
        status = adapter.observer_status(session)
        channel = attachment['channel']
        require(status is not None and status.token == channel.expected_session_token,
            'collection original roster token mismatch')
        owner = roles['model_player_id']
        rows = [p for p in status.players if p.get('player_id') == owner]
        require(len(rows) == 1, 'collection local owner missing')
        row = rows[0]
        require(row.get('index') == roles['model_player_index'] and row.get('race') == 'soviet'
            and row.get('human') is True and row.get('ai_is_ai_player') is False
            and row.get('ai_enabled') is False, 'collection initial local human role mismatch')
        return cls(session.pid, session.create_time, status.token, owner, row['index'],
            str(Path(channel.command_path).resolve()), str(Path(channel.ack_path).resolve()), str(output))

    def validate_wire(self, fields, *, owner, expected_token, ack_sequence,
                      command_path, ack_path, ai, human, enabled):
        require(owner == self.owner and expected_token == self.episode,
            'collection callback owner/token differs from independent context')
        require(str(Path(command_path).resolve()) == self.command_path and
            str(Path(ack_path).resolve()) == self.ack_path, 'collection channel binding changed')
        require(human and not ai, 'collection original human slot identity changed')
        if self.phase == 'before_enable':
            require(not enabled, 'collection AI enabled without captured enable evidence')
        else:
            require(self.phase == 'collecting' and self.enable_ack_sequence > 0,
                'collection activation context missing')
            # Earlier bracket samples keep their actual initial disabled flag.
            require(enabled if ack_sequence > self.enable_ack_sequence else not enabled,
                'collection AI flag contradicts captured activation boundary')


def bind_capture_context(context):
    require(isinstance(context, CaptureContext) and _CAPTURE.get() is None,
        'collection context must be bound once by lifecycle')
    return _CAPTURE.set(context)


def reset_capture_context(token):
    _CAPTURE.reset(token)


def parse_auxiliary(message, **kwargs):
    fields = controlled.parse_fields(message)
    if fields.get('aux_resource_owner_mode') == CaptureContext.mode:
        context = _CAPTURE.get()
        require(context is not None, 'collection wire requires independent lifecycle context')
        return controlled._parse_auxiliary(message, collection_context=context, **kwargs)
    return controlled.parse_auxiliary(message, **kwargs)


def validate_binding(auxiliary, observer):
    if not isinstance(auxiliary, dict) or auxiliary.get('schema') != CaptureContext.schema:
        return controlled.validate_binding(auxiliary, observer)
    require(_CAPTURE.get() is not None, 'collection source requires independent lifecycle context')
    source = auxiliary.get('resource_source') or {}
    require(source.get('command') == 'GET_VISIBILITY' and source.get('request_target_id') == observer
        and source.get('request_observer_player_id') == observer, 'collection request context mismatch')
    message, points = source['ack_message'], source['request_points_payload']
    require(hashlib.sha256(message.encode()).hexdigest() == source.get('ack_message_sha256') and
        hashlib.sha256(points.encode()).hexdigest() == source.get('request_points_sha256'),
        'collection original wire digest mismatch')
    expected = parse_auxiliary(message, owner=observer, expected_token=source['expected_session_token'],
        ack_sequence=source['ack_sequence'], ack_status=source['ack_status'], request_points_payload=points,
        command_path=source['command_path'], ack_path=source['ack_path'])
    require(auxiliary == expected, 'collection decoded fields differ from original wire')


def enable_native_ai(bound):
    """Enable once, then prove the same real owner reports AI control enabled."""
    context = _CAPTURE.get()
    require(context is not None and context == bound.get('collection_context') and
        context.phase == 'before_enable', 'collection original activation context required')
    channel = bound['attachment']['channel']
    sampler = bound['attachment']['sampler']
    before = sampler.completion_probe()
    ack = channel.checked('AI_ENABLE', player_index=context.player_index)
    after = sampler.completion_probe()
    deadline = time.monotonic() + 5
    owner = None
    while time.monotonic() < deadline:
        roster = bound['adapter'].observer_status(bound['session'])
        if roster is not None and roster.token == context.episode:
            rows = [p for p in roster.players if p.get('player_id') == context.owner]
            if len(rows) == 1 and rows[0].get('ai_enabled') is True:
                owner = rows[0]
                break
        time.sleep(.05)
    require(owner is not None and owner.get('human') is True and owner.get('ai_is_ai_player') is False
        and owner.get('race') == 'soviet' and owner.get('index') == context.player_index,
        'AI enable did not preserve the actual local human-origin owner')
    require(before[0] == after[0] == 0 and after[1] >= before[1], 'AI enable crossed native terminal')
    context = replace(context, phase='collecting', enable_ack_sequence=ack.sequence, enable_after_tick=after[1])
    _CAPTURE.set(context)
    bound['collection_context'] = context
    receipt = dict(context=asdict(context), mode=context.mode, original_owner_after_enable=owner,
        enable_ack=asdict(ack), native_boundary_before=before, native_boundary_after=after,
        toggle_scope='existing bridge enables all players; opponent was already enabled',
        model_loaded=False, autonomous_behavior_not_inferred_from_flag=True)
    (Path(context.output)/'AI_CAPTURE_CONTEXT_V84.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf8')
    return context
