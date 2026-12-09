"""SOURCE_ONLY fresh private channel sequence; never resets a used channel.

The caller owns native HANDLE/roster authentication. These records do not
authenticate OS ownership. The shared constructor and 32-bit codecs stay intact.
"""
from pathlib import Path
import hashlib
import time
from .production_diagnostic_callback_transport_v6 import (
    bound_paths, make_channel, bounded_raw_ack, normalize_roles)
from .production_cost_diagnostic_receipt_v4 import require

MAX_SEQUENCE = 2147483647
_reserved = set()


class FreshPrivateSequence:
    def __init__(self, paths):
        self.paths = bound_paths(paths)
        key = str(self.paths['root'])
        require(key not in _reserved, 'private UUID sequence already reserved; no retry')
        _reserved.add(key)  # Failed/partial reservation is consumed too.
        self.consumed = False
        self.prebootstrap = None
        self.prelaunch = self.check_unused()

    def before_bootstrap(self):
        require(self.prebootstrap is None, 'bootstrap sequence preparation already consumed')
        self.prebootstrap = self.check_unused()
        return self.prebootstrap

    def check_unused(self):
        paths = bound_paths(self.paths)
        require(not self.consumed, 'private sequence initializer already consumed')
        require(not paths['command'].exists() and not paths['ack'].exists(),
                'before native bootstrap both private channel files must be absent')
        return dict(command=str(paths['command']), ack=str(paths['ack']),
                    command_absent=True, ack_absent=True, sampled_at=time.time(),
                    codec_record_not_native_OS_authentication=True)

    def bind(self, scar_channel, *, token, authenticate, observe_roles,
             raw_reader=bounded_raw_ack):
        require(not self.consumed, 'private sequence initializer already consumed')
        require(self.prebootstrap is not None, 'original pre-bootstrap absence check required')
        self.consumed = True  # Consume before any read/constructor failure.
        paths = bound_paths(self.paths)
        original_identity = authenticate()
        require(type(original_identity) is dict and
                type(original_identity.get('pid')) is int and original_identity['pid'] > 0,
                'caller original native identity required')

        def unused_roster():
            require(authenticate() == original_identity, 'original native lifetime changed')
            role = observe_roles()
            require(role['registered_token'] == token and
                    role['original_observer_file']['original_same_FD_SHARE7_stable'] is True,
                    'original registered roster provenance required')
            evidence = role['evidence']
            normalize_roles(evidence)
            require(evidence.token == token and evidence.mode_ready is True and
                    evidence.sequence >= 5 and evidence.read_only_observer is False,
                    'current original ready OWN-controlled roster required')
            for name in ('outbound_query_commands', 'outbound_game_command_attempts',
                         'outbound_game_commands_executed'):
                require(type(getattr(evidence, name)) is int and getattr(evidence, name) == 0,
                        'private channel has already sent commands')
            return {key: value for key, value in role.items() if key != 'evidence'}

        before = unused_roster()
        require(not paths['command'].exists(), 'used private command cannot be reset')
        raw, ref = raw_reader(paths['ack'], cap=4096)
        require(type(raw) is bytes and ref.get('original_same_FD_SHARE7_stable') is True,
                'original bounded ready ACK required')
        require(ref.get('sha256') == hashlib.sha256(raw).hexdigest() and
                ref.get('path') == str(paths['ack']) and ref['file']['bytes'] == len(raw),
                'exact original ready ACK bytes/source binding required')
        line = raw.removeprefix(b'\xef\xbb\xbf')
        require(line in (b'0|ready|Promoter Capability SCAR command bridge v3\n',
                         b'0|ready|Promoter Capability SCAR command bridge v3\r\n'),
                'only original bootstrap zero-ready ACK permits fresh initialization')
        channel = make_channel(paths, scar_channel, token=token, raw_reader=raw_reader)
        require(type(channel._sequence) is int and channel._sequence > 0,
                'original constructor sequence required')
        original_seed = channel._sequence
        after = unused_roster()
        again, again_ref = raw_reader(paths['ack'], cap=4096)
        require(again == raw and again_ref == ref and not paths['command'].exists(),
                'original zero-ready ACK or unused command changed during binding')
        require(authenticate() == original_identity, 'native lifetime changed during binding')
        # read_only_observer=false is the pinned SCAR OWN trial role contract;
        # query-only permission is enforced by the retained private send guard.
        # Only this newly constructed private object is initialized. No shared
        # class/global/native-file state is changed; no used sequence is reset.
        channel._sequence = 0
        original_send = channel.send

        def send(command, **kwargs):
            require(type(channel._sequence) is int and 0 <= channel._sequence < MAX_SEQUENCE,
                    'private sequence exhausted; no rollover/reset')
            return original_send(command, **kwargs)

        channel.send = send
        channel.private_sequence_binding = dict(
            prelaunch=self.prelaunch, prebootstrap=self.prebootstrap, original_bootstrap_ready_ACK=ref,
            roster_before=before, roster_after=after, original_constructor_seed=original_seed,
            private_initial_sequence=0, maximum_sequence=MAX_SEQUENCE,
            one_use=True, no_native_file_reset=True, shared_channel_unchanged=True,
            codec_record_not_native_OS_authentication=True)
        return channel
