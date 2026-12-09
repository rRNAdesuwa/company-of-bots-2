"""Undeployed private adapter/OWN-query transport component, without a runner.

Construction uses the real retained adapter/lobby contracts but blocks launch.
It copies function globals instead of changing the retained adapter or global
collector. The no-collection sampler cannot open hidden/raw state files. A
future independently reviewed runner still needs original native HANDLE/job
handoff, authenticated READY/QA/pins, permanent admission and durable closure.
The injected authentication function must implement those OS checks; passing
a Python identity dictionary here is not native authentication.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
import time
from types import FunctionType

from .production_diagnostic_bundle_candidate_v2 import private_layout
from .production_diagnostic_backend_plan_candidate_v2 import canonical, require
from .production_diagnostic_lifetime_candidate_v1 import identity_key, verify_roles
from .production_cost_diagnostic_receipt_v3 import decode_original_ack_file, MAX_ACK_BYTES

CODE = Path('E:/work/Programming/Promoter_Game_training/fresh_start_20261006_trial')
DATA = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial')
FILE_HELPER = CODE/'ops/reward_storage_recovery_v7.py'
FILE_HELPER_SHA = 'ca5ef21c30caa7d0bd4e41c2747989b89ad16987ca5f45982de235d9b703b917'


def verify_plan(plan):
    require(type(plan) is dict and plan.get('schema') ==
            'finite_owned_production_cost_backend_plan_candidate_v2', 'exact V2 private plan required')
    require(plan.get('instance') == private_layout(plan.get('diagnostic_id')), 'canonical private namespace')
    require(plan.get('training_eligible') is False and plan.get('availability_proven') is False,
            'diagnostic-only source required')
    config = plan.get('adapter_configuration')
    require(type(config) is dict and config.get('isolate_game_desktop') is True and
            config.get('hide_game_window') is False and config.get('launch_via_steam') is False and
            config.get('session_loop') is True and config.get('capability_session_observer') is True and
            config.get('visibility_probe_enabled') is False, 'explicit isolated unhidden private configuration')
    paths = plan['instance']
    for key, pathkey in [('policy_path', 'authorization'), ('user_data_root', 'user_data'),
                         ('session_scar_path', 'scar')]:
        require(canonical(config.get(key)) == canonical(paths[pathkey]), 'private adapter path: '+key)
    require(config.get('arguments') == ['-multiple_instances', '-userdir', paths['user_data'],
            '-window', '-nomovies', '-refresh', '60'], 'exact private native argv')
    require(config.get('control_pipe_prefix') == 'COH2AILAB_LOOP_CTL_' and
            config.get('game_module_name') == 'Coh2Battle.exe', 'retained bridge protocol')
    request = plan.get('request')
    require(type(request) is dict and request.get('map') == 'across_the_rhine_2v2' and
            type(request.get('tickets')) is int and request['tickets'] == 500 and
            request.get('fog_of_war') == request.get('starting_resources') == 'standard' and
            request.get('starting_positions') == 'fixed' and request.get('show_status_console') is False and
            type(request.get('speed_request')) in (int, float) and request['speed_request'] == 16,
            'explicit unchanged diagnostic lobby request')
    require(request.get('slots') == [
        dict(index=1, kind='player', race='soviet', team=1, human_control_enabled=True),
        dict(index=2, kind='computer', race='german', team=2, difficulty='easy'),
        *[dict(index=i, kind='empty') for i in range(3, 9)]], 'exact two requested active slots')
    require(plan.get('channel_configuration') == dict(game_root=paths['engine'],
        runtime_dir=str(Path(paths['command']).parent).replace('\\', '/'), ack_path=paths['ack'],
        session_token='REQUIRE_ACTUAL_REGISTERED_NATIVE_EPISODE_TOKEN'), 'explicit private channel namespace')
    return paths


def build_request(plan, lobby):
    """Map the candidate plan to actual typed lobby/runtime classes, no launch."""
    verify_plan(plan)
    slots = [lobby.SlotConfiguration(1, 'player', 1, 'soviet', 'standard', True),
             lobby.SlotConfiguration(2, 'computer', 2, 'german', 'easy', False),
             *[lobby.SlotConfiguration(i, 'closed', 1, 'soviet', 'standard', False) for i in range(3, 9)]]
    request = lobby.TrainingRequest(
        lobby.LobbyConfiguration(map_id='across_the_rhine_2v2', mode='victory_point', victory_condition='tickets',
            ticket_count=500, starting_resources='standard', starting_positions='fixed', fog_of_war='standard',
            local_role='manual_player', population_cap=100, slots=slots),
        lobby.RuntimeConfiguration(episodes=1, speed=16.0, suppress_present=True, capture_frames=False,
            disable_rendering=True, save_replays=False, export_replays_to_playback=False,
            restart_between_episodes=False, show_status_console=False, authorization_interval=5.0,
            episode_timeout=180.0))
    errors = request.validate()
    require(not errors, 'typed diagnostic request rejected: '+str(errors))
    return request


def clone_globals(function, **replacements):
    require(isinstance(function, FunctionType), 'retained Python function required')
    copied = dict(function.__globals__)
    copied.update(replacements)
    result = FunctionType(function.__code__, copied, function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = dict(function.__kwdefaults__ or {})
    return result


class NoCollectionSampler:
    """Bootstrap compatibility object: no folder, sampler, raw state or NPZ I/O."""
    def __init__(self, *args, **kwargs):
        self.diagnostic_no_collection = True

    def poll(self, *args, **kwargs):
        raise RuntimeError('private cost diagnostic forbids raw/hidden-state sampling')


def make_unlaunched_adapter(plan, native, transform):
    """Construct only. This source version explicitly has no game launch path.

    native/transform must be imported under source pins by the future runner.
    No READY or authentication is inferred from importing them in root tests.
    """
    paths = verify_plan(plan)
    cfg = dict(plan['adapter_configuration'])
    cfg['arguments'] = tuple(cfg['arguments'])
    for key in ('policy_path', 'hook_dll', 'session_scar_path', 'user_data_root'):
        cfg[key] = Path(cfg[key])
    cfg.update(authorization_timeout=5.0, bootstrap_timeout=120.0, observer_ready_timeout=30.0,
               archive_ready_timeout=10.0, visibility_observer_player_id=1003)
    base = native.PinnedNativeRuntimeAdapter
    render = base._deploy_session_config.__globals__['render_session_config_lua']

    def private_render(request, **kwargs):
        return transform(render(request, **kwargs), model_player_index=1, model_player_id=1003)

    class PrivateDiagnosticAdapter(base):
        def launch(self, *args, **kwargs):
            raise RuntimeError('BLOCKED: original native HANDLE/job handoff and reviewed READY runner required')

        def _visibility_settings(self, evidence):
            roles = normalize_roles(evidence)
            verify_roles(roles)
            return False, 1003

        def poll(self, *args, **kwargs):
            raise RuntimeError('private diagnostic forbids collector polling')

    PrivateDiagnosticAdapter._deploy_session_config = clone_globals(base._deploy_session_config,
        render_session_config_lua=private_render)
    PrivateDiagnosticAdapter.bootstrap = clone_globals(base.bootstrap, EventStateSampler=NoCollectionSampler)
    instance = PrivateDiagnosticAdapter(native.NativeAdapterConfiguration(**cfg))
    require(canonical(str(instance.configuration.user_data_root)) == canonical(paths['user_data']), 'private userdir')
    return instance


def normalize_roles(evidence):
    require(evidence is not None and hasattr(evidence, 'players') and type(evidence.players) in (tuple, list),
            'actual observer roster UNKNOWN')
    players = []
    for row in evidence.players:
        require(type(row) is dict and type(row.get('player_id')) is int and
                type(row.get('team_zero_based')) is int and type(row.get('human')) is bool and
                type(row.get('ai_is_ai_player')) is bool and type(row.get('ai_enabled')) is bool,
                'native v4/v5 role fields UNKNOWN or malformed')
        players.append(dict(id=row['player_id'], team=row['team_zero_based']+1, race=row.get('race'),
            is_human=row['human'], is_ai=row['ai_is_ai_player'], ai_enabled=row['ai_enabled'],
            difficulty=row.get('ai_difficulty')))
    roles = dict(players=players)
    verify_roles(roles)
    return roles


def read_raw_shared(path, *, cap, helper=None):
    """Actual SHARE7 same-FD bytes; the helper is root test injectable, not QA."""
    path = Path(path)
    require(type(cap) is int and 0 < cap <= MAX_ACK_BYTES, 'finite callback read budget')
    if helper is None:
        require(hashlib.sha256(FILE_HELPER.read_bytes()).hexdigest() == FILE_HELPER_SHA, 'frozen OS reader source SHA')
        spec = importlib.util.spec_from_file_location('private_diagnostic_shared_reader', FILE_HELPER)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
    helper.safe_path(path, DATA/'production_diagnostics')
    k = helper.kernel_api()
    handle = helper.open_shared(k, path)
    try:
        before = helper.file_info(k, handle, path)
        require(before['bytes'] <= cap and before['links'] == before['standard_links'] == 1 and
                not before['reparse'] and not before['delete_pending'], 'bounded original private callback object')
        class ExactReadBudget:
            remaining = before['bytes']
            def require(self, count):
                require(type(count) is int and 0 <= count <= self.remaining, 'exact held-object read budget')
            def consume(self, count):
                self.require(count)
                self.remaining -= count
        digest, size, raw = helper.handle_hash(k, handle, before['bytes'], collect=True,
                                             metadata_meter=ExactReadBudget())
        require(size == before['bytes'] and helper.file_info(k, handle, path) == before,
                'callback object changed during same-FD read')
        other = helper.open_shared(k, path)
        try:
            require(helper.file_info(k, other, path) == before, 'callback path changed after same-FD read')
        finally:
            helper.checked(k.CloseHandle(other))
        return raw, dict(path=str(path), sha256=digest, file=before,
                         original_same_FD_SHARE7_stable=True)
    finally:
        helper.checked(k.CloseHandle(handle))


def finite_remaining(deadline, now):
    require(type(deadline) in (int, float) and math.isfinite(deadline) and
            type(now) in (int, float) and math.isfinite(now) and deadline > now,
            'finite private query deadline')
    return min(5.0, float(deadline-now))


class BoundedDiagnosticAckReader:
    """Private-channel mixin: every send-loop ACK read has an OS byte bound.

    It replaces the retained read_ack before the first send, and keeps a
    separate cumulative 16 MiB/256-attempt query budget, including stale ACKs.
    An unavailable ACK can wait within that budget; malformed/replaced or
    oversized objects fail closed. No fallback to Path.read_text is allowed.
    This still authenticates no native process and contains no launch path.
    """
    def begin_ack_query(self):
        self._ack_query_remaining = 16*1024*1024
        self._ack_query_attempts = 0
        self._matched_original_ack_sha256 = None

    def read_ack(self):
        from types import SimpleNamespace
        require(hasattr(self, '_ack_query_remaining'), 'bounded query not begun')
        self._ack_query_attempts += 1
        require(self._ack_query_attempts <= 256 and self._ack_query_remaining > 0,
                'finite cumulative ACK read budget exhausted')
        reader = self._raw_reader or read_raw_shared
        try:
            raw, ref = reader(self.ack_path, cap=min(MAX_ACK_BYTES, self._ack_query_remaining))
        except FileNotFoundError:
            return None
        require(type(raw) is bytes and 0 < len(raw) <= min(MAX_ACK_BYTES, self._ack_query_remaining)
                and ref.get('original_same_FD_SHARE7_stable') is True and
                ref.get('sha256') == hashlib.sha256(raw).hexdigest(), 'bounded original ACK object')
        self._ack_query_remaining -= len(raw)
        line = raw[:-2] if raw.endswith(b'\r\n') else raw[:-1] if raw.endswith(b'\n') else raw
        if line.startswith(b'\xef\xbb\xbf'): line = line[3:]
        require(b'\r' not in line and b'\n' not in line, 'single original ACK envelope')
        fields = line.split(b'|', 2)
        require(len(fields) == 3 and fields[0].isdigit()
                and len(fields[0]) <= 24, 'bounded ACK sequence')
        sequence = int(fields[0])
        require(fields[0] == str(sequence).encode('ascii'), 'canonical ACK sequence')
        status = fields[1].decode('ascii')
        require((sequence == 0 and status == 'ready') or
                (sequence > 0 and status in ('ok','error','timeout','cancelled')),
                'canonical initialization-ready or request ACK status')
        if sequence > 0 and sequence == self._sequence:
            self._matched_original_ack_sha256 = ref['sha256']
        return SimpleNamespace(sequence=sequence, status=status, message=fields[2].decode('utf-8'),
                               ok=status=='ok')


def make_bounded_cost_channel(plan, scar_channel, *, token, raw_reader=None):
    """Construct a private channel; no query, file write or native launch.

    The reviewed runner must pin the supplied retained module first. Existing
    channel classes and their global methods are never mutated.
    """
    paths = verify_plan(plan)
    require(type(token) is str and token and len(token)<=256 and
            not any(c in token for c in ';|\r\n'), 'registered private episode')
    class PrivateCostChannel(BoundedDiagnosticAckReader, scar_channel.CapabilityScarChannel):
        def send(self, command, **kwargs):
            require(command == 'GET_VISIBILITY' and kwargs.get('target_id') == 1003 and
                    kwargs.get('blueprint') == '0.0,0.0,0.0' and
                    set(kwargs) == {'target_id','blueprint','timeout'}, 'diagnostic OWN query only')
            return super().send(command, **kwargs)
    channel = PrivateCostChannel(paths['engine'], runtime_dir=str(Path(paths['command']).parent),
                                 ack_path=paths['ack'], session_token=token)
    channel._raw_reader = raw_reader
    channel.begin_ack_query()
    return channel


def read_original_roles(plan, *, token, minimum_write_time, parser, raw_reader=read_raw_shared):
    """Use the original bounded private observer file, never a None fallback."""
    paths = verify_plan(plan)
    require(type(minimum_write_time) in (int, float) and math.isfinite(minimum_write_time) and
            minimum_write_time > 0, 'external authenticated episode start time')
    raw, ref = raw_reader(paths['observer_status'], cap=256*1024)
    require(ref.get('original_same_FD_SHARE7_stable') is True, 'original bounded roster read required')
    written = ref['file']['last_write_filetime']/10000000-11644473600
    require(written >= minimum_write_time, 'observer file predates owned episode')
    evidence = parser(raw.decode('utf-8-sig'), status_path=paths['observer_status'], mtime=written)
    require(evidence is not None and evidence.token == token and type(evidence.sequence) is int and
            evidence.sequence >= 5 and evidence.mode_ready is True, 'actual registered live observer unavailable')
    return dict(actual_roles=normalize_roles(evidence), original_observer_file=ref,
                registered_token=token, native_sequence=evidence.sequence,
                native_authentication_by_component=False)


def query_OWN_cost_callback(plan, bundle, *, channel, token, authenticate, world_stamp,
                            observe_roles, deadline, monotonic=time.monotonic, raw_reader=read_raw_shared):
    """Exactly GET_VISIBILITY/OWN, then preserve the original ACK file envelope.

    authenticate must verify the retained original native process HANDLE, job,
    loaded DLLs, current argv/birth/source. This component cannot prove it.
    world_stamp must read only the authenticated native game's state/tick/clock.
    Return all three from the original verified caller; this component supplies
    no clock from host time, tick conversion, callback payload or requested args.
    The retained GET_VISIBILITY callback also runs its existing legal FOW census.
    Its census payload is not consumed for cost availability; no hidden-state
    sampler, production order or scalar memory reader is added.
    """
    paths = verify_plan(plan)
    require(isinstance(channel, BoundedDiagnosticAckReader),
            'private bounded ACK channel required before any send')
    channel.begin_ack_query()
    require(bundle.get('paths') == paths and bundle.get('diagnostic_id') == plan['diagnostic_id'], 'bound source bundle')
    require(type(token) is str and token and len(token) <= 256 and
            not any(x in token for x in ';|\r\n'), 'actual registered episode token')
    for name, key in [('command_path', 'command'), ('ack_path', 'ack'), ('runtime_dir', None)]:
        expected = paths[key] if key else str(Path(paths['command']).parent)
        require(canonical(str(getattr(channel, name))) == canonical(expected), 'private transport path: '+name)
    require(channel.expected_session_token == token, 'registered channel token')
    original = authenticate()
    bound = identity_key(original, plan)
    role_record = observe_roles()
    require(type(role_record) is dict and role_record.get('registered_token') == token and
            type(role_record.get('original_observer_file')) is dict and
            role_record['original_observer_file'].get('original_same_FD_SHARE7_stable') is True,
            'bounded original observer/episode binding required before OWN query')
    verify_roles(role_record.get('actual_roles'))
    before_state, start_tick, start_clock = world_stamp()
    require(type(before_state) is int and before_state == 0 and type(start_tick) is int and start_tick > 0,
            'live authenticated native query-start stamp')
    require(type(start_clock) in (int,float) and math.isfinite(start_clock) and start_clock >= 0,
            'authenticated observed native query-start clock')
    sequence = channel._sequence
    require(type(sequence) is int and sequence > 0, 'original channel sequence')
    # A nonempty visibility point triggers the read-only OWN callback wrapper.
    # Its visibility answer is not used to expose entities or establish costs.
    ack = channel.send('GET_VISIBILITY', target_id=1003, blueprint='0.0,0.0,0.0',
                       timeout=finite_remaining(deadline, monotonic()))
    require(type(ack.sequence) is int and ack.sequence == sequence+1 and channel._sequence == ack.sequence,
            'original submitted request sequence changed')
    raw, ref = raw_reader(paths['ack'], cap=MAX_ACK_BYTES)
    require(channel._matched_original_ack_sha256 == ref['sha256'],
            'original matching ACK changed after bounded send read')
    after_state, completed_tick, completed_clock = world_stamp()
    require(type(after_state) is int and after_state == 0 and type(completed_tick) is int and
            completed_tick >= start_tick, 'live authenticated native query-completion stamp')
    require(type(completed_clock) in (int,float) and math.isfinite(completed_clock) and
            completed_clock >= start_clock, 'authenticated observed native query-completion clock')
    require(identity_key(authenticate(), plan) == bound, 'native lifetime changed during original ACK read')
    finite_remaining(deadline, monotonic())
    receipt = decode_original_ack_file(raw, original_ack_file_sha256=ref['sha256'],
        request_sequence=ack.sequence, source_sha256=plan['source_callback_binding_sha256'], owner=1003,
        token=token, query_started_tick=start_tick, query_completed_tick=completed_tick,
        blueprints=bundle['blueprints'], native_pid=bound[0], native_create_time=bound[1],
        query_started_game_time=start_clock, query_completed_game_time=completed_clock)
    require(ref.get('original_same_FD_SHARE7_stable') is True, 'original OS read receipt unavailable')
    return dict(native_identity_key=bound, ack_path=paths['ack'], original_ack_bytes=raw,
        original_ack_sha256=ref['sha256'], original_ack_same_FD_SHARE7_stable=True,
        original_ACK_file=ref, request_sequence=ack.sequence,
        query_started_tick=start_tick, query_completed_tick=completed_tick,
        query_started_game_time=start_clock, query_completed_game_time=completed_clock,
        original_roster=role_record,
        decoded_diagnostic_receipt=receipt, native_authentication_by_component=False)
