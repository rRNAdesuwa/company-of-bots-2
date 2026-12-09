"""Undeployed finite diagnostic backend plan; no process or filesystem control.

Input staging receipts describe prior root checks. This pure plan does not
authenticate current FileIDs, native processes, roles, ACKs or frame stamps.
The future runner must recheck them while holding its private OS lease.
"""
from __future__ import annotations
from pathlib import PureWindowsPath
import re

from .production_diagnostic_bundle_candidate_v2 import private_layout

TOOLCHAIN = PureWindowsPath('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')
HOOK = (TOOLCHAIN/'native_hook/build_loop/bin/Release/coh2_player_bridge.dll').as_posix()
HOOK_SHA = '6b3f58b6646b482a7083e226ee3124c043786c126b386802deb537fc30d94b71'
PRIVATE_FILES = ('engine/Coh2Battle.exe', 'engine/steam_api64.dll', 'engine/RelicCoH2.module',
                 'battle_observer.scar', 'authorization.json', 'manifest.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(path):
    require(type(path) is str and path, 'path required')
    p = PureWindowsPath(path)
    require(p.is_absolute() and '..' not in p.parts, 'absolute non-traversing Windows path required')
    return p.as_posix().casefold()


def digest(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value), 'explicit SHA required')
    return value


def prepare_backend_plan(bundle, staging):
    require(type(bundle) is dict and type(staging) is dict, 'bound source and staging receipts required')
    require(bundle.get('schema') == 'production_cost_diagnostic_bundle_candidate_v2', 'V2 serialized source required')
    layout = private_layout(bundle.get('diagnostic_id'))
    require(bundle.get('paths') == layout, 'exact private namespace required')
    require(staging.get('stage') == 'STAGED_NOT_LAUNCHED_NOT_READY_NOT_DEPLOYED'
            and type(staging.get('native_launch_count')) is int and staging.get('native_launch_count') == 0 and staging.get('SOURCE_READY') is False,
            'unlaunched diagnostic candidate required')
    require(staging.get('availability_proven') is False and staging.get('training_eligible') is False,
            'diagnostic must stay excluded from learning')
    manifest = staging.get('private_manifest')
    require(type(manifest) is dict, 'private staging manifest required')
    for key in ('engine', 'user_data', 'scar', 'authorization'):
        require(canonical(manifest.get(key)) == canonical(layout[key]), 'private staging path mismatch: '+key)
    require(digest(manifest.get('scar_sha256')) == digest(bundle.get('staged_scar_sha256')), 'serialized SCAR SHA mismatch')
    files = staging.get('private_mutable_files')
    require(type(files) is list and len(files) == len(PRIVATE_FILES), 'complete mutable file receipt set required')
    expected = {canonical((PureWindowsPath(layout['instance'])/rel).as_posix()) for rel in PRIVATE_FILES}
    observed = []
    identities = set()
    for item in files:
        require(type(item) is dict, 'mutable file receipt required')
        observed.append(canonical(item.get('path')))
        digest(item.get('sha256'))
        info = item.get('file')
        require(type(info) is dict and info.get('reparse') is False
                and info.get('links') == 1 and info.get('standard_links') == 1
                and info.get('delete_pending') is False, 'private original file required')
        identity = (info.get('volume_serial'), info.get('file_id'))
        require(type(identity[0]) is int and type(identity[1]) is str and identity[1], 'FileID required')
        require(identity not in identities, 'mutable FileID alias')
        identities.add(identity)
    require(len(set(observed)) == len(observed) and set(observed) == expected, 'mutable paths missing, aliased or replaced')
    for key, rel in [('battle_sha256', 'engine/Coh2Battle.exe'), ('scar_sha256', 'battle_observer.scar')]:
        path = canonical((PureWindowsPath(layout['instance'])/rel).as_posix())
        require(next(x['sha256'] for x in files if canonical(x['path']) == path) == digest(manifest.get(key)), 'manifest/file digest mismatch')
    return {
        'schema': 'finite_owned_production_cost_backend_plan_candidate_v2',
        'stage': 'PLAN_ONLY_NOT_READY_NOT_LAUNCHED', 'diagnostic_id': bundle['diagnostic_id'],
        'instance': layout, 'source_callback_binding_sha256': digest(bundle.get('diagnostic_sources_sha256')),
        'staged_scar_sha256': bundle['staged_scar_sha256'],
        'adapter_configuration': {
            'policy_path': layout['authorization'], 'hook_dll': HOOK, 'expected_hook_sha256': HOOK_SHA,
            'arguments': ['-multiple_instances', '-userdir', layout['user_data'], '-window', '-nomovies', '-refresh', '60'],
            'launch_via_steam': False, 'control_pipe_prefix': 'COH2AILAB_LOOP_CTL_',
            'session_scar_path': layout['scar'], 'expected_session_scar_sha256': bundle['staged_scar_sha256'],
            'user_data_root': layout['user_data'], 'game_module_name': 'Coh2Battle.exe',
            'capability_session_observer': True, 'session_loop': True, 'isolate_game_desktop': True,
            'visibility_probe_enabled': False, 'hide_game_window': False,
        },
        'channel_configuration': {'game_root': layout['engine'],
            'runtime_dir': (PureWindowsPath(layout['command']).parent).as_posix(),
            'ack_path': layout['ack'], 'session_token': 'REQUIRE_ACTUAL_REGISTERED_NATIVE_EPISODE_TOKEN'},
        'request': {'map': 'across_the_rhine_2v2', 'tickets': 500, 'fog_of_war': 'standard',
            'starting_positions': 'fixed', 'starting_resources': 'standard', 'speed_request': 16.0,
            'actual_speed': 'UNKNOWN', 'show_status_console': False, 'slots': [
                {'index': 1, 'kind': 'player', 'race': 'soviet', 'team': 1, 'human_control_enabled': True},
                {'index': 2, 'kind': 'computer', 'race': 'german', 'team': 2, 'difficulty': 'easy'},
                *[{'index': i, 'kind': 'empty'} for i in range(3, 9)]],
            'source_config_renderer': 'private_function_globals_copy_render_trial_session_config_lua',
            'actual_roles_verified': False},
        'lifetime': {'bootstrap_attempts': 1, 'bootstrap_timeout_seconds': 180,
            'total_seconds': 240, 'max_callback_queries': 3, 'max_ACK_bytes_per_query': 5*1024*1024,
            'raw_source_payload_bytes_per_query': 65536, 'lease': layout['lease'],
            'production_orders_allowed': False, 'bootstrap_restart_allowed': False,
            'cleanup': 'only exact owned adapter session; retain FAILED and require native/child disappearance, all private handles and lease closure'},
        'launch_gates': ['independent_SHA_bound_QA_and_new_runner_READY',
            'current_source_DLL_authorization_and_all_private_FileIDs_rechecked',
            'private_OS_lease_held_and_no_existing_or_unqueryable_related_owner',
            'exact_native_pid_birth_executable_argv_loaded_DLLs_after_launch',
            'actual_OWN_human_Soviet_AI_off_and_German_Easy_roster_before_query',
            'no_None_players_dereference_no_roster_fallback',
            'explicit_ACK_path_original_raw_bytes_request_sequence_and_episode_token',
            'actual_completed_frame_stamps_or_UNKNOWN_no_fabricated_action_tick'],
        'availability_proven': False, 'runtime_cost_components': 'UNKNOWN',
        'menu_and_prerequisites': 'UNKNOWN', 'queue_to_matched_spawn': 'UNKNOWN',
        'training_eligible': False, 'native_launch_count': 0,
        'current_OS_identity_or_isolation_authenticated_by_plan': False,
    }
