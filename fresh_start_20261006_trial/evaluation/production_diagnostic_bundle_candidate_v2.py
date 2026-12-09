"""Source-only cost diagnostic bundle compiler. No staging or game launch.

The manifest describes proposed private paths, not verified OS isolation.
Only a future authenticated, separately owned lifetime may use this bundle.
No ResourceAmount semantics, production availability or model mask is inferred.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PureWindowsPath
import re

CODE = Path('E:/work/Programming/Promoter_Game_training/fresh_start_20261006_trial')
DATA = PureWindowsPath('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial')
OLD = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')
GAME_ALIAS = 'E:/work/Programming/Promoter_Game_training/game/'
SOURCES = {
    'controlled_base': (CODE/'scar/public_vp_probe_v2/promoter_trial_combined.scar', 'ba2714e515f7e72d19dd5997f5f9cc6144893db0a3153c3f22e0d9924942c90c'),
    'full_actions': (OLD/'game_overlay/CoH2/Data/scar/promoter_full_action_extension.scar', '9cb65a7109b3f72abb10c7298a1bec2c78299fc5439db9cb919e8f168f2b3a83'),
    'construction': (CODE/'scar/tech_construction_v4.scar', 'e0dfdea0b5f0e79752084075013375000930c533e3686cd84c596673dca02a2b'),
    'cost_probe': (CODE/'scar/production_cost_shape_probe_v1.scar', 'ac6421b6b5d3f5d2455a7ada9ed559ca2a0a2152a4d53185391ca89fa8a9f57c'),
    'cost_callback': (CODE/'scar/production_cost_shape_callback_candidate_v1.scar', 'e2b377cf26acb1b9939cd439c2e7c0c923d108acf85a8737720afebbd0102573'),
}
ORDER = tuple(SOURCES)
MAX_SOURCE = 2 * 1024 * 1024


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def private_layout(diagnostic_id):
    if type(diagnostic_id) is not str or not re.fullmatch('[0-9a-f]{32}', diagnostic_id):
        raise ValueError('diagnostic UUID hex required')
    root = DATA/'production_diagnostics'/('diag_'+diagnostic_id)
    instance = root/'instance'
    engine, user = instance/'engine', instance/'user'
    return {key: value.as_posix() for key, value in {
        'root': root, 'instance': instance, 'engine': engine, 'user_data': user,
        'executable': engine/'Coh2Battle.exe', 'authorization': instance/'authorization.json',
        'manifest': instance/'manifest.json', 'scar': instance/'battle_observer.scar',
        'command': engine/'promoter_capability_runtime/command.txt',
        'session_config': engine/'promoter_capability_runtime/session_config.lua',
        'ack': user/'__promoter_capability_ack.txt',
        'observer_status': user/'__promoter_session_observer.txt',
        'report': root/'REPORT.json', 'lease': root/'diagnostic_owner.lock',
    }.items()}


def compile_bundle(diagnostic_id, blueprints, payloads, expected_pins):
    """Pure compiler; explicit payload/pins permit offline fixture testing."""
    layout = private_layout(diagnostic_id)
    if (type(blueprints) not in (list, tuple) or not 1 <= len(blueprints) <= 8
            or any(type(bp) is not str or not re.fullmatch('[a-z0-9_]{1,128}', bp) for bp in blueprints)
            or len(set(blueprints)) != len(blueprints)):
        raise ValueError('unique bounded blueprint names required')
    if set(payloads) != set(ORDER) or set(expected_pins) != set(ORDER):
        raise ValueError('complete exact source set required')
    refs = {}
    text = []
    for key in ORDER:
        raw = payloads[key]
        pin = expected_pins[key]
        if (type(raw) is not bytes or len(raw) > MAX_SOURCE or type(pin) is not str
                or not re.fullmatch('[0-9a-f]{64}', pin) or sha(raw) != pin):
            raise ValueError('source pin or bound mismatch: '+key)
        refs[key] = pin
        text.append(raw.decode('utf-8').replace('\r\n', '\n').replace('\r', '\n'))
    if text[0].count(GAME_ALIAS) != 2 or any(GAME_ALIAS in part for part in text[1:]):
        raise ValueError('unexpected source path aliases')
    if ('PROMOTER_CAPABILITY_COMMAND_PATH = "'+GAME_ALIAS+'promoter_capability_runtime/command.txt"' not in text[0]
            or 'PROMOTER_CAPABILITY_SESSION_CONFIG_PATH = "'+GAME_ALIAS+'promoter_capability_runtime/session_config.lua"' not in text[0]):
        raise ValueError('channel path alias contract changed')
    binding = sha(json.dumps(refs, sort_keys=True, separators=(',', ':')).encode('ascii'))
    text[0] = text[0].replace(GAME_ALIAS, layout['engine']+'/')
    install = '\nPromoterProduction_InstallCostShapeCallbackCandidate_v1({diagnostic_only=true,source_sha256="'+binding+'",blueprints={'
    install += ','.join('"'+bp+'"' for bp in blueprints)+'}})\n'
    scar = ('\n'.join(text)+install).encode('utf-8')
    if len(scar) > MAX_SOURCE:
        raise ValueError('combined source bound')
    manifest = {
        'schema': 'production_cost_diagnostic_bundle_candidate_v2',
        'stage': 'SOURCE_ONLY_NOT_STAGED_NOT_DEPLOYED', 'diagnostic_id': diagnostic_id,
        'paths': layout, 'source_pins': refs, 'diagnostic_sources_sha256': binding,
        'combined_scar_sha256': sha(scar), 'combined_scar_bytes': len(scar),
        'staged_scar_sha256': sha(scar.decode('utf-8').replace('\n', '\r\n').encode('utf-8')),
        'staged_serialization': 'pinned_battle_runtime_read_text_LF_then_Windows_write_text_CRLF',
        'blueprints': list(blueprints),
        'role_requirements': {'own_race': 'soviet', 'own_human': True, 'own_ai_enabled': False,
                              'own_is_ai': False, 'opponent_race': 'german', 'opponent_difficulty': 'easy'},
        'channel_requirements': {'ack_path_must_be_explicit': True,
            'native_pipe_prefix': 'COH2AILAB_LOOP_CTL_', 'native_pipe_suffix': 'authenticated_native_pid',
            'distinct_pipe_prefix_verified': False, 'same_prefix_requires_exact_pid_and_birth': True},
        'required_before_launch': ['independent_source_QA_and_READY', 'all_source_and_DLL_pins',
            'private_executable_userdir_source_and_channel_FileIDs', 'all_related_processes_queryable',
            'separate_OS_owner_lease_and_no_existing_instance_owner', 'no_current_eight_lane_path_or_FileID_alias',
            'finite_lifetime_and_cleanup_plan'],
        'required_before_using_callback': ['native_pid_birth_argv_executable_and_loaded_modules',
            'actual_OWN_AI_off_and_German_Easy_roster', 'source_token_sequence_original_ACK_bytes',
            'actual_completed_past_frame_stamps'],
        'actual_engine_staged': False, 'actual_native_query': False, 'OS_isolation_verified': False,
        'production_availability_proven': False, 'availability_mask': 'UNAVAILABLE',
        'runtime_cost_component_semantics': 'UNKNOWN', 'menu_and_prerequisites': 'UNKNOWN',
        'queue_to_matched_spawn': 'UNKNOWN', 'training_eligible': False,
    }
    return scar, manifest


def compile_pinned_bundle(diagnostic_id, blueprints):
    # Read only. This entry neither creates private instance files nor launches.
    payloads = {}
    for key, (path, pin) in SOURCES.items():
        with path.open('rb') as stream:
            payloads[key] = stream.read(MAX_SOURCE+1)
    return compile_bundle(diagnostic_id, blueprints, payloads,
                          {key: pin for key, (_, pin) in SOURCES.items()})
