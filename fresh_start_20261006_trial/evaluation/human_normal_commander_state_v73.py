"""Describe an actually empty normal commander roster without a fake unlock.

This reads retained per-process diagnostics only. It neither selects a
commander nor modifies inventory. The former fixed-5575 activation failure is
preserved; a standard army game is a separate valid configuration.
"""
from pathlib import Path
import hashlib
import json
import re


def require(ok, why):
    if not ok:
        raise ValueError(why)


def normal_commander_state(*, bridge_log, frontend_snapshot, observer, pid, legacy_failure=None):
    log_path, frontend_path = Path(bridge_log), Path(frontend_snapshot)
    require(log_path.name == 'coh2_frame_bridge_' + str(pid) + '.log', 'commander log PID filename')
    raw = log_path.read_bytes(); front_raw = frontend_path.read_bytes(); front = json.loads(front_raw)
    require(front.get('pid') == pid, 'commander frontend/native PID differs')
    groups = []; current = None
    for line_number, line in enumerate(raw.decode('utf8', errors='strict').splitlines(), 1):
        match = re.search(r'\[(\d+)\] owned commander request queued=1 player_id=(\d+)', line)
        if match:
            current = dict(native_monotonic_ms=int(match[1]), observer=int(match[2]), slots=[],
                           lines=[line_number], rejected_no_target=False)
            groups.append(current)
            continue
        match = re.search(r'owned commander slot=(\d+) empty', line)
        if match and current is not None:
            current['slots'].append(int(match[1])); current['lines'].append(line_number)
        if 'owned commander rejected: target not unique in actual three-slot roster matches=0' in line and current is not None:
            current['rejected_no_target'] = True; current['lines'].append(line_number)
        if current is not None and ('owned commander roster player_id=' in line or
                                    'owned commander normal command submitted' in line or
                                    'owned commander already selected' in line):
            current['nonempty_or_selected'] = True
    mine = [g for g in groups if g['observer'] == observer]
    require(mine, 'no observed own native commander roster')
    last = mine[-1]
    require(last['slots'] == [0,1,2] and last['rejected_no_target'] and
            not last.get('nonempty_or_selected'), 'latest own commander roster is not proved fully empty')
    inventories = []
    for index, manager in enumerate(front.get('inventory_managers', [])):
        record = manager.get('session_inventory_map')
        if record is not None:
            inventories.append(dict(manager_index=index, count=record.get('count'),
                map_stable=record.get('map_stable'), head_stable=record.get('head_stable'),
                players_count=len(record.get('players', [])),
                frontend_not_live_roster=True))
    return dict(schema='normal_commander_state_v73', observer=observer, pid=pid,
        mode='standard_without_commander', observed_commander_slots=[None,None,None],
        observed_available_commander_count=0, normal_commander_selection_available=False,
        selected_commander_activation_proved=False, fixed_5575_required=False,
        guards_or_other_commander_unlocks_inferred=False, standard_army_remains_available=True,
        roster_observation=last, observation_kind='last_observed_actual_owned_native_roster',
        frontend_session_inventory= inventories, frontend_cache_is_not_roster_proof=True,
        previous_fixed_target_failure=legacy_failure, previous_failure_reclassified_as_success=False,
        evidence=dict(log_path=str(log_path),log_sha256=hashlib.sha256(raw).hexdigest(),
            log_bytes=len(raw),frontend_path=str(frontend_path),frontend_sha256=hashlib.sha256(front_raw).hexdigest(),
            source_scope='own normal commander loadout only'),
        account_or_inventory_modified=False, game_commands_sent=0,
        training_input_admission_is_separate=True)
