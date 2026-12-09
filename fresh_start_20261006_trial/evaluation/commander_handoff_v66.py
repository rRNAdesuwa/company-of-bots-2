"""Read-only readiness/diagnosis for normally equipped commander handoff.

The retained reader's misleading `category_i32` field is the low signed DWORD
of a field conditionally serialized as locationID. Its enum/ownership meaning
is NOT inferred. We only compare that observed integer with the retail export
predicate already verified byte-for-byte in the predecessor's file audit.
No cache, account, inventory, roster or player state can be written here.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

# Raw constants from retail RVA 0x1f39500. -1 has an explicit earlier rejection.
EXPORT_LOW_DWORDS = frozenset((9, 3, 4, 2, 8, 5, 6, 10))


def require(value, message):
    if not value:
        raise ValueError(message)


def inspect(snapshot, *, own_player_id=None):
    managers=snapshot['inventory_managers']
    inventory=[m for m in managers if 'server_items' in m]
    loadouts=[m for m in managers if 'cached_loadouts' in m]
    require(len(inventory)==len(loadouts)==1,'ambiguous inventory/loadout manager')
    inventory,loadouts=inventory[0],loadouts[0]
    require(inventory['server_item_vector_stable'] is True and loadouts['map_header_stable'] is True,
            'unstable frontend read bracket')
    require(inventory['native_functions_invoked']==0,'read-only inventory observation required')
    active=[r for r in loadouts['cached_loadouts'] if r['active_key_match']]
    require(len(active)==1 and loadouts['active_loadout_key_raw']==[0,1],'current Soviet loadout required')
    owned={}
    for item in inventory['server_items']:
        require(item['embedded_definition']['matches_registry_key'] is True,'definition disagreement')
        key=(1,item['definition']['native_type'],item['instance_value'])
        require(key not in owned,'duplicate native item identity')
        owned[key]=item
    commanders=[]
    for identifier in active[0]['identifiers_raw']:
        if (identifier['kind_raw'],identifier['item_type_raw'])!=(1,2):
            continue
        key=(1,2,identifier['value_raw']);item=owned.get(key)
        low=None if item is None else item['session_filter_fields_raw']['category_i32']
        commanders.append(dict(slot=identifier['slot'],instance=identifier['value_raw'],
            definition=None if item is None else item['definition']['registry_key_i64'],
            retained_reader_location_low_i32=low,
            matches_static_export_integer_filter=low in EXPORT_LOW_DWORDS,
            full_location_u64_known=False,location_enum_or_entitlement_meaning='unknown'))
    complete=len(commanders)==3 and all(c['definition'] is not None for c in commanders)
    target=sum(c['definition']==5575 for c in commanders)==1
    export_compatible=complete and all(c['matches_static_export_integer_filter'] for c in commanders)
    session=inventory['session_inventory_map']
    require(session['map_stable'] and session['head_stable'],'unstable session map read bracket')
    players=session['players']
    if own_player_id is not None:
        # Session inventory keys are platform/participant identities, not the
        # in-match player ID. Preserve that distinction; use the reader's
        # explicit local-participant hash comparison, never numeric guessing.
        players=[p for p in players if 'local_participant_2c0' in p['matches_identity_labels']]
    require(all(p['node_stable'] and p['vector_stable'] for p in players),'unstable session inventory vector')
    exported={(i['instance_value'],i['definition_key_i64']) for p in players for i in p['items']}
    for commander in commanders:
        commander['present_in_session_inventory']=(commander['instance'],commander['definition']) in exported
    setup=snapshot['session_setup_frontend']
    require(setup['global_stable'] and setup['setup_header_stable'],'unstable session setup bracket')
    own=[] if own_player_id is None else [p for p in setup['players'] if p['player_id']==own_player_id]
    wrappers=own[0]['commander_wrapper_header_raw'] if len(own)==1 else []
    wrapper_ids=[(x['kind'],x['item_type']) for x in wrappers]
    return dict(schema='commander_handoff_readiness_v66',commanders=commanders,
        current_cached_5575_present=complete and target,
        prebootstrap_cached_identifiers_match_static_export_predicate=complete and target and export_compatible,
        missing_from_session=[c['slot'] for c in commanders if not c['present_in_session_inventory']],
        session_inventory_players=len(players),session_inventory_items=len(exported),
        session_inventory_identity='retained local_participant_2c0 hash match; not in-match player ID',
        own_setup_wrapper_kind_and_type=wrapper_ids,
        all_own_wrappers_empty=bool(wrapper_ids) and all(pair==(0,0) for pair in wrapper_ids),
        conditional_filter_rejection_slots=[c['slot'] for c in commanders if not c['matches_static_export_integer_filter']],
        category_label_is_not_an_enum=True,actual_export_branch_execution_proved=False,
        native_OWN_activation_proved=False,entitlement_or_ownership_proved=False,
        account_switch_required=False,model_input=False,state_written=False)


def prebootstrap_diagnostic(snapshot):
    """Observe the predicate without blocking the normal export-time refresh.

    The export entry refreshes native inventory before it scans the integer
    field. A pre-match value alone is not proof of its value after refresh.
    """
    result=inspect(snapshot)
    result.update(normal_export_time_refresh_still_required=True,
                  pre_match_predicate_is_not_a_bootstrap_or_ownership_gate=True)
    return result


def diagnose_report(report_path):
    report_path=Path(report_path)
    report=json.loads(report_path.read_bytes())
    result=dict(schema='retained_commander_handoff_diagnosis_v66',report=str(report_path),
        report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),phases={})
    own=report.get('roles',{}).get('model_player_id')
    for key in ('pre_match_frontend','post_bootstrap_frontend','post_failure_frontend'):
        if key not in report:
            continue
        meta=report[key];path=Path(meta['snapshot']);raw=path.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==meta['snapshot_sha256'],'retained snapshot SHA changed')
        snapshot=json.loads(raw)
        phase=inspect(snapshot,own_player_id=None if key=='pre_match_frontend' else own)
        phase['snapshot']=str(path);phase['snapshot_sha256']=meta['snapshot_sha256']
        result['phases'][key]=phase
    after=result['phases'].get('post_bootstrap_frontend',{})
    result.update(handoff_gap_before_selection=after.get('all_own_wrappers_empty') is True and
        len(after.get('missing_from_session',[]))==3,
        retained_failure=report.get('failure'),
        root_cause_of_zero_location_or_missing_export='not established by retained snapshots',
        native_launches=0,native_or_account_state_changes=0,
        corrective_trial='Stage exact existing native catalogs before a fresh private launch, retain ordinary account and export-time refresh, compare pre/post predicate and actual OWN activation. Pre-match predicate alone must not block normal refresh. No invented location/roster/upgrade values.')
    return result
