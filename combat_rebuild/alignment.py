"""Full action families aligned to prior admitted input, with no opcode diet."""
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
from .compact import O,W,canonical,require,sha,write_json,read_frame,encode
from .catalogue import ArmyCatalogue
from .actions import demonstrated_parameters, DECODER, OPS
from .bindings import FrameReader
from ai_collect_data_v84 import load_wire_parser
from fresh_start_20261006_trial.evaluation.human_accessible_input_v65 import REQUIRED_DOMAINS


RELATION={3:'produce',13:'ability',15:'upgrade',45:'upgrade',48:'ability',79:'construct'}


def relevant_input_gaps(frame, actor):
    """All channels are represented; unknown unrelated menus do not erase orders.

    Global completeness remains false when it was false. Only authentic admitted
    facts enter the model, with their unknown/last-seen flags and original age.
    This verifies minimal actor evidence, not current execution legality.
    """
    gaps=[];coverage=frame.get('admission',{}).get('coverage_statuses',{})
    if set(coverage)!=set(REQUIRED_DOMAINS):gaps.append('input_domain_schema_incomplete')
    facts=frame.get('facts',[])
    current={(f['domain'],f['subject'],f['field']):f['value'] for f in facts if f['knowledge']=='current' and f['value'] is not None}
    for name in ('manpower','munition','fuel'):
        if ('economy_population','own_hud',name) not in current:gaps.append('own_resource_missing:'+name)
    if actor is not None:
        subject=actor['subject']
        if ('unit_health',subject,'health_fraction') not in current:gaps.append('actor_current_health_missing')
        if actor['kind']=='squad' and ('unit_members',subject,'remaining_models') not in current:gaps.append('actor_current_models_missing')
    return gaps


def admit_label(command, observations, frame, *, owner, validate, no_target, catalogue, max_age_ticks=128):
    index=bisect_left([r['completed_tick'] for r in observations],command['tick'])-1
    reasons=[]; label=None; decision=None
    if index<0: reasons.append('no_strictly_prior_input')
    else:
        require(frame is not None and frame['index']==index,'wrong causal frame')
        if command['tick']-frame['completed_tick']>max_age_ticks:reasons.append('prior_input_stale')
    try:
        parsed=validate(command,owner)
        if parsed is None:reasons.append('native_nonpolicy_opcode')
        else:
            op,kind,actor,parameters=parsed
            if op in no_target and parameters['target_kind']=='unknown':parameters=dict(parameters,target_kind='none')
            if op==44:
                # Shipped command.scar Cmd_ReinforceUnit lines 935-952 loops
                # count times, emitting one normal native command per iteration.
                # A REC record is one request, not an unknown bundled count.
                raw=bytes.fromhex(command['raw_command_hex'])
                if len(raw)==17 and command['cmd_sub_id']==19 and raw[12]==1:
                    parameters=dict(parameters,count=1,count_semantics='one_record_one_normal_reinforcement_request',
                        count_source_sha256='936703dac974f3a2bb9b58f86cf0736d54ade4d7665d56e5879c841b049eed4b')
            label=dict(opcode=op,actor_kind=kind,actor_id=actor,parameters=parameters)
            if op==79:
                # Native build order is player-owned, with explicit builder IDs.
                # The policy route controls a builder squad; keep both identities.
                label['native_player_actor_id']=actor
                builders=parameters.get('builder_squad_ids',[])
                if len(builders)!=1:reasons.append('multi_builder_set_not_yet_decoded')
                else:label.update(actor_id=builders[0],actor_kind=2)
            decision=demonstrated_parameters(label)
            if index>=0:
                candidates={(r['kind'],r['runtime_id']):r for r in frame['bindings']['candidates']}
                for r in frame['bindings']['candidates']:
                    if r['kind']=='point' and r['known_relation']=='public_point':candidates.setdefault(('entity',r['runtime_id']),r)
                ak=DECODER.actor_kind_for_opcode(op); actor=label['actor_id']
                own=candidates.get((ak,actor))
                reasons.extend(relevant_input_gaps(frame,own))
                if ak=='player':
                    if actor!=owner:reasons.append('wrong_player_owner')
                elif own is None or own['known_relation']!='own':reasons.append('actor_not_previously_observable_own')
                tk=parameters['target_kind']
                if tk in ('entity','squad'):
                    target=candidates.get((tk,parameters['target_id']))
                    if target is None or target['known_relation'] not in ('own','visible_foreign','public_point'):
                        reasons.append('target_not_in_prior_legal_input')
                symbol=parameters.get('argument_symbol')
                if symbol:
                    if symbol not in catalogue.symbols:reasons.append('blueprint_not_in_public_catalogue')
                    if op in RELATION and own is not None:
                        subject=own['subject']; static=frame['bindings']['static_blueprints'].get(subject,{})
                        bp=static.get('canonical_blueprint',own.get('blueprint'))
                        if not catalogue.permits(bp,RELATION[op],symbol):reasons.append('actor_blueprint_option_not_proved')
                    # Player upgrades/abilities need observed normal-menu identity;
                    # global public existence alone never grants a player skill.
                    if op in (86,89):reasons.append('player_menu_symbol_binding_pending')
    except (ValueError,KeyError,TypeError) as e: reasons.append('unproved_parameter: '+str(e))
    return dict(observation_index=None if index<0 else index,label=label,decision=decision,
        eligible=not reasons,reasons=reasons,action_tick=command['tick'],command_ordinal=command['ordinal'],
        global_input_complete=frame['input_complete'] if index>=0 else None,
        admission_contract='full_schema_explicit_unknowns_action_relevant_identity_v1',
        native_action_intent_not_execution_success=True)


def align(raw_output, compact_output):
    from promoter_coh2.replay_decoder import decode_replay
    raw_output=Path(raw_output); output=Path(compact_output)
    raw_result=json.loads((raw_output/'RAW_COLLECTION_RESULT.json').read_bytes())
    terminal=raw_result['terminal_replay']
    if isinstance(terminal,dict):terminal=terminal.get('path') or terminal.get('replay_path')
    replay_path=Path(terminal)
    digest=sha(replay_path); replay=decode_replay(replay_path,command_bytes=True)
    require(not replay.error and replay.payload_error_count==0 and replay.unknown_record_count==0,'original replay incomplete')
    start=json.loads((output/'START.json').read_bytes());owner=start['binding']['observer']
    observations=[json.loads(l) for l in (output/'INDEX.jsonl').read_bytes().splitlines()]
    # The only selection operation stream is retained separately; never label it.
    operations=raw_output/'COLLECTOR_UI_OPERATIONS_V90.jsonl'
    require(operations.exists(),'ordinary selection audit absent')
    for line in operations.read_bytes().splitlines():
        r=json.loads(line);require(r.get('tactical_label') is False,'collector operation not explicitly non-tactical')
        if r.get('kind')=='ordinary_ui_selection':require(r.get('simulation_commands_sent')==0,'collector tactical operation detected')
    validate,no_target,parser=load_wire_parser(W);catalogue=ArmyCatalogue();stats=Counter();ops=Counter();eligible=Counter();cached=None
    reader=FrameReader(output)
    with (output/'ALL_COMMANDS.jsonl').open('xb') as raw_stream,(output/'LABELS.jsonl').open('xb') as labels:
        for ordinal,c in enumerate(replay.commands):
            command=dict(ordinal=ordinal,tick=c.tick,player_id=c.player_id,cmd_type=c.cmd_type,
                cmd_sub_id=c.cmd_sub_id,subject_kind=c.subject_kind,subject_id=c.subject_id,raw_command_hex=c.bytes.hex())
            raw_stream.write(encode(command)+b'\n');stats['all_native_commands']+=1
            if c.player_id+1000!=owner:continue
            stats['owner_commands']+=1;ops[str(c.cmd_type)]+=1
            index=bisect_left([r['completed_tick'] for r in observations],c.tick)-1
            if index>=0 and (cached is None or cached['index']!=index):cached=reader.read(observations[index])
            label=admit_label(command,observations,cached,owner=owner,validate=validate,no_target=no_target,catalogue=catalogue)
            label['whole_game_split_key']=digest;labels.write(encode(label)+b'\n')
            if label['eligible']:eligible[str(c.cmd_type)]+=1
            else:stats.update('excluded:'+reason for reason in label['reasons'])
    require(sha(replay_path)==digest,'original replay changed')
    result=dict(whole_game_split_key=digest,replay=str(replay_path),counts=dict(stats),raw_opcode_counts=dict(ops),
        eligible_opcode_counts=dict(eligible),parser=parser,all_raw_commands_retained=True,
        collector_selection_labels=0,training_eligible=False,full_action_interface_opcodes=list(OPS))
    write_json(output/'ALIGNMENT.json',result); print(json.dumps(result));return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('raw_output');p.add_argument('compact_output');a=p.parse_args()
    align(a.raw_output,a.compact_output)
