"""Actual effects and unknown attribution, distinct from ACK/intent counts."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from .compact import write_json,sha
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import verify_roles

def analyze(root):
    root=Path(root);result=json.loads((root/'RESULT.json').read_bytes());owner=result['roles']['model_player_id']
    first=last=None;initial_ids=set();initial_squads=set();births={};squad_births={};counter_first={};counter_last={}
    displacement={};first_positions={};callbacks=0;army=Counter()
    for line in (root/'CALLBACKS_V90.jsonl').read_bytes().splitlines():
        sample=json.loads(line);row=sample['row'];aux=row['own_auxiliary'];callbacks+=1
        entities={e['id']:e for e in row['entities'] if e.get('owner_id')==owner}
        squads={s['id']:s for s in aux['squads']}
        stats=aux['player_information']['domains'].get('own_battle_statistics',{}).get('counters',{})
        current={k:v['value'] for k,v in stats.items() if v.get('available') and isinstance(v.get('value'),(int,float))}
        if first is None:
            first=row;initial_ids=set(entities);initial_squads=set(squads);counter_first=current
        for key,e in entities.items():
            if key not in initial_ids and key not in births:births[key]=dict(blueprint=e['blueprint'],at_game_time=aux['game_time'],kind=e.get('kind'))
        for key,s in squads.items():
            if key not in initial_squads and key not in squad_births:
                member_bps=sorted({entities[e]['blueprint'] for e in s['entity_ids'] if e in entities})
                squad_births[key]=dict(at_game_time=aux['game_time'],member_blueprints=member_bps)
            p=s.get('position')
            if isinstance(p,list) and len(p)==3:
                origin=first_positions.setdefault(key,p);distance=math.hypot(p[0]-origin[0],p[2]-origin[2])
                displacement[key]=max(displacement.get(key,0),distance)
        counter_last=current;last=row
    commands=[];unknown=[];effects=[];skills=Counter();intent=Counter()
    for line in (root/'MODEL_ACTIONS.jsonl').read_bytes().splitlines():
        event=json.loads(line);kind=event['kind']
        if kind=='model_command_ack':
            d=event['prediction'];intent[str(d['opcode'])]+=1
            if d['opcode'] in (13,48,86):skills[d.get('argument_symbol')]+=1
            commands.append(event)
        elif kind=='native_unconfirmed':unknown.append(event)
        elif kind=='observed_change':effects.append(event)
    tech={i:b for i,b in births.items() if any(('/'+n) in b['blueprint'] for n in ('barracks_mp','weapon_support_center_mp','motorpool_mp','tank_depot_mp'))}
    delta={k:counter_last[k]-v for k,v in counter_first.items() if k in counter_last}
    roles=verify_roles(result['actual_registered_players']);assert roles==result['roles']
    own=next(p for p in result['actual_registered_players'] if p['player_id']==owner)
    checks=dict(actual_model_human_ai_disabled=own['human'] is True and own['ai_enabled'] is False,easy_enemy_verified=True,
        model_issued_production=intent['3']>0,new_own_squads_observed=bool(squad_births),
        model_issued_technology_construction=intent['79']>0,new_technology_building_observed=bool(tech),
        model_issued_attack_or_attack_move=sum(intent[str(k)] for k in (43,47,52))>0,
        own_native_confirmed_kills=delta.get('Stats_SoldiersKilled',0)+delta.get('Stats_VehiclesKilled',0)>0,
        model_issued_skill=bool(skills),own_army_moved_from_start=sum(v>=20 for v in displacement.values())>=2)
    # Command-only skill proof is deliberately insufficient. Detailed skill
    # expenditure and impact must be correlated separately before claiming it.
    report=dict(callbacks=callbacks,checkpoint=result['checkpoint'],natural_terminal=result.get('terminal'),
        censored=result.get('censored',False),failure=result.get('failure'),checks=checks,
        basic_production_and_combat_observed=all(checks[k] for k in ('model_issued_production','new_own_squads_observed',
            'model_issued_attack_or_attack_move','own_native_confirmed_kills','own_army_moved_from_start')),
        kills_attributed_to_particular_model_order=False,
        technology_and_skill_mastery_proved=False,skill_effect_attribution='not_proved_by_ACK',
        new_technology_buildings=tech,new_own_squads=squad_births,own_entity_births=births,
        maximum_squad_displacements=displacement,own_native_counter_deltas=delta,
        acknowledged_opcodes=dict(intent),acknowledged_skills=dict(skills),native_unconfirmed=len(unknown),
        nonexclusive_observed_change_events=len(effects),data_retained=True,
        sources={name:sha(root/name) for name in ('RESULT.json','MODEL_ACTIONS.jsonl','CALLBACKS_V90.jsonl')})
    write_json(root/'BEHAVIOR_REVIEW.json',report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();print(json.dumps(analyze(a.root)))
