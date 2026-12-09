"""Inspect research and skill evidence separately from acknowledged intent."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from .analyze_model_test import analyze
from .compact import write_json,sha
from .catalogue import ArmyCatalogue


def inspect(root):
    root=Path(root);base=analyze(root);catalogue=ArmyCatalogue()
    samples=[json.loads(line) for line in (root/'CALLBACKS_V90.jsonl').read_bytes().splitlines()]
    events=[json.loads(line) for line in (root/'MODEL_ACTIONS.jsonl').read_bytes().splitlines()]
    commands=[e for e in events if e['kind']=='model_command_ack'];skill_evidence=[];research=[]
    for event in commands:
        d=event['prediction'];op=d['opcode'];symbol=d.get('argument_symbol')
        if op not in (13,15,45,48,86,89):continue
        before=[s for s in samples if s['row']['sample_completed_world_ticks']<=event['completed_tick']]
        if not before:continue
        prior=before[-1]['row'];game_time=prior['own_auxiliary']['game_time']
        after=[s['row'] for s in samples if s['after']>event['at'] and
            0<s['row']['own_auxiliary']['game_time']-game_time<=12]
        bp=catalogue.symbols.get(symbol);name=Path(bp).stem if bp else None
        if op in (15,45,89):
            queue_matches=[]
            for row in after:
                prod=row['own_auxiliary']['player_information']['domains'].get('own_production',{})
                queues=prod.get('queues',[])
                if isinstance(queues,dict):queues=list(queues.values())
                for q in queues:
                    if not isinstance(q,dict) or q.get('actor_id')!=d['actor_id']:continue
                    for item in q.get('queue',[]):
                        if item.get('blueprint')==name:
                            queue_matches.append(dict(tick=row['sample_completed_world_ticks'],queue_item=item))
            research.append(dict(symbol=symbol,actor=d['actor_id'],command_at=event['at'],
                observed_research_queue=queue_matches,completed_research_proved=False))
            continue
        rules=catalogue.data['entries'].get(bp,{}).get('authored_rules',{}).get('ability_bag',{})
        cost=rules.get('cost',{});prior_money=prior.get('resources',{})
        deltas={k:min((r['resources'][k]-v for r in after if k in r.get('resources',{})),default=None)
            for k,v in prior_money.items()}
        # Health comparison includes only entities visible in both observations.
        # A disappearing unit is not a confirmed death, and ordinary weapon fire
        # can cause the same damage. Keep that causal uncertainty explicit.
        visible_before={e['id']:e for e in prior['entities'] if e.get('visible') and e.get('owner_id') not in (None,event['action']['player_id'])}
        health_changes=[]
        for row in after:
            for e in row['entities']:
                p=visible_before.get(e['id'])
                if not p or not e.get('visible') or not isinstance(p.get('health'),(int,float)) or not isinstance(e.get('health'),(int,float)):continue
                if e['health']<p['health']:
                    health_changes.append(dict(entity=e['id'],before=p['health'],after=e['health'],tick=row['sample_completed_world_ticks']))
        skill_evidence.append(dict(symbol=symbol,actor=d['actor_id'],target_kind=d['target_kind'],
            target_id=d.get('target_id'),position=d.get('position'),command_at=event['at'],
            authored_cost=cost,minimum_resource_deltas_12_game_seconds=deltas,
            visible_enemy_health_changes=health_changes,
            skill_release_proved=False,exclusive_skill_damage_proved=False,
            limit='Resource/health changes are correlations; ACK and timing alone do not establish skill execution or exclusive damage.'))
    report=dict(schema='model_research_skill_evidence_v2',research_orders=research,skill_orders=skill_evidence,
        research_queue_seen=sum(bool(x['observed_research_queue']) for x in research),
        input_and_command_sources={n:sha(root/n) for n in ('MODEL_ACTIONS.jsonl','CALLBACKS_V90.jsonl')},
        basic_production_and_combat_observed=base['basic_production_and_combat_observed'],
        all_data_retained=True,technology_and_skill_mastery_proved=False)
    write_json(root/'RESEARCH_SKILL_EVIDENCE.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();print(json.dumps(inspect(a.root)))
