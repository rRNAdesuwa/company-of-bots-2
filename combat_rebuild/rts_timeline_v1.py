"""Exhaustive observed-time RTS ledger; acknowledgements are never effects.

Every callback and decision is retained. Intervals between callbacks are explicit
unknown observation gaps. Correlated resource/health changes are not exclusive
damage, production or skill attribution.
"""
import json,math,time
from collections import Counter
from pathlib import Path
from .compact import encode,write_json


def number(value):
    return float(value) if type(value) in (int,float) and math.isfinite(value) else None


def snapshot(row):
    aux=row['own_auxiliary'];owner=aux['observer_player_id']
    entities={e['id']:e for e in row['entities']
              if e.get('owner_id')==owner or e.get('visible') is True}
    domains=aux.get('player_information',{}).get('domains',{})
    production=domains.get('own_production',{})
    bps={s['id']:s.get('blueprint') for s in production.get('squads',[])}
    squads={}
    for s in aux['squads']:
        ids=s.get('entity_ids');members=[entities.get(i) for i in ids] if ids is not None else []
        known=ids is not None and all(m is not None and number(m.get('health')) is not None for m in members)
        squads[str(s['id'])]=dict(blueprint=bps.get(s['id']),position=s.get('position'),
            entity_ids=ids,remaining_models=len(ids) if ids is not None else None,
            health=sum(m['health'] for m in members) if known else None,
            has_destination=s.get('has_destination'),destination=s.get('destination'))
    foreign={}
    for squad in aux.get('visible_squads',[]):
        ids=[i for i in squad.get('visible_entity_ids',[]) if i in entities]
        health=[number(entities[i].get('health')) for i in ids]
        foreign[str(squad['id'])]=dict(visible_member_ids=ids,
            observed_member_health=sum(health) if health and all(h is not None for h in health) else None,
            visible_member_count=len(ids),total_squad_health=None,total_remaining_models=None)
    counters=domains.get('own_battle_statistics',{}).get('counters',{})
    return dict(sequence=row['seq'],tick=row['sample_completed_world_ticks'],
        game_seconds=aux.get('game_time'),owner=owner,resources=aux.get('resources'),
        population=aux.get('resource_population'),vp=domains.get('public_vp'),
        counters={k:v.get('value') if v.get('available') is True else None for k,v in counters.items()},
        squads=squads,visible_foreign_squads=foreign,entities={str(k):{f:e.get(f) for f in
            ('owner_id','blueprint','kind','health','health_max','x','y','z','visible')} for k,e in entities.items()},
        production={k:production.get(k) for k in ('available','queues','squads','population','resources')},
        technology=domains.get('own_technology'),
        absent_squad_is_confirmed_death=False)


def deltas(before,after):
    out={}
    for name in ('resources','population','vp','counters','production','technology'):
        if before.get(name)!=after.get(name):out[name]=dict(before=before.get(name),after=after.get(name))
    for name in ('squads','entities','visible_foreign_squads'):
        old,new=before[name],after[name]
        changes={k:dict(before=old.get(k),after=new.get(k)) for k in old.keys()|new.keys() if old.get(k)!=new.get(k)}
        if changes:out[name]=changes
    return out


def action_effects(before,after,decision):
    """Action-linked observations, with the evidence boundary in every record."""
    events=[];actor=str(decision['actor_id']);op=decision['opcode']
    a,b=before['squads'].get(actor),after['squads'].get(actor)
    if a and b:
        for field in ('health','remaining_models','has_destination','destination'):
            if a.get(field)!=b.get(field):events.append(dict(type='actor_'+field,before=a.get(field),after=b.get(field)))
        p,q=a.get('position'),b.get('position');target=decision.get('position')
        if p is not None and q is not None and p!=q:
            item=dict(type='actor_position',before=p,after=q,distance_m=math.dist(p[::2],q[::2]))
            if target is not None:
                item.update(target_distance_before_m=math.dist(p[::2],target[::2]),target_distance_after_m=math.dist(q[::2],target[::2]))
            events.append(item)
    elif a and not b:events.append(dict(type='actor_no_longer_in_own_census',confirmed_death=False))
    target=decision.get('target_id')
    if target is not None:
        key='visible_foreign_squads' if decision.get('target_kind')=='squad' else 'entities'
        x,y=before[key].get(str(target)),after[key].get(str(target))
        if key=='visible_foreign_squads' and x is None:
            x,y=before['squads'].get(str(target)),after['squads'].get(str(target))
        if x and y:
            for field in ('health','owner_id'):
                if x.get(field)!=y.get(field):events.append(dict(type='target_'+field,before=x.get(field),after=y.get(field)))
            if (x.get('visible_member_ids') is not None and x.get('visible_member_ids')==y.get('visible_member_ids')
                    and x.get('observed_member_health')!=y.get('observed_member_health')):
                events.append(dict(type='target_visible_members_health',member_ids=y['visible_member_ids'],
                    before=x.get('observed_member_health'),after=y.get('observed_member_health'),
                    total_squad_damage_claimed=False))
        elif x and not y:events.append(dict(type='target_not_currently_observed',confirmed_death=False))
    if op==3:
        for identity in after['squads'].keys()-before['squads'].keys():
            events.append(dict(type='new_owned_squad',id=identity,observed=after['squads'][identity],
                               exact_producer_attribution=False))
    context_changes=[name for name in ('resources','production','technology','counters','vp')
                     if before.get(name)!=after.get(name)]
    return dict(events=events,observable_change=bool(events),exclusive_causality_proved=False,
                context_change_references=context_changes,
                skill_damage_attribution='unknown',ack_is_effect=False)


class Timeline:
    def __init__(self,output):
        self.output=Path(output);self.previous=None;self.previous_wall=None
        self.pending={};self.counts=Counter();self.first=None;self.last=None;self.max_gap_game=0.;self.max_gap_wall=0.

    def append(self,kind,**item):
        with (self.output/'RTS_TIMELINE.jsonl').open('ab') as stream:
            stream.write(encode(dict(kind=kind,at=time.time(),**item))+b'\n')

    def callback(self,row):
        current=snapshot(row);now=time.time();previous=self.previous
        if previous is not None and current['tick']<previous['tick']:raise ValueError('RTS timeline moved backwards')
        self.counts['callbacks']+=1
        if self.first is None:self.first=current
        game_gap=None if previous is None else current['game_seconds']-previous['game_seconds']
        wall_gap=None if self.previous_wall is None else now-self.previous_wall
        self.max_gap_game=max(self.max_gap_game,game_gap or 0.);self.max_gap_wall=max(self.max_gap_wall,wall_gap or 0.)
        self.append('observation',callback_sequence=current['sequence'],tick=current['tick'],game_seconds=current['game_seconds'],
            full_initial_state=current if previous is None else None,
            changes=deltas(previous,current) if previous is not None else None,
            observation_gap_game_seconds=game_gap,observation_gap_wall_seconds=wall_gap,
            unsampled_interval_actions_or_effects_claimed=False)
        for identity,pending in list(self.pending.items()):
            before=pending['last'];age=current['game_seconds']-pending['initial']['game_seconds']
            if current['tick']>before['tick']:
                effect=action_effects(before,current,pending['decision'])
                if effect['observable_change']:
                    self.append('action_followup',decision_id=identity,callback_sequence=current['sequence'],
                        tick=current['tick'],game_seconds=current['game_seconds'],since_command_game_seconds=age,**effect)
                    self.counts['action_followups_with_changes']+=1
                pending['last']=current
            if age>=120:
                self.append('action_followup_window_ended',decision_id=identity,reason='120_game_seconds_observation_window',
                            outcome='changes_recorded_without_exclusive_causal_attribution')
                del self.pending[identity]
        self.previous=current;self.previous_wall=now;self.last=current

    def decision(self,identity,decision,before,*,status,details):
        self.counts['decisions']+=1;self.counts['decision_status:'+status]+=1
        self.append('decision',decision_id=identity,decision=decision,status=status,details=details,
                    tick=before['sample_completed_world_ticks'],game_seconds=before['own_auxiliary']['game_time'])
        if decision is not None and status in ('acknowledged','submission_unknown'):
            state=snapshot(before);self.pending[identity]=dict(decision=decision,initial=state,last=state)

    def facts(self,frame):
        # Full input files retain every fact. This index links skills, cooldowns,
        # tech, health, status and resources to the same action-time timeline.
        self.append('structured_input',tick=frame['completed_tick'],input_complete=frame['input_complete'],
            facts=[f for f in frame['facts'] if f['knowledge']!='public_static' and f['domain'] in
                   ('unit_health','unit_members','unit_status','unit_orders','abilities_upgrades',
                    'technology_commander','production_reinforcement','economy_population','objectives_supply')])

    def finish(self,terminal):
        for identity in self.pending:self.append('action_followup_censored',decision_id=identity,reason='match_or_run_ended')
        write_json(self.output/'RTS_TIMELINE_SUMMARY.json',dict(counts=dict(self.counts),first=self.first,last=self.last,
            terminal=terminal,maximum_observation_gap_game_seconds=self.max_gap_game,
            maximum_observation_gap_wall_seconds=self.max_gap_wall,every_callback_and_decision_recorded=True,
            continuous_every_engine_tick_observation=False,exclusive_damage_attribution='unknown',
            performance_evidence='actual_game_only',finished=time.time()))
