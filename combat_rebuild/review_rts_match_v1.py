"""Review all recorded moments and every model decision in one actual match."""
import json
from collections import Counter,defaultdict
from pathlib import Path
from .compact import encode,write_json


def ratio(a,b):
    return a/b if isinstance(a,(float,int)) and isinstance(b,(float,int)) and b>0 else None


def review(output):
    output=Path(output);result=json.loads((output/'RESULT.json').read_bytes())
    summary=json.loads((output/'RTS_TIMELINE_SUMMARY.json').read_bytes())
    decisions={};followups=defaultdict(list);observations=0;inputs=0;gaps=[];last_tick=None
    timeline_path=output/'RTS_TIMELINE.jsonl'
    with (timeline_path.open('rb') if timeline_path.exists() else __import__('io').BytesIO()) as stream:
        for line in stream:
            value=json.loads(line);kind=value['kind']
            if kind=='observation':
                tick=value['tick']
                if last_tick is not None and tick<last_tick:raise ValueError('nonchronological real timeline')
                last_tick=tick;observations+=1
                gaps.append(dict(tick=tick,game_seconds=value.get('observation_gap_game_seconds'),wall_seconds=value.get('observation_gap_wall_seconds')))
            elif kind=='structured_input':inputs+=1
            elif kind=='decision':
                identity=value['decision_id']
                if identity in decisions:raise ValueError('duplicate model decision id')
                decisions[identity]=value
            elif kind.startswith('action_followup'):
                followups[value['decision_id']].append(value)
    counts=Counter();opcodes=defaultdict(Counter)
    with (output/'EVERY_MODEL_DECISION_REVIEW.jsonl').open('wb') as stream:
        for identity,value in sorted(decisions.items()):
            events=followups.get(identity,[]);status=value['status'];d=value['decision']
            changes=[v for v in events if v['kind']=='action_followup' and v.get('observable_change')]
            if status=='acknowledged':
                effect='matched_observations_without_exclusive_causality' if changes else 'no_matched_effect_observation'
            else:effect='not_confirmed_submitted' if status=='submission_unknown' else 'not_executed'
            counts[status]+=1
            if d:
                c=opcodes[str(d['opcode'])];c['chosen']+=1;c[status]+=1;c['with_observed_change']+=int(bool(changes))
            stream.write(encode(dict(decision=value,all_followups=events,effect_classification=effect,
                                     ack_is_effect=False,exclusive_causal_effect_confirmed=False))+b'\n')
    first,last=summary.get('first'),summary.get('last');delta={}
    if first and last:
        for key in first['counters'].keys()|last['counters'].keys():
            a,b=first['counters'].get(key),last['counters'].get(key)
            delta[key]=b-a if isinstance(a,(int,float)) and isinstance(b,(int,float)) and b>=a else None
    roles_verified=bool(result.get('roles')) and result.get('learned_policy') is True
    report=dict(actual_model_match=roles_verified and observations>0,
        model_control_role_verified=roles_verified,source_result=str(output/'RESULT.json'),
        terminal=result.get('terminal'),candidate_architecture_game=result.get('candidate_architecture_game'),
        formal_ten_game_acceptance_eligible=result.get('final_ten_game_acceptance_eligible'),
        observations_reviewed=observations,structured_inputs_reviewed=inputs,decisions_reviewed=len(decisions),
        decision_statuses=dict(counts),per_opcode={k:dict(v) for k,v in opcodes.items()},
        cumulative_battle_counter_deltas=delta,
        infantry_exchange_ratio=ratio(delta.get('Stats_SoldiersKilled'),delta.get('Stats_InfantryLost')),
        vehicle_exchange_ratio=ratio(delta.get('Stats_VehiclesKilled'),delta.get('Stats_VehiclesLost')),
        resource_cost_exchange_ratio=None,per_skill_damage_attribution=None,
        all_observation_gaps=gaps,all_decisions_file=str(output/'EVERY_MODEL_DECISION_REVIEW.jsonl'),
        time_series_file=str(output/'RTS_TIMELINE.jsonl'),
        no_offline_imitation_score_used=True,all_recorded_moments_reviewed=True,
        continuous_unobserved_engine_ticks_claimed=False,
        limits=['Unknown effects are not zero damage or confirmed failure.',
                'Visible disappearance is not confirmed death.',
                'Callback health/resource/queue changes can have concurrent causes.',
                'Production births require matching blueprint and producer evidence for exclusive attribution.'])
    write_json(output/'RTS_MATCH_REVIEW.json',report)
    text=(f"模型对战AI实机复盘；自然终局：{result.get('terminal')}\n"
          f"已核查全部 {observations} 次观察、{inputs} 份结构化输入、{len(decisions)} 次模型决策。\n"
          f"动作状态：{dict(counts)}\n逐动作：{report['all_decisions_file']}\n"
          f"逐时刻：{report['time_series_file']}\n"
          "命令回执不是动作生效；关联变化不等于独占因果。采样间隔、未知伤害和未知成本全部保留。\n")
    (output/'RTS_MATCH_REVIEW.txt').write_text(text,encoding='utf8')
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args();review(a.output)
