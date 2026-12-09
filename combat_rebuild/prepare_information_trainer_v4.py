"""Build the bounded successor; old running/failed versions remain unchanged."""
from pathlib import Path
root=Path(__file__).parent
text=(root/'train_information_v3.py').read_text(encoding='utf-8')
def replace(old,new):
    global text
    assert old in text,old
    text=text.replace(old,new)
replace('from .information_feature_cache_v1 import relevance_loss_encoded\n','')
replace('from .information_selector_v1 import','from .information_selector_v2 import')
replace('from .policy_information_v1 import','from .policy_information_v2 import')
replace("required={needed_request(r['decision']) for r in labels}",
        "required={request for r in labels if (request:=needed_request(r['decision'])) is not None}")
replace("key=(r['game'],r['index']);frames[key].append(r);query_groups[needed_request(r['decision']).kind].add(key)",
        "key=(r['game'],r['index']);frames[key].append(r)\n        request=needed_request(r['decision'])\n        if request is not None:query_groups[request.kind].add(key)\n        else:query_groups['basic_sufficient_auxiliary'].add(key)")
replace("information_training='Grouped multilabel real-command relevance; optional queried-menu rule argument targets. Generated labels, not observed query intent.',",
        "information_training='Hierarchical kind then target; family-balanced generated query requirements. Basic move/stop are not automatically unit-detail targets. Not observed expert query intent.',")
replace("combat_training='Only model-selected disclosed inputs; excluded real commands counted and retained, no oracle menu injection.',",
        "combat_training='Legal generated-query curriculum bootstraps all heads, then scheduled handoff to autonomous queries. No teacher actor, opcode or argument supplied at free inference.',")
replace("query_cost=.02,unlabelled_weight=.15,",
        "query_objective='hierarchical cross entropy; other compatible positives ignored rather than negative; learned STOP',")
replace("relevant=sorted({needed_request(r['decision']) for r in labels},key=lambda r:(r.kind,r.target))",
        "relevant=sorted({req for r in labels if (req:=needed_request(r['decision'])) is not None},key=lambda r:(r.kind,r.target))")
replace("initial=None\n        if kind=='catalogue':\n            choices=[needed_request(r['decision']) for r in labels if r['decision'].get('argument_symbol')]\n            if choices:initial=rng.choice(choices)\n        elif relevant and rng.random()<.5:initial=rng.choice(relevant)\n        key=(game,index,initial)",
        """initial=[]
        if kind=='catalogue':
            choices=[req for r in labels if r['decision'].get('argument_symbol') and (req:=needed_request(r['decision'])) is not None]
            if choices:initial=[rng.choice(choices)]
        elif relevant:
            initial=rng.sample(relevant,rng.randrange(min(2,len(relevant))+1))
        key=(game,index,tuple(initial))""")
replace("if initial is not None and initial in q.requests():q.answer(initial)",
        "for request in initial:\n                if request in q.requests():q.answer(request)")
replace("return query_cache[key]","return (*query_cache[key],kind)")
replace("features,positive=qexample();total,counts=relevance_loss_encoded(selector,features,positive)",
        "features,positive,focus=qexample();total,counts=selector.relevance_loss_encoded(features,positive,focus)")
replace("features,positive=qexample();qt,counts=relevance_loss_encoded(selector,features,positive);",
        "features,positive,focus=qexample();qt,counts=selector.relevance_loss_encoded(features,positive,focus);")
replace("write_json(output/'QUERY_WHOLE_HOLDOUT_COLD.json',evaluate(selector,combat,inputs,valid,progress,query_only=True))\n        write_json(output/'QUERY_WHOLE_HOLDOUT_SEQUENTIAL.json',evaluate(selector,combat,inputs,valid,progress,sequential=True,query_only=True))",
        "write_json(output/'QUERY_DIAGNOSTIC_COLD.json',evaluate(selector,combat,inputs,quick,progress,query_only=True))\n        write_json(output/'QUERY_DIAGNOSTIC_SEQUENTIAL.json',evaluate(selector,combat,inputs,quick,progress,sequential=True,query_only=True))")
replace("attempted[key]+=1;q=QuerySession(c.catalogue);q.advance(inputs.frame(row),episode=row['game']);acquire(selector,q)\n                x,px=encode_inputs(c,selector,q.observation(),data.terrain[row['game']],device)",
        """attempted[key]+=1
                curriculum_probability=max(0.,min(1.,2.-step/(combat_steps*.25)))
                if rng.random()<curriculum_probability:
                    observation=trajectory(row,inputs.frame(row),c.catalogue)[-1][0]
                    bootstrap_counts['generated_legal_query_curriculum']+=1
                else:
                    q=QuerySession(c.catalogue);q.advance(inputs.frame(row),episode=row['game']);acquire(selector,q)
                    observation=q.observation();bootstrap_counts['autonomous_queries']+=1
                x,px=encode_inputs(c,selector,observation,data.terrain[row['game']],device)""")
replace("query_examples=Counter();attempted=Counter();","bootstrap_counts=Counter();query_examples=Counter();attempted=Counter();")
replace("excluded_by_missing_queries=sum(skipped.values()))",
        "excluded_by_missing_queries=sum(skipped.values()),query_context_sources=dict(bootstrap_counts))")
replace("if step==combat_steps//2:",
        "if step in (combat_steps//4,combat_steps//2):")
replace("output/'MIDPOINT.json'","output/f'COMBAT_DIAGNOSTIC_{step:06d}.json'")
replace("data_retained=True,combat_ability_proved=False,finished=time.time())",
        "query_context_sources=dict(bootstrap_counts),data_retained=True,combat_ability_proved=False,finished=time.time())")
(root/'train_information_v4.py').write_text(text,encoding='utf-8')
print('train_information_v4.py created; no prior source modified')
