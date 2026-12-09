"""Preserve trained weights; repair the measured opcode sampling distortion."""
from pathlib import Path
import inspect
from . import train_information_v4
root=Path(__file__).parent
evaluator="from .train_information_v4 import *\n\n"+inspect.getsource(train_information_v4.evaluate)
assert 'attack=[43,47,52]' in evaluator
evaluator=evaluator.replace('attack=[43,47,52]','attack=[43,47]')
evaluator+="\nEVALUATION_VERSION='canonical_attack_commands_43_47'\n"
(root/'evaluate_information_v7.py').write_text(evaluator,encoding='utf-8')
s=(root/'train_information_resume_v6.py').read_text(encoding='utf-8')
def replace(a,b):
    global s
    assert a in s,a
    s=s.replace(a,b)
replace('from .train_information_v4 import acquire,evaluate,exposed_label',
        'from .train_information_v4 import acquire,exposed_label\nfrom .evaluate_information_v7 import evaluate\nfrom .actions import ARGUMENTS')
start=s.index("    selector_root=W/")
end=s.index("    c=EncoderContract()",start)
s=s[:start]+"""    selector_root=W/'combat_rebuild/information_current_routing_v6'
    previous=W/'combat_rebuild/information_run_006'
    prior=json.loads((previous/'RESULT.json').read_bytes())
    assert prior['completed'] and prior['from_scratch_initialization_in_lineage'] and not prior['old_prereset_weights_loaded']
    parent=Path(prior['checkpoint']['path']);assert sha(parent)==prior['checkpoint']['sha256']
    source=torch.load(parent,map_location='cpu',weights_only=False)
    assert source['from_scratch_initialization_in_lineage'] and source['combat_steps']==1200
    query=source
    original=json.loads((previous/'MANIFEST.json').read_bytes())
    assert all(sha(p)==v for p,v in original['source_pins'].items())
""" +s[end:]
replace("so.load_state_dict(query['optimizer'])","so.load_state_dict(query['information_optimizer'])")
replace("assert features['source_sha256']==sha(parent)",
        "assert features['source_sha256']==original['current_rebuild_resume']['sha256']")
replace("selector_checkpoint=sr['checkpoint'],selector_sha256=sr['sha256']",
        "selector_checkpoint=str(parent),selector_sha256=sha(parent)")
replace("training='Equal mixture of legitimate generated-query curriculum and autonomous queries; independent cached temporal query auxiliary loss.',",
        "training='Decision actor/opcode samples follow square-root empirical opcode frequencies; rare argument actions get a separate parameter-only auxiliary loss (weight0.25). Equal mixture of legal query curriculum and autonomous queries. All modules remain trainable.',")
replace("for row in valid:vg[group(row['decision'])].append(row)",
        """for row in valid:vg[group(row['decision'])].append(row)
    opcode_counts=Counter(r['decision']['opcode'] for r in train)
    ops=sorted(groups);sampling_weights=[opcode_counts[op]**.5 for op in ops]
    argument_ops=[op for op in ops if op in ARGUMENTS]
    parameter_auxiliary=Counter()""")
replace("write_json(root/'MANIFEST.json',manifest)",
        """manifest['opcode_counts']=dict(opcode_counts)
    manifest['decision_sampling_probabilities']={str(op):w/sum(sampling_weights) for op,w in zip(ops,sampling_weights)}
    manifest['parameter_auxiliary_weight']=.25
    manifest['attack_opcodes']=[43,47]
    write_json(root/'MANIFEST.json',manifest)""")
replace("op=rng.choice(sorted(groups));row=rng.choice(groups[op][rng.choice(sorted(groups[op]))]);key=group(row['decision'])",
        "op=rng.choices(ops,weights=sampling_weights,k=1)[0];row=rng.choice(groups[op][rng.choice(sorted(groups[op]))]);key=group(row['decision'])")
needle="            for f,m in [('information',selector),('combat',combat)]:\n                torch.nn.utils.clip_grad_norm_"
replacement="""            # Teach rare skill/technology/unit parameters without pretending
            # their opcodes occur as often as every infantry move.
            op=rng.choice(argument_ops);row=rng.choice(groups[op][rng.choice(sorted(groups[op]))])
            obs=trajectory(row,inputs.frame(row),c.catalogue)[-1][0]
            x,px=encode_inputs(c,selector,obs,data.terrain[row['game']])
            assert exposed_label(c,x,row['decision'])
            _,terms=loss(combat,x,px,row['decision'])
            auxiliary=sum(v for name,v in terms.items() if name not in ('actor','opcode'))
            assert torch.isfinite(auxiliary);(.25*auxiliary).backward()
            parameter_auxiliary[group(row['decision'])]+=1;used.add((row['game'],row['ordinal']))
            heads.update('parameter_auxiliary/'+name for name in terms if name not in ('actor','opcode'))
            for f,m in [('information',selector),('combat',combat)]:
                torch.nn.utils.clip_grad_norm_"""
replace(needle,replacement)
replace("contexts=contexts,admitted=sum(admitted.values()),excluded_by_missing_queries=sum(skips.values()))",
        "contexts=contexts,admitted=sum(admitted.values()),excluded_by_missing_queries=sum(skips.values()),parameter_auxiliary=sum(parameter_auxiliary.values()))")
replace("query_context_sources=contexts,head_supervision=heads,validation=",
        "query_context_sources=contexts,head_supervision=heads,parameter_auxiliary_groups=parameter_auxiliary,validation=")
(root/'train_information_resume_v7.py').write_text(s,encoding='utf-8')
compile(s,str(root/'train_information_resume_v7.py'),'exec')
print('Versioned sampler/evaluator prepared; no previous source changed')
