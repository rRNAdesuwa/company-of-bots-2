"""Real, hash-checked inputs: joint gradients and strict neural checkpoint reload."""
import io,json,time
from collections import Counter,defaultdict
from pathlib import Path
import torch
from .compact import W,sha,write_json
from .train import Data,group
from .policy_moe_v1 import EncoderContract,Vocabulary,CombatPolicy,encode_inputs,verify_parameter_separation
from .information_selector_v7 import InformationSelector,needed_request,relevant_requests
from .information_training_io_v2 import Inputs
from .query_input_v3 import QuerySession
from .query_curriculum_v5 import trajectory
from .train_information_v4 import exposed_label
from .learning_supervision_v5 import loss
from .sparse_experts_v1 import MoEConfig,routing_loss,clear_routing_losses,architecture_report,ObservationExperts
from .moe_sampling_v1 import FamilySampler
from .action_family_sampling_v1 import strata,batch,family
import random


def run():
    torch.set_num_threads(2);torch.manual_seed(20261026)
    root=W/'combat_rebuild/train_cycle_20261026'
    inventory=json.loads((root/'INVENTORY.json').read_bytes())
    games=[g for g in inventory['games'] if g['passed_current_loader_record_checks'] and not g['existing_holdout']]
    chosen=games[:2]
    research=next(g for g in games if g['action_argument_counts'].get('15:upgrade:2031776',0))
    if research not in chosen:chosen.append(research)
    contract=EncoderContract();source=json.loads((W/'combat_rebuild/query_run_005/training/RESULT.json').read_bytes())['checkpoint']
    assert sha(source['path'])==source['sha256']
    strings=torch.load(source['path'],map_location='cpu',weights_only=False)
    contract.fields=Vocabulary(strings['fields']);contract.categories=Vocabulary(strings['categories']);del strings
    data=Data([g['compact'] for g in chosen],contract);inputs=Inputs(data,'cpu')
    groups=defaultdict(list)
    for row in data.labels:groups[group(row['decision'])].append(row)
    selected=[rows[0] for rows in groups.values()]
    for row in selected:contract.fit_facts(inputs.frame(row)['facts'])
    selector=InformationSelector(contract.symbols,sorted(contract.catalogue.data['entries']),content_width=128)
    model=CombatPolicy(contract,128,MoEConfig(experts=8,top_k=2,hidden=1024,layers=2))
    verify_parameter_separation(selector,model)
    optimizer=torch.optim.AdamW(list(model.parameters())+list(selector.parameters()),lr=3e-4)
    initial={n:p.detach().clone() for n,p in model.named_parameters()}
    admitted=Counter();terms_seen=Counter();excluded=[];rows=[];gradient_seen=set();query_gradient=set();reload_verified=False
    for row in selected:
        optimizer.zero_grad(set_to_none=True);clear_routing_losses(model)
        frame=inputs.frame(row);q=QuerySession(contract.catalogue);q.advance(frame,episode=row['game'])
        base=q.observation();req=needed_request(row['decision'])
        qloss,_=selector.relevance_loss_encoded(selector.tensors(base),relevant_requests([row],base),req.kind if req else None)
        qloss.backward()
        obs=trajectory(row,frame,contract.catalogue)[-1][0]
        x,px=encode_inputs(contract,selector,obs,data.terrain[row['game']])
        if not exposed_label(contract,x,row['decision']):
            excluded.append(dict(group=group(row['decision']),reason='not exposed after legal curriculum'));continue
        started=time.perf_counter();task,terms=loss(model,x,px,row['decision']);aux=routing_loss(model)
        assert torch.isfinite(task+aux)
        (task+aux).backward()
        for name,p in model.named_parameters():
            if p.grad is not None and bool(p.grad.abs().sum()):gradient_seen.add(name)
        for name,p in selector.named_parameters():
            if p.grad is not None and bool(p.grad.abs().sum()):query_gradient.add(name)
        optimizer.step();clear_routing_losses(model)
        admitted[family(row['decision']['opcode'])]+=1;terms_seen.update(terms.keys())
        rows.append(dict(game=row['game'],index=row['index'],ordinal=row['ordinal'],group=group(row['decision']),loss=float(task.detach()),forward_backward_ms=(time.perf_counter()-started)*1000))
        if not reload_verified:
            model.eval();selector.eval()
            with torch.no_grad():expected=model.encode(x)
            buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
            clone=CombatPolicy(contract,128,model.moe_config).eval()
            clone.load_state_dict(torch.load(buffer,weights_only=True),strict=True)
            with torch.no_grad():actual=clone.encode(x)
            for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
            reload_verified=True;del clone;model.train();selector.train()
        print(json.dumps(dict(group=group(row['decision']),admitted=dict(admitted))),flush=True)
    assert {'production','technology_construction','skills','direct_combat','movement'}<=set(admitted)
    assert any('router' in n for n in gradient_seen)
    assert all(p.requires_grad for p in model.parameters())
    sampler=FamilySampler(data.labels);a=random.Random(71);b=random.Random(71);old=strata(data.labels)
    assert all(sampler.batch(step,4,a)==batch(old,step,4,b) for step in range(1,20))
    result=dict(passed=True,architecture=architecture_report(model),games=[g['whole_game_split_key'] for g in chosen],
        actual_rows=rows,family_admitted=admitted,terms=dict(terms_seen),excluded=excluded,
        nonzero_combat_gradients=sorted(gradient_seen),nonzero_query_gradients=sorted(query_gradient),
        parameters_changed=[n for n,p in model.named_parameters() if not torch.equal(initial[n],p.detach())],
        all_parameters_trainable=True,checkpoint_exact_output_reload=reload_verified,sampler_matches_prior_distribution=True,
        no_old_network_weights_loaded=True,not_combat_acceptance=True,no_training_dataset_deleted=True)
    write_json(root/'MOE_ACTUAL_INPUT_QA.json',result)


if __name__=='__main__':run()
