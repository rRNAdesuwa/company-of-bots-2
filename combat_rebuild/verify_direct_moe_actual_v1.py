"""Real-input engineering audit, not a measure of RTS playing ability."""
import io,json,time
from collections import Counter,defaultdict
import torch
from .compact import W,write_json,sha
from .direct_player_moe_v1 import EncoderContract,CombatPolicy,Vocabulary,player_view
from .information_training_io_v2 import Inputs
from .train import Data,group
from .action_family_sampling_v1 import family
from .learning_supervision_v5 import loss
from .sparse_experts_v1 import MoEConfig,clear_routing_losses,routing_loss,architecture_report


def run():
    torch.set_num_threads(2);torch.manual_seed(20261026)
    root=W/'combat_rebuild/train_cycle_20261026'
    inv=json.loads((root/'INVENTORY.json').read_bytes())
    games=[g for g in inv['games'] if g['passed_current_loader_record_checks']]
    selected=games[:2]
    research=next(g for g in games if g['action_argument_counts'].get('15:upgrade:2031776',0))
    if research not in selected:selected.append(research)
    contract=EncoderContract()
    # Dictionary strings only; all neural parameters below are freshly created.
    prior=json.loads((root/'moe_run_001/LATEST_CHECKPOINT.json').read_bytes())
    blob=__import__('pathlib').Path(prior['path']).read_bytes()
    state=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
    contract.fields=Vocabulary(state['fields']);contract.categories=Vocabulary(state['categories']);del state,blob
    data=Data([g['compact'] for g in selected],contract);inputs=Inputs(data,'cpu')
    groups=defaultdict(list)
    for row in data.labels:groups[group(row['decision'])].append(row)
    rows=[rs[0] for rs in groups.values()]
    for row in rows:contract.fit_facts(player_view(inputs.frame(row),contract.catalogue)['facts'])
    model=CombatPolicy(contract,128,MoEConfig(experts=32,top_k=2,hidden=1024,layers=2))
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    public=contract.public_tensors();proof=[];grads=set();counts=Counter();terms_seen=Counter()
    assert all(p.requires_grad for p in model.parameters())
    for row in rows:
        started=time.perf_counter();frame=inputs.frame(row);view=player_view(frame,contract.catalogue)
        assert len(view['facts'])==len(frame['facts'])
        x=contract.encode(view,data.terrain[row['game']]);optimizer.zero_grad(set_to_none=True);clear_routing_losses(model)
        task,terms=loss(model,x,public,row['decision']);objective=task+routing_loss(model)
        assert torch.isfinite(objective);objective.backward()
        grads.update(n for n,p in model.named_parameters() if p.grad is not None and bool(p.grad.abs().sum()))
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step();clear_routing_losses(model)
        counts[family(row['decision']['opcode'])]+=1;terms_seen.update(terms.keys())
        proof.append(dict(game=row['game'],index=row['index'],ordinal=row['ordinal'],
            group=group(row['decision']),fact_count=len(frame['facts']),
            complete=frame['input_complete'],engineering_forward_backward_seconds=time.perf_counter()-started))
        print(json.dumps(dict(done=len(proof),total=len(rows))),flush=True)
    model.eval()
    with torch.no_grad():expected=model.encode(x)
    buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
    clone=CombatPolicy(contract,128,model.moe_config).eval()
    clone.load_state_dict(torch.load(buffer,weights_only=True),strict=True)
    with torch.no_grad():actual=clone.encode(x)
    for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
    required=('actor_query.','opcode.','argument_query.','option_name.','target_query.','ground.',
              'direction.','count.','movement.')
    # This real-example set contains no cancel-queue command. Do not fabricate
    # its supervision or confuse that with a frozen parameter.
    if terms_seen['cancel_index']:required+=('cancel_index.',)
    missing=[prefix for prefix in required if not any(n.startswith(prefix) for n in grads)]
    write_json(root/'DIRECT_MOE_GRADIENT_DIAGNOSTIC.json',dict(
        missing_nonzero_gradients=missing,supervised_terms=dict(terms_seen),
        selected_action_groups=[group(r['decision']) for r in rows],
        gradient_parameters=sorted(grads),engineering_only=True))
    assert not missing, missing
    result=dict(passed=True,engineering_only=True,not_combat_acceptance=True,
        model=model.specification(),architecture=architecture_report(model),real_actions=proof,
        families=counts,nonzero_gradient_parameters=sorted(grads),exact_checkpoint_reload=True,
        unobserved_supervision_heads=['cancel_index'] if not terms_seen['cancel_index'] else [],
        input_facts_retained=True,unknowns_preserved=True,old_network_weights_loaded=[],
        live_model_games_completed=0,data_deleted=False,finished=time.time())
    write_json(root/'DIRECT_MOE_ACTUAL_ENGINEERING_QA.json',result)


if __name__=='__main__':run()
