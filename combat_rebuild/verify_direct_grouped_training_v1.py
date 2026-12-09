"""Check one-frame/many-label reuse and real CUDA training resource usage."""
import io,json,time,statistics
from collections import defaultdict
from pathlib import Path
import torch
from .compact import W,write_json
from .train import Data
from .information_training_io_v2 import Inputs
from .direct_player_moe_v1 import EncoderContract,CombatPolicy,Vocabulary,player_view
from .train_direct_moe_v1 import grouped_objective,excluded_reason
from .sparse_experts_v1 import MoEConfig,clear_routing_losses,routing_loss
from .learning_supervision_v5 import loss


def run():
    torch.set_num_threads(2);torch.manual_seed(39)
    root=W/'combat_rebuild/train_cycle_20261026';inv=json.loads((root/'INVENTORY.json').read_bytes())
    contract=EncoderContract();prior=json.loads((root/'moe_run_001/LATEST_CHECKPOINT.json').read_bytes())
    vocab=torch.load(prior['path'],map_location='cpu',weights_only=False)
    contract.fields=Vocabulary(vocab['fields']);contract.categories=Vocabulary(vocab['categories']);del vocab
    data=Data([inv['games'][0]['compact']],contract);inputs=Inputs(data,'cpu');groups=defaultdict(list)
    for r in data.labels:groups[r['index']].append(r)
    index=next(i for i,rs in groups.items() if len(rs)>=4);rows=groups[index][:4]
    view=player_view(inputs.frame(rows[0]),contract.catalogue)
    x=contract.encode(view,data.terrain[rows[0]['game']]);px=contract.public_tensors()
    rows=[r for r in rows if excluded_reason(contract,x,r['decision']) is None];assert len(rows)>=2
    small=CombatPolicy(contract,32,MoEConfig(experts=4,top_k=2,hidden=64,layers=1))
    grouped,_=grouped_objective(small,x,px,rows);grouped_value=float(grouped.detach());grouped.backward()
    reference_grads={n:p.grad.detach().clone() for n,p in small.named_parameters() if p.grad is not None}
    small.zero_grad(set_to_none=True);clear_routing_losses(small)
    parts=[]
    for row in rows:
        task,_=loss(small,x,px,row['decision']);parts.append(task+routing_loss(small));clear_routing_losses(small)
    ungrouped=torch.stack(parts).mean();ungrouped.backward()
    torch.testing.assert_close(grouped.detach(),ungrouped.detach(),rtol=1e-5,atol=1e-5)
    for name,p in small.named_parameters():
        if name in reference_grads:torch.testing.assert_close(p.grad,reference_grads[name],rtol=3e-4,atol=3e-5)
    small.zero_grad(set_to_none=True);clear_routing_losses(small)
    selective_px=contract.public_tensors(observation=view)
    selected_value,_=grouped_objective(small,x,selective_px,rows);selected_value.backward()
    torch.testing.assert_close(selected_value.detach(),grouped.detach(),rtol=1e-5,atol=1e-5)
    for name,p in small.named_parameters():
        if name in reference_grads:torch.testing.assert_close(p.grad,reference_grads[name],rtol=3e-4,atol=3e-5)
    measurements={}
    for device in ('cpu','cuda'):
        if device=='cuda' and not torch.cuda.is_available():continue
        model=CombatPolicy(contract,128,MoEConfig(experts=32,top_k=2,hidden=1024,layers=2)).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
        x=contract.encode(view,data.terrain[rows[0]['game']],device);px=contract.public_tensors(device,observation=view)
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        times=[]
        for n in range(5):
            if device=='cuda':torch.cuda.synchronize()
            started=time.perf_counter();optimizer.zero_grad(set_to_none=True)
            objective,_=grouped_objective(model,x,px,rows);assert torch.isfinite(objective)
            objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step();clear_routing_losses(model)
            if device=='cuda':torch.cuda.synchronize()
            if n:times.append(time.perf_counter()-started)
        measurements[device]=dict(median_step_seconds=statistics.median(times),labels_per_reused_frame=len(rows),
            input_fact_tokens=len(x['field']),public_fact_tokens=len(px['field']),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
        del model,optimizer,x,px
        if device=='cuda':torch.cuda.empty_cache()
    result=dict(passed=True,engineering_only=True,not_RTS_ability_evidence=True,
        exact_loss_and_gradient_reuse_checked=True,disconnected_public_argument_rows_pruned_equivalently=True,reference_loss=grouped_value,
        real_rows=[dict(game=r['game'],index=r['index'],ordinal=r['ordinal']) for r in rows],
        measurements=measurements,finished=time.time())
    write_json(root/'DIRECT_GROUPED_TRAINING_ENGINEERING_QA.json',result);print(json.dumps(result))


if __name__=='__main__':run()
