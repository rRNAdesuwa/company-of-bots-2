"""Read-only collapse diagnosis on real input; synthetic swaps are QA only."""
import copy,json,time
from collections import Counter
from pathlib import Path
import torch,numpy as np
from .compact import W,write_json
from .live_test import load_checkpoint
from .train import Data

@torch.no_grad()
def run():
    torch.set_num_threads(2);root=W/'combat_rebuild/rebuild_run_001/training'
    model,contract,px,device,best=load_checkpoint(root)
    manifest=json.loads((root/'MANIFEST.json').read_bytes());data=Data([r['compact'] for r in manifest['games']],contract)
    chosen=[];seen=set()
    for row in data.labels:
        op=row['decision']['opcode']
        if op not in seen:seen.add(op);chosen.append(row)
    globals_=[];summaries=[]
    for row in chosen:
        x=data.input(row,device);g,c=model.encode(x);globals_.append(g.cpu())
        scores=model.opcode(g);summaries.append(dict(game=row['game'],index=row['index'],expected=row['decision']['opcode'],
            logits=scores.cpu().tolist(),terrain_max=x['terrain'].abs().amax(0).cpu().tolist(),
            candidate_count=len(x['keys']),numeric_max=x['numeric'].abs().max().item()))
    sample=chosen[0];frame=data.readers[sample['game']].read(data.indices[sample['game']][sample['index']]);swapped=copy.deepcopy(frame)
    facts={(f['subject'],f['field']):f for f in swapped['facts'] if f['domain']=='economy_population' and f['knowledge']=='current'}
    a=facts[('own_hud','manpower')];b=facts[('own_hud','fuel')];before=[a['value'],b['value']];a['value'],b['value']=b['value'],a['value']
    x0=contract.encode(frame,data.terrain[sample['game']],device);x1=contract.encode(swapped,data.terrain[sample['game']],device)
    g0,_=model.encode(x0);g1,_=model.encode(x1)
    f0=model.facts(x0);f1=model.facts(x1)
    from .policy import average,REQUIRED_DOMAINS
    dom0=average(f0,x0['domain'],len(REQUIRED_DOMAINS));dom1=average(f1,x1['domain'],len(REQUIRED_DOMAINS))
    counts=Counter(str(r['decision']['opcode'])+':'+str(r['decision'].get('argument_symbol') or '') for r in data.labels if r['game'] not in manifest['holdout_games'])
    sampling=Counter()
    for k,n in counts.items():sampling[k.split(':')[0]]+=n**.35
    total=sum(sampling.values())
    result=dict(at=time.time(),real_frame_count=len(chosen),representative_frames=summaries,
        global_between_frame_std_mean=torch.stack(globals_).std(0).mean().item(),
        resource_swap_synthetic_QA=dict(original_MP_fuel=before,global_max_difference=(g0-g1).abs().max().item(),
            domain_max_difference=(dom0-dom1).abs().max().item(),training_example=False),
        expected_sampling_opcode_distribution={k:v/total for k,v in sampling.items()},checkpoint=best['path'])
    write_json(W/'combat_rebuild/COLLAPSE_V1_DIAGNOSIS.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='representative_frames'}))

if __name__=='__main__':run()
