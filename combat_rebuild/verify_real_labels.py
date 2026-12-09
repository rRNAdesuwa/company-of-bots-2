"""Real label, FOW pointer and gradient checks. No checkpoint is published."""
from collections import Counter
import json,time
from pathlib import Path
import numpy as np
import torch
from .compact import W,write_json,sha
from .bindings import FrameReader
from .policy import EncoderContract,CombatPolicy
from .learning import loss

def run(root):
    root=Path(root);rows=[json.loads(l) for l in (root/'INDEX.jsonl').read_bytes().splitlines()]
    labels=[json.loads(l) for l in (root/'LABELS.jsonl').read_bytes().splitlines()];reader=FrameReader(root)
    chosen={};skills=Counter()
    for label in labels:
        if label['eligible']:
            d=label['decision'];key=(d['opcode'],d.get('argument_symbol'),d['target_kind'])
            chosen.setdefault(key,label)
            if d['opcode'] in (13,48):skills[d['argument_symbol']]+=1
    contract=EncoderContract();frames={}
    for label in chosen.values():
        i=label['observation_index']
        if i not in frames:frames[i]=reader.read(rows[i]);contract.fit_facts(frames[i]['facts'])
    torch.manual_seed(20261016);torch.set_num_threads(2);device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.20)
    model=CombatPolicy(contract,64).to(device);initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003);public=contract.public_tensors(device);terrain=np.load(root/'terrain.npz')
    evidence=[];head_terms=Counter();gradient=Counter();started=time.time()
    for key,label in chosen.items():
        x=contract.encode(frames[label['observation_index']],terrain,device)
        optimizer.zero_grad(set_to_none=True);v,terms=loss(model,x,public,label['decision']);v.backward()
        for name,p in model.named_parameters():
            if p.grad is not None and bool(torch.count_nonzero(p.grad)):gradient[name]+=1
        optimizer.step();head_terms.update(terms.keys());evidence.append(dict(index=label['observation_index'],decision=label['decision'],loss=float(v.detach())))
    changes={n:dict(nonzero_gradient_examples=gradient[n],changed=not torch.equal(initial[n],p.detach().cpu())) for n,p in model.named_parameters()}
    result=dict(actual_unique_decision_types=len(chosen),eligible_skills=dict(skills),head_supervision=dict(head_terms),
        examples=evidence,parameters=changes,seconds=time.time()-started,checkpoint_saved=False,combat_ability_proved=False,
        frozen_parameters=[n for n,p in model.named_parameters() if not p.requires_grad],
        source_index_sha256=sha(root/'INDEX.jsonl'),labels_sha256=sha(root/'LABELS.jsonl'))
    write_json(W/'combat_rebuild/REAL_FULL_ACTION_GRADIENT_QA.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('examples','parameters')}))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('root');run(p.parse_args().root)
