"""Independent balanced acquisition supervision and real-command imitation.

Query kinds are not weighted by the number of movement opcodes. There is no
demonstrated actor, intended action or answer supplied during free inference.
"""
import argparse,hashlib,json,os,random,time
from pathlib import Path
from collections import Counter,OrderedDict,defaultdict
import torch
from .compact import W,canonical,sha,write_json
from .train import Data,group,coverage,core_gaps
from .train_query_v4 import Inputs,evaluate
from .policy_query_v3 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA
from .query_curriculum_v4 import trajectory
from .learning_query_v2 import acquisition_loss,loss

class CachedInputs(Inputs):
    def __init__(self,data,device):
        super().__init__(data,device);self.encoded=OrderedDict()
    def encode(self,row,obs):
        key=(row['game'],row['index'],hashlib.sha256(canonical(obs)).digest())
        if key not in self.encoded:
            self.encoded[key]=super().encode(row,obs)
            if len(self.encoded)>96:self.encoded.popitem(last=False)
        self.encoded.move_to_end(key);return self.encoded[key]

def first_kind(d):
    return {3:'production',13:'skills',15:'technology',45:'technology',48:'skills',79:'technology'}.get(d['opcode'],'unit_details')

def run(output,steps=1000):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    started=time.time();seed=2026101913;rng=random.Random(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    def progress(**p):write_json(output/'PROGRESS.json',dict(p,pid=os.getpid(),started=started,updated=time.time(),delete_data=False))
    original=W/'combat_rebuild/query_run_003/training'
    old=json.loads((original/'MANIFEST.json').read_bytes());prior=json.loads((original/'RESULT.json').read_bytes())
    assert sha(prior['checkpoint']['path'])==prior['checkpoint']['sha256']
    strings=torch.load(prior['checkpoint']['path'],map_location='cpu',weights_only=False)
    c=EncoderContract();c.fields=Vocabulary(strings['fields']);c.categories=Vocabulary(strings['categories']);del strings
    data=Data([g['compact'] for g in old['games']],c);holdout=set(old['holdout_games'])
    train=[r for r in data.labels if r['game'] not in holdout];valid=[r for r in data.labels if r['game'] in holdout]
    assert not core_gaps(train),core_gaps(train)
    inputs=CachedInputs(data,'cpu');groups=defaultdict(lambda:defaultdict(list));query_groups=defaultdict(list);vg=defaultdict(list)
    for row in train:
        groups[row['decision']['opcode']][group(row['decision'])].append(row)
        query_groups[first_kind(row['decision'])].append(row)
    for row in valid:vg[group(row['decision'])].append(row)
    fit_seen=set()
    for row in train:
        key=(row['game'],group(row['decision']))
        if key in fit_seen:continue
        fit_seen.add(key)
        for obs,_ in trajectory(row,inputs.frame(row),c.catalogue):c.fit_facts(obs['facts'])
    device='cuda' if torch.cuda.is_available() else 'cpu';inputs.device=device
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.35)
    model=CombatPolicy(c,64).to(device);assert all(p.requires_grad for p in model.parameters())
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-5)
    manifest=dict(schema=SCHEMA,from_scratch=True,old_weights_loaded=[],vocabulary_strings_only_from=str(original),
        train_entry=Path(__file__).name,all_parameters_trainable=True,train_games=old['train_games'],holdout_games=old['holdout_games'],
        games=data.manifest,train_rows=len(train),validation_rows=len(valid),train_coverage=coverage(train),seed=seed,
        query_label_provenance='generated relevant-menu curriculum; no actual expert query-intent claim',
        query_sampling='half batch real combat, half query; uniform query kind independent of opcode frequency',
        query_cost=.02,query_budget=3,source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},
        catalogue_sha256=sha(W/'combat_rebuild/PUBLIC_ARMY_CATALOGUE.json'),all_original_commands_retained=True)
    write_json(output/'MANIFEST.json',manifest)
    quick=[r for rows in vg.values() for r in random.Random(seed).sample(rows,min(3,len(rows)))]
    write_json(output/'BASELINE.json',evaluate(model,inputs,quick,progress))
    ops=sorted(groups);kinds=sorted(query_groups)+['catalogue'];gradients=Counter();heads=Counter();query_counts=Counter()
    action_used=set();query_used=set();losses=[];candidates=[];last_step=0
    try:
        for step in range(1,steps+1):
            assert not (output/'STOP').exists(),'explicit stop'
            opt.zero_grad(set_to_none=True);value=0.
            for item in range(4):
                if item<2:
                    if rng.random()<.2:row=rng.choice(train)
                    else:
                        op=rng.choice(ops);row=rng.choice(groups[op][rng.choice(sorted(groups[op]))])
                    obs,request=trajectory(row,inputs.frame(row),c.catalogue)[-1]
                    action_used.add((row['game'],row['ordinal']))
                else:
                    kind=rng.choice(kinds)
                    for attempt in range(100):
                        pool=query_groups[kind] if kind!='catalogue' else query_groups[rng.choice(['production','technology','skills'])]
                        row=rng.choice(pool);stages=trajectory(row,inputs.frame(row),c.catalogue)
                        matching=[s for s in stages if s[1] is not None and s[1].kind==kind]
                        if matching:break
                    assert matching,'query kind has no generated legal examples'
                    obs,request=rng.choice(matching);query_counts[kind]+=1
                    query_used.add((row['game'],row['ordinal']))
                x,px=inputs.encode(row,obs);total,terms=acquisition_loss(model,x,request)
                if request is None:
                    combat,ct=loss(model,x,px,row['decision']);total=total+combat;terms.update(ct)
                assert torch.isfinite(total);(total/4).backward();value+=float(total.detach())/4;heads.update(terms.keys())
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            for n,p in model.named_parameters():
                if p.grad is not None and bool(torch.count_nonzero(p.grad)):gradients[n]+=1
            opt.step();last_step=step;losses.append(value)
            if step%25==0:progress(phase='balanced_query_combat_training',step=step,steps=steps,
                loss_last25=sum(losses[-25:])/len(losses[-25:]),query_kind_examples=query_counts,
                unique_combat_commands=len(action_used),unique_query_source_commands=len(query_used))
            if step in {steps//2,steps}:
                metrics=evaluate(model,inputs,valid if step==steps else quick,progress)
                write_json(output/f'VALIDATION_{step:06d}.json',metrics)
                checkpoint=output/f'checkpoint_{step:06d}.pt'
                state=dict(schema=SCHEMA,model=model.state_dict(),optimizer=opt.state_dict(),width=64,
                    fields=c.fields.values,categories=c.categories.values,symbols=c.symbols,step=step,
                    from_scratch=True,old_weights_loaded=[],manifest_sha256=sha(output/'MANIFEST.json'),
                    catalogue_sha256=manifest['catalogue_sha256'],validation=metrics)
                torch.save(state,checkpoint);loaded=torch.load(checkpoint,map_location='cpu',weights_only=False)
                assert all(torch.equal(v.detach().cpu(),loaded['model'][k]) for k,v in model.state_dict().items());del loaded
                candidates.append(dict(path=str(checkpoint),sha256=sha(checkpoint),reloaded_exact=True,step=step,validation=metrics))
    finally:
        write_json(output/'ACTUALLY_USED_COMMANDS.json',sorted(action_used|query_used))
        write_json(output/'ACTUALLY_USED_COMMAND_ROLES.json',dict(combat=sorted(action_used),query_auxiliary=sorted(query_used)))
        if last_step<steps:write_json(output/'INTERRUPTED.json',dict(completed=False,step=last_step,data_retained=True,at=time.time()))
    result=dict(completed=True,optimizer_steps=steps,from_scratch=True,old_weights_loaded=[],checkpoint=candidates[-1],candidates=candidates,
        parameters={n:dict(requires_grad=p.requires_grad,changed=not torch.equal(initial[n],p.detach().cpu()),nonzero_gradient_steps=gradients[n]) for n,p in model.named_parameters()},
        head_supervision=heads,query_kind_examples=query_counts,actual_unique_commands=len(action_used|query_used),actual_combat_commands=len(action_used),
        used_manifest_sha256=sha(output/'ACTUALLY_USED_COMMANDS.json'),data_retained=True,combat_ability_proved=False,
        short_test_eligible=candidates[-1]['validation']['offline_short_test_eligible'],finished=time.time())
    write_json(output/'RESULT.json',result);progress(phase='completed',step=steps)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=1000)
    a=p.parse_args();run(a.output,a.steps)
