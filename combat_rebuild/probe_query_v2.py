"""Small scratch query/action acquisition experiment; no game or deployment.

Whole-game holdout is kept, and generated query curriculum is distinguished
from real combat labels. This bounded probe verifies the learnable interface
before spending another full-training run on an unproven representation.
"""
import argparse, json, os, random, time
from collections import Counter, defaultdict
from pathlib import Path
import torch
from .compact import W, sha, write_json, canonical
from .train import Data, group
from .policy_query_v3 import EncoderContract, CombatPolicy, SCHEMA
from .query_input_v2 import QuerySession
from .query_curriculum_v4 import trajectory
from .learning_query_v2 import loss, predict, acquisition_loss, choose_query, pointer_index
from .actions import DECODER


def run(output, steps=1000):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2); torch.manual_seed(2026101905); rng=random.Random(2026101905)
    started=time.time()
    source=W/'combat_rebuild/rebuild_run_003/training/MANIFEST.json'
    old=json.loads(source.read_bytes()); holdout=set(old['holdout_games'])
    contract=EncoderContract(); data=Data([g['compact'] for g in old['games']],contract)
    chosen={False:[],True:[]}; seen={False:set(),True:set()}
    for row in data.labels:
        h=row['game'] in holdout; key=group(row['decision'])
        if key in seen[h]:continue
        seen[h].add(key);chosen[h].append(row)
    frames={}; samples={False:[],True:[]}
    for h in (False,True):
        for row in chosen[h]:
            key=(row['game'],row['index'])
            if key not in frames:frames[key]=data.readers[row['game']].read(data.indices[row['game']][row['index']])
            for obs,request in trajectory(row,frames[key],contract.catalogue):
                if not h:contract.fit_facts(obs['facts'])
                samples[h].append((row,obs,request))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.30)
    model=CombatPolicy(contract,64).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-5)
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    encoded={h:[(r,contract.encode(o,data.terrain[r['game']],device),
                   contract.public_tensors(device,observation=o),q) for r,o,q in samples[h]] for h in (False,True)}
    manifest=dict(schema=SCHEMA,source_manifest=str(source),source_manifest_sha256=sha(source),
        train_entry=Path(__file__).name,scratch=True,weights_loaded=[],all_parameters_trainable=True,
        selected_real_commands={str(h):[(r['game'],r['ordinal']) for r in chosen[h]] for h in (False,True)},
        train_games=old['train_games'],holdout_games=old['holdout_games'],
        query_label_provenance='generated auxiliary curriculum using real command actor/type; NOT expert query demonstrations',
        query_time='frozen causal replay; no simulated duration claimed as live timing',
        query_cost=.02,query_budget=3,all_data_retained=True,
        source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    write_json(output/'MANIFEST.json',manifest)
    trace=output/'CURRICULUM.jsonl'
    with trace.open('x',encoding='utf8') as stream:
        for h in (False,True):
            for row,obs,q in samples[h]:
                stream.write(json.dumps(dict(holdout=h,game=row['game'],command_ordinal=row['ordinal'],input_index=row['index'],
                    input_tick=obs['completed_tick'],request=None if q is None else q.__dict__,
                    observation_sha256=__import__('hashlib').sha256(canonical(obs)).hexdigest(),
                    query_label_is_generated=True),ensure_ascii=False)+'\n')
    def progress(**p):write_json(output/'PROGRESS.json',dict(p,pid=os.getpid(),started=started,updated=time.time()))
    @torch.no_grad()
    def evaluate(h):
        model.eval(); counts=Counter(); queries=Counter(); predictions=Counter(); records=[]
        for row,x,px,request in encoded[h]:
            guess,qt=choose_query(model,x)
            counts['curriculum_steps']+=1
            counts['gate_correct']+=int((guess is None)==(request is None))
            counts['exact_query_or_act']+=int(guess==request)
        for row in chosen[h]:
            q=QuerySession(contract.catalogue);q.advance(frames[(row['game'],row['index'])],episode=row['game'])
            actual=[]
            for _ in range(q.max_queries):
                obs=q.observation();x=contract.encode(obs,data.terrain[row['game']],device)
                request,_=choose_query(model,x)
                if request is None:break
                response=q.answer(request);actual.append(request.__dict__);queries[request.kind]+=1
                counts['unchanged_repeated_queries']+=int(response['repeated_unchanged'])
            obs=q.observation();x=contract.encode(obs,data.terrain[row['game']],device)
            px=contract.public_tensors(device,observation=obs)
            guess,t=predict(model,x,px,owner=data.readers[row['game']].start['binding']['observer'])
            counts['free_rollouts']+=1
            if guess:
                predictions[str(guess['opcode'])]+=1
                counts['free_actor_correct']+=int(guess['actor_id']==row['decision']['actor_id'])
                counts['free_opcode_correct']+=int(guess['opcode']==row['decision']['opcode'])
                counts['free_actor_opcode_correct']+=int(guess['actor_id']==row['decision']['actor_id'] and guess['opcode']==row['decision']['opcode'])
            records.append(dict(game=row['game'],ordinal=row['ordinal'],expected=row['decision'],queries=actual,prediction=guess))
        model.train()
        return dict(counts=counts,query_kinds=queries,predicted_opcodes=predictions,records=records,
                    scope='bounded selected real command families; frozen replay queries; no live combat claim')
    baseline=evaluate(True);write_json(output/'BASELINE.json',baseline)
    categories=defaultdict(list)
    for i,(_,_,_,q) in enumerate(encoded[False]):categories['act' if q is None else q.kind].append(i)
    action_indices=categories['act']; query_categories=[k for k in categories if k!='act']
    gradients=Counter();head_counts=Counter();losses=[]
    for step in range(1,steps+1):
        assert not (output/'STOP').exists(),'explicit stop'
        optimizer.zero_grad(set_to_none=True);batch_loss=0.
        for _ in range(4):
            ids=action_indices if rng.random()<.5 else categories[rng.choice(query_categories)]
            row,x,px,request=encoded[False][rng.choice(ids)]
            total,terms=acquisition_loss(model,x,request)
            if request is None:
                combat,ct=loss(model,x,px,row['decision']);total=total+combat;terms.update(ct)
            assert torch.isfinite(total)
            (total/4).backward();batch_loss+=float(total.detach())/4;head_counts.update(terms.keys())
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        for n,p in model.named_parameters():
            if p.grad is not None and bool(torch.count_nonzero(p.grad)):gradients[n]+=1
        optimizer.step();losses.append(batch_loss)
        if step%25==0:progress(phase='auxiliary_query_action_probe',step=step,steps=steps,loss_last25=sum(losses[-25:])/len(losses[-25:]))
    train_result=evaluate(False);valid_result=evaluate(True)
    write_json(output/'TRAIN_EVAL.json',train_result);write_json(output/'HOLDOUT_EVAL.json',valid_result)
    checkpoint=output/'checkpoint.pt'
    torch.save(dict(schema=SCHEMA,model=model.state_dict(),width=64,fields=contract.fields.values,
        categories=contract.categories.values,symbols=contract.symbols,scratch=True,weights_loaded=[],
        optimizer_steps=steps,manifest_sha256=sha(output/'MANIFEST.json'),deployment_eligible=False),checkpoint)
    reloaded=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert all(torch.equal(v.detach().cpu(),reloaded['model'][k]) for k,v in model.state_dict().items())
    result=dict(completed=True,probe_only=True,optimizer_steps=steps,seconds=time.time()-started,
        checkpoint=dict(path=str(checkpoint),sha256=sha(checkpoint),reloaded_exact=True),
        train=train_result['counts'],holdout=valid_result['counts'],
        query_label_provenance=manifest['query_label_provenance'],
        parameter_audit={n:dict(requires_grad=p.requires_grad,nonzero_gradient_steps=gradients[n],
                               changed=not torch.equal(initial[n],p.detach().cpu())) for n,p in model.named_parameters()},
        head_examples={k:float(v) for k,v in head_counts.items()},data_retained=True,
        live_query_interface_verified=False,combat_ability_proved=False,deployment_eligible=False)
    write_json(output/'RESULT.json',result)
    progress(phase='completed',step=steps)
    print(json.dumps({k:v for k,v in result.items() if k not in ('parameter_audit','head_examples')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=1000)
    args=p.parse_args();run(args.output,args.steps)
