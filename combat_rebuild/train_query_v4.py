"""Joint scratch combat and explicitly generated query-acquisition training.

No legacy weights or expert-query claim. All action heads remain trainable;
live testing requires actual free-query/action holdout capability checks.
"""
import argparse,json,os,random,time
from collections import Counter,OrderedDict,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from .compact import W,sha,write_json
from .train import Data,core_gaps,coverage,group
from .policy_query_v3 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA
from .query_input_v2 import QuerySession
from .query_curriculum_v4 import trajectory
from .learning_query_v2 import loss,predict,acquisition_loss,choose_query


class Inputs:
    def __init__(self,data,device):
        self.data=data;self.device=device;self.frames=OrderedDict()
    def frame(self,row):
        key=(row['game'],row['index'])
        if key not in self.frames:
            self.frames[key]=self.data.readers[key[0]].read(self.data.indices[key[0]][key[1]])
            if len(self.frames)>96:self.frames.popitem(last=False)
        self.frames.move_to_end(key);return self.frames[key]
    def encode(self,row,obs):
        return (self.data.contract.encode(obs,self.data.terrain[row['game']],self.device),
                self.data.contract.public_tensors(self.device,observation=obs))


@torch.no_grad()
def evaluate(model,inputs,rows,progress):
    model.eval();by_op=defaultdict(Counter);predicted=Counter();queries=Counter();counts=Counter();examples=[]
    @lru_cache(maxsize=None)
    def inference(game,index):
        # Each deterministic prediction is reused for all real labels sharing
        # this exact causal frame; every label is still scored below.
        row=dict(game=game,index=index)
        q=QuerySession(model.contract.catalogue);q.advance(inputs.frame(row),episode=game)
        for _ in range(q.max_queries):
            x,_=inputs.encode(row,q.observation());request,_=choose_query(model,x)
            if request is None:break
            response=q.answer(request);queries[request.kind]+=1
            counts['repeated_queries']+=int(response['repeated_unchanged'])
        x,px=inputs.encode(row,q.observation())
        d,t=predict(model,x,px,owner=inputs.data.readers[game].start['binding']['observer'])
        return d,[dict(kind=r['kind'],target=r['target'],status=r['status']) for r in q.log]
    for n,row in enumerate(rows):
        d,query_log=inference(row['game'],row['index'])
        real=row['decision'];op=str(real['opcode']);by_op[op]['n']+=1
        if d is not None:
            predicted[str(d['opcode'])]+=1
            ok=d['opcode']==real['opcode'];by_op[op]['opcode_correct']+=int(ok)
            ok=ok and d['actor_id']==real['actor_id'];by_op[op]['actor_opcode_correct']+=int(ok)
            ok=ok and d.get('argument_symbol')==real.get('argument_symbol');by_op[op]['argument_correct']+=int(ok)
            ok=ok and d['target_kind']==real['target_kind']
            if ok and real['target_kind']=='position':
                error=np.linalg.norm(np.asarray(d['position'])[::2]-np.asarray(real['position'])[::2]);ok=bool(error<=12.)
            elif ok and real['target_kind'] in ('entity','squad'):ok=d.get('target_id')==real.get('target_id')
            by_op[op]['joint_correct']+=int(ok)
        if n<32:examples.append(dict(game=row['game'],ordinal=row['ordinal'],expected=real,prediction=d,
                                    queries=query_log))
        if n%100==0:progress(phase='free_query_whole_game_validation',completed=n,total=len(rows))
    macro=sum(c['opcode_correct']/c['n'] for c in by_op.values())/max(1,len(by_op))
    correct_families={name:sum(by_op[str(o)]['argument_correct'] for o in ops) for name,ops in
                      dict(production=[3],construction=[79],skills=[13,48],research=[15,45],attack=[43,47,52]).items()}
    dominance=max(predicted.values(),default=0)/max(1,len(rows))
    result=dict(rows=len(rows),unique_inference_frames=inference.cache_info().currsize,query_counts_scope='unique exact causal frames',per_opcode=dict(by_op),predicted_opcodes=predicted,queries=queries,counts=counts,
                macro_opcode_recall=macro,max_single_opcode_fraction=dominance,correct_actor_argument_families=correct_families,
                scope='learned free query choices AND learned actor/action; no demonstrated actor override',
                offline_short_test_eligible=bool(macro>=.15 and dominance<.9 and all(correct_families.values())),
                combat_ability_proved=False,examples=examples)
    model.train();return result


def run(output,steps=1600,batch_size=2,resume=None):
    assert resume is None, "menu-query successor starts from new weights"
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.time();seed=2026101912
    rng=random.Random(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    def progress(**v):write_json(output/'PROGRESS.json',dict(v,pid=os.getpid(),started=started,updated=time.time(),delete_data=False))
    olddir=W/'combat_rebuild/rebuild_run_003/training';old=json.loads((olddir/'MANIFEST.json').read_bytes())
    previous=json.loads((olddir/'RESULT.json').read_bytes())
    assert sha(previous['checkpoint']['path'])==previous['checkpoint']['sha256']
    vocabulary_result=json.loads((Path(resume)/'RESULT.json').read_bytes()) if resume else previous
    assert sha(vocabulary_result['checkpoint']['path'])==vocabulary_result['checkpoint']['sha256']
    vocabulary=torch.load(vocabulary_result['checkpoint']['path'],map_location='cpu',weights_only=False)
    contract=EncoderContract();contract.fields=Vocabulary(vocabulary['fields']);contract.categories=Vocabulary(vocabulary['categories'])
    del vocabulary # Vocabulary strings only, NO model/optimizer tensors are loaded.
    for symbol in contract.symbols:contract.categories.fit(symbol)
    contract.fields.fit('history/last_visible_age_ticks/')
    data=Data([g['compact'] for g in old['games']],contract);holdout=set(old['holdout_games'])
    train=[r for r in data.labels if r['game'] not in holdout];valid=[r for r in data.labels if r['game'] in holdout]
    assert not core_gaps(train),core_gaps(train)
    inputs=Inputs(data,'cpu');seen=set()
    for row in train:
        key=(row['game'],group(row['decision']))
        if key in seen:continue
        seen.add(key)
        for obs,_ in trajectory(row,inputs.frame(row),contract.catalogue):contract.fit_facts(obs['facts'])
    progress(phase='vocabulary_ready',real_train_rows=len(train),validation_rows=len(valid))
    manifest=dict(schema=SCHEMA,from_scratch=True,old_weights_loaded=[],all_parameters_trainable=True,
        train_entry=Path(__file__).name,query_label_provenance='generated relevant-menu curriculum; rule lookup targets independent of command argument; not observed AI query intent',
        query_query_cost=.02,query_budget=3,query_timings='generated queries; alternate genuine earlier-frame results; live timing unknown',
        games=data.manifest,train_games=old['train_games'],holdout_games=old['holdout_games'],train_rows=len(train),validation_rows=len(valid),
        train_coverage=coverage(train),all_original_commands_retained=True,seed=seed,batch_size=batch_size,
        basic_input='current visibility/positions, own resources/population, public map, observable event flags',
        detailed_input='explicit queries only; unit HP/models/body/equipment, production/tech/skills, catalogue; aged memory',
        catalogue_sha256=sha(W/'combat_rebuild/PUBLIC_ARMY_CATALOGUE.json'),
        source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    prior_used=set();resumed=None
    if resume is not None:
        prior=Path(resume);pr=json.loads((prior/'RESULT.json').read_bytes());assert pr['completed']
        assert sha(pr['checkpoint']['path'])==pr['checkpoint']['sha256']
        resumed=torch.load(pr['checkpoint']['path'],map_location='cpu',weights_only=False)
        assert resumed['schema']=='player_basic_view_explicit_queries_v1'
        pm=json.loads((prior/'MANIFEST.json').read_bytes())
        assert set(pm['holdout_games'])==holdout and pm['games']==manifest['games']
        assert resumed['manifest_sha256']==sha(prior/'MANIFEST.json')
        for name in ('query_input.py','policy_query.py','learning_query.py','query_curriculum.py','train_query.py'):
            assert sha(Path(__file__).with_name(name))==pm['source_pins'][str(Path(__file__).with_name(name))]
        # The numeric-memory module adds parameters; the vocabulary layout must
        # stay exactly aligned to the current query lineage before loading.
        assert all(contract.fields.values.get(k)==v for k,v in resumed['fields'].items())
        assert all(contract.categories.values.get(k)==v for k,v in resumed['categories'].items())
        prior_used={tuple(v) for v in json.loads((prior/'ACTUALLY_USED_COMMANDS.json').read_bytes())}
        manifest['current_query_lineage_source']=dict(path=pr['checkpoint']['path'],sha256=pr['checkpoint']['sha256'],
                                                     step=resumed['step'],previous_result_sha256=sha(prior/'RESULT.json'))
    write_json(output/'MANIFEST.json',manifest)
    device='cuda' if torch.cuda.is_available() else 'cpu';inputs.device=device
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.35)
    model=CombatPolicy(contract,64).to(device)
    if resumed is not None:
        for name in ('field.weight','category.weight'):
            old_weight=resumed['model'][name]
            if old_weight.shape!=model.state_dict()[name].shape:
                expanded=model.state_dict()[name].detach().cpu().clone()
                expanded[:len(old_weight)]=old_weight
                resumed['model'][name]=expanded
        loaded=model.load_state_dict(resumed['model'],strict=False)
        assert not loaded.unexpected_keys and all(k.startswith('numeric_memory.') for k in loaded.missing_keys)
        del resumed
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-5)
    groups=defaultdict(lambda:defaultdict(list));vg=defaultdict(list)
    for row in train:groups[row['decision']['opcode']][group(row['decision'])].append(row)
    for row in valid:vg[group(row['decision'])].append(row)
    quick=[r for rows in vg.values() for r in random.Random(seed).sample(rows,min(3,len(rows)))];ops=sorted(groups)
    baseline=evaluate(model,inputs,quick,progress);write_json(output/'BASELINE.json',baseline)
    gradients=Counter();heads=Counter();used=set(prior_used);losses=[];candidates=[]
    for step in range(1,steps+1):
        assert not (output/'STOP').exists(),'explicit stop'
        opt.zero_grad(set_to_none=True);total_batch=0.
        for _ in range(batch_size):
            if rng.random()<.25:row=rng.choice(train)
            else:
                op=rng.choice(ops);key=rng.choice(sorted(groups[op]));row=rng.choice(groups[op][key])
            previous_row=dict(row,index=row['index']-1)
            previous_frame=inputs.frame(previous_row) if row['index']>0 and step%2==0 else None
            stages=trajectory(row,inputs.frame(row),contract.catalogue,previous=previous_frame)
            # Query states and actual command states share trainable encoders.
            for obs,request in stages:
                x,px=inputs.encode(row,obs);total,terms=acquisition_loss(model,x,request)
                if request is None:
                    combat,ct=loss(model,x,px,row['decision']);total=total+combat;terms.update(ct)
                else:total=total/max(1,len(stages)-1)
                assert torch.isfinite(total);(total/batch_size).backward();total_batch+=float(total.detach())/batch_size
                heads.update(terms.keys())
            used.add((row['game'],row['ordinal']))
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        for n,p in model.named_parameters():
            if p.grad is not None and bool(torch.count_nonzero(p.grad)):gradients[n]+=1
        opt.step();losses.append(total_batch)
        if step%25==0:progress(phase='scratch_query_combat_training',step=step,steps=steps,
                              loss_last25=sum(losses[-25:])/len(losses[-25:]),used_real_commands=len(used))
        if step in {steps//2,steps}:
            metrics=evaluate(model,inputs,valid if step==steps else quick,progress)
            write_json(output/f'VALIDATION_{step:06d}.json',metrics)
            checkpoint=output/f'checkpoint_{step:06d}.pt'
            state=dict(schema=SCHEMA,model=model.state_dict(),width=64,fields=contract.fields.values,categories=contract.categories.values,
                       symbols=contract.symbols,step=step,from_scratch=True,old_weights_loaded=[],
                       manifest_sha256=sha(output/'MANIFEST.json'),catalogue_sha256=manifest['catalogue_sha256'],validation=metrics,
                       optimizer=opt.state_dict(),current_query_lineage_source=manifest.get('current_query_lineage_source'))
            torch.save(state,checkpoint);restored=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert all(torch.equal(v.detach().cpu(),restored['model'][k]) for k,v in model.state_dict().items())
            del restored
            candidates.append(dict(path=str(checkpoint),sha256=sha(checkpoint),reloaded_exact=True,step=step,validation=metrics))
    write_json(output/'ACTUALLY_USED_COMMANDS.json',sorted(used))
    result=dict(completed=True,from_scratch=True,old_weights_loaded=[],optimizer_steps=steps,
        checkpoint=candidates[-1],candidates=candidates,current_query_lineage_source=manifest.get('current_query_lineage_source'),query_label_provenance=manifest['query_label_provenance'],
        parameters={n:dict(requires_grad=p.requires_grad,changed=not torch.equal(initial[n],p.detach().cpu()),
                           nonzero_gradient_steps=gradients[n]) for n,p in model.named_parameters()},head_supervision=dict(heads),
        actual_unique_commands=len(used),used_manifest_sha256=sha(output/'ACTUALLY_USED_COMMANDS.json'),
        data_retained=True,combat_ability_proved=False,short_test_eligible=candidates[-1]['validation']['offline_short_test_eligible'],
        finished=time.time())
    write_json(output/'RESULT.json',result);progress(phase='completed',step=steps)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=800)
    p.add_argument('--batch-size',type=int,default=2);p.add_argument('--resume');args=p.parse_args();run(args.output,args.steps,args.batch_size,args.resume)
