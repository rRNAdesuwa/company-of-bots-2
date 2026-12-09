"""Scratch joint imitation, whole-game holdout and explicit capability coverage.

No deletion, old checkpoint, frozen encoder, tactical fallback or automatic
deployment is part of this trainer. A saved checkpoint is not combat acceptance.
"""
import argparse
from collections import Counter,OrderedDict,defaultdict
import hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from .compact import W,canonical,sha,write_json
from .bindings import FrameReader
from .policy import EncoderContract,CombatPolicy,SCHEMA
from .learning import loss,predict


def group(decision):return str(decision['opcode'])+':'+str(decision.get('argument_symbol') or '')


class Data:
    def __init__(self,roots,contract=None):
        self.contract=contract or EncoderContract();self.readers={};self.indices={};self.terrain={};self.labels=[];self.cache=OrderedDict()
        self.manifest=[];self.duplicates=0
        for root in map(Path,roots):
            result=json.loads((root/'RESULT.json').read_bytes());assert result['completed']
            alignment=json.loads((root/'ALIGNMENT.json').read_bytes());key=alignment['whole_game_split_key']
            assert key not in self.readers,'same original game repeated'
            self.readers[key]=FrameReader(root);self.indices[key]=[json.loads(l) for l in (root/'INDEX.jsonl').read_bytes().splitlines()]
            self.terrain[key]=dict(np.load(root/'terrain.npz'))
            seen=set();eligible=0
            for line in (root/'LABELS.jsonl').read_bytes().splitlines():
                row=json.loads(line)
                if not row['eligible']:continue
                k=(row['observation_index'],canonical(row['decision']))
                if k in seen:self.duplicates+=1;continue
                seen.add(k);eligible+=1;self.labels.append(dict(game=key,index=row['observation_index'],decision=row['decision'],ordinal=row['command_ordinal']))
            self.manifest.append(dict(game=key,compact=str(root),raw=self.readers[key].start['raw_output'],eligible_unique=eligible,
                pins={name:sha(root/name) for name in ('START.json','RESULT.json','INDEX.jsonl','LABELS.jsonl','ALIGNMENT.json','terrain.npz')}))

    def fit(self,progress):
        unique=sorted({(r['game'],r['index']) for r in self.labels})
        for n,(game,index) in enumerate(unique):
            frame=self.readers[game].read(self.indices[game][index]);self.contract.fit_facts(frame['facts'])
            if n%50==0:progress(dict(phase='fitting_full_input_vocabulary',completed=n,total=len(unique)))

    def input(self,row,device):
        key=(row['game'],row['index'])
        if key not in self.cache:
            frame=self.readers[key[0]].read(self.indices[key[0]][key[1]])
            self.cache[key]=self.contract.encode(frame,self.terrain[key[0]])
            if len(self.cache)>128:self.cache.popitem(last=False)
        self.cache.move_to_end(key);value=self.cache[key]
        # Terrain is shared by a game; no immutable rule embedding is frozen.
        out={k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in value.items()}
        out['public_actor_options']={k:v.to(device) for k,v in value['public_actor_options'].items()}
        return out


def coverage(rows):
    counts=Counter(group(r['decision']) for r in rows)
    return dict(counts)


def core_gaps(rows):
    counts=Counter(group(r['decision']) for r in rows);ops=Counter(r['decision']['opcode'] for r in rows);gaps=[]
    if sum(counts['79:'+s] for s in ('ebps:1610','ebps:1622','ebps:1618','ebps:1620'))<4:gaps.append('technology_buildings')
    if sum(counts['3:'+s] for s in ('sbps:141','sbps:134','sbps:170','sbps:112','sbps:116','sbps:176','sbps:182','sbps:178','sbps:172','sbps:184','sbps:180','sbps:159'))<8:gaps.append('technology_unlocked_units')
    for key in ('48:abilities:294','48:abilities:291'):
        if counts[key]<4:gaps.append(key)
    # Casting examples alone cannot teach the prerequisite research. Some AI
    # opening orders precede the first genuine UI bracket and are rightly
    # excluded; require a causally observed unlock in the training games.
    if counts['15:upgrade:2031776']<1:gaps.append('molotov_and_AT_grenade_package_research')
    if counts['48:abilities:314']<2:gaps.append('engineer_repair')
    if ops[15]+ops[45]<4:gaps.append('research_or_equipment_upgrades')
    if ops[43]+ops[47]+ops[52]<20:gaps.append('attack_and_retreat')
    return gaps


@torch.no_grad()
def evaluate(model,data,rows,px,device,progress):
    model.eval();groups=defaultdict(Counter);totals=Counter();position=[]
    for n,row in enumerate(rows):
        x=data.input(row,device);expected=row['decision'];guess,trace=predict(model,x,px,owner=data.readers[row['game']].start['binding']['observer'])
        g=groups[group(expected)];g['n']+=1;totals['n']+=1
        if guess:
            totals['predicted:'+str(guess['opcode'])]+=1
            op=guess['opcode']==expected['opcode'];g['opcode_correct']+=int(op)
            actor=op and guess['actor_id']==expected['actor_id'];g['actor_correct']+=int(actor)
            argument=actor and guess.get('argument_symbol')==expected.get('argument_symbol');g['argument_correct']+=int(argument)
            if argument and guess['target_kind']==expected['target_kind']:
                if expected['target_kind']=='position':
                    error=float(np.linalg.norm(np.asarray(guess['position'])[::2]-np.asarray(expected['position'])[::2]));position.append(error)
                    g['target_within_12m']+=int(error<=12)
                elif expected['target_kind'] in ('entity','squad'):g['exact_target']+=int(guess.get('target_id')==expected.get('target_id'))
                else:g['exact_target']+=1
        if n%100==0:progress(dict(phase='whole_game_validation',completed=n,total=len(rows)))
    macro=sum(g['opcode_correct']/g['n'] for g in groups.values())/max(1,len(groups))
    natural=sum(g['opcode_correct'] for g in groups.values())/max(1,len(rows))
    model.train();return dict(per_action={k:dict(v) for k,v in groups.items()},totals=dict(totals),
        macro_opcode_recall=macro,natural_opcode_accuracy=natural,
        conditional_position_error_median=float(np.median(position)) if position else None,
        validation_all_rows=True,combat_ability_proved=False)


def train(roots,output,steps=4000,seed=20261016):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.time()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    def progress(value):write_json(output/'PROGRESS.json',dict(value,pid=os.getpid(),started=started,updated=time.time(),delete_data=False))
    data=Data(roots);games=sorted(data.readers);assert len(games)>=3,'whole-game split requires at least three games'
    random.Random(seed).shuffle(games);holdout=set(games[-max(1,len(games)//5):])
    train_rows=[r for r in data.labels if r['game'] not in holdout];valid_rows=[r for r in data.labels if r['game'] in holdout]
    gaps=core_gaps(train_rows)
    manifest=dict(schema=SCHEMA,from_scratch=True,old_weights_loaded=[],all_parameters_trainable=True,
        games=data.manifest,train_games=[g for g in games if g not in holdout],holdout_games=sorted(holdout),
        train_rows=len(train_rows),validation_rows=len(valid_rows),train_coverage=coverage(train_rows),validation_coverage=coverage(valid_rows),
        identical_same_frame_intent_duplicates=data.duplicates,core_coverage_gaps=gaps,
        all_original_commands_retained=True,source_pins={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    write_json(output/'MANIFEST.json',manifest)
    if gaps:
        write_json(output/'COVERAGE_BLOCKED.json',dict(missing=gaps,optimizer_started=False,requires_better_real_demonstrations=True))
        raise ValueError('do not repeat motion-only training; missing actual demonstrations: '+repr(gaps))
    data.fit(progress);contract=data.contract
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.20)
    model=CombatPolicy(contract,64).to(device);assert all(p.requires_grad for p in model.parameters())
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()};optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-5)
    px=contract.public_tensors(device)
    baseline=evaluate(model,data,valid_rows,px,device,progress);write_json(output/'BASELINE.json',baseline)
    counts=Counter(group(r['decision']) for r in train_rows)
    weights=[counts[group(r['decision'])]**-.65 for r in train_rows]
    chooser=random.Random(seed);used=set();supervision=Counter();nonzero=Counter();losses=[];best=None
    for step in range(1,steps+1):
        row=chooser.choices(train_rows,weights=weights,k=1)[0];x=data.input(row,device)
        optimizer.zero_grad(set_to_none=True);total,terms=loss(model,x,px,row['decision']);assert torch.isfinite(total)
        total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        for name,p in model.named_parameters():
            if p.grad is not None and bool(torch.count_nonzero(p.grad)):nonzero[name]+=1
        optimizer.step();used.add((row['game'],row['ordinal']));supervision.update(terms.keys());losses.append(float(total.detach()))
        if step%25==0:progress(dict(phase='scratch_joint_training',step=step,total_steps=steps,loss_mean_last_25=sum(losses[-25:])/25,
            actual_unique_used_commands=len(used),head_supervision=dict(supervision)))
        if step in {steps//2,steps}:
            metrics=evaluate(model,data,valid_rows,px,device,progress);write_json(output/f'VALIDATION_{step:06d}.json',metrics)
            state=dict(schema=SCHEMA,model=model.state_dict(),width=64,fields=contract.fields.values,categories=contract.categories.values,
                symbols=contract.symbols,step=step,from_scratch=True,old_weights_loaded=[],manifest_sha256=sha(output/'MANIFEST.json'),
                catalogue_sha256=sha(Path(__file__).with_name('PUBLIC_ARMY_CATALOGUE.json')),validation=metrics)
            checkpoint=output/f'checkpoint_{step:06d}.pt';torch.save(state,checkpoint)
            loaded=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert all(torch.equal(v.detach().cpu(),loaded['model'][k]) for k,v in model.state_dict().items())
            candidate=dict(path=str(checkpoint),sha256=sha(checkpoint),step=step,validation=metrics,reloaded_exact=True)
            if best is None or metrics['macro_opcode_recall']>best['validation']['macro_opcode_recall']:best=candidate
    write_json(output/'ACTUALLY_USED_COMMANDS.json',sorted(used))
    changes={n:dict(nonzero_gradient_steps=nonzero[n],changed=not torch.equal(initial[n],p.detach().cpu())) for n,p in model.named_parameters()}
    result=dict(completed=True,optimizer_steps=steps,from_scratch=True,old_weights_loaded=[],checkpoint=best,
        baseline=baseline,parameters=changes,head_supervision=dict(supervision),actual_unique_commands=len(used),
        used_manifest_sha256=sha(output/'ACTUALLY_USED_COMMANDS.json'),data_retained=True,finished=time.time(),
        combat_ability_proved=False,model_test_required=True,training_coverage=coverage(train_rows))
    write_json(output/'RESULT.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=4000)
    a=p.parse_args();train(a.roots,a.output,a.steps)
