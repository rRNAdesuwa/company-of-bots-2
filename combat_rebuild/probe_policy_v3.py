"""Bounded memorization and field-sensitivity QA before another full run."""
import copy,json,random,time
from collections import Counter
import torch
from .compact import W,write_json
from .train import Data,group
from .policy_v3 import CombatPolicy,EncoderContract
from .learning_v3 import loss,predict,pointer_index
from .actions import OPS,DECODER

def run():
    torch.set_num_threads(2);torch.manual_seed(20261019);random.seed(20261019)
    output=W/'combat_rebuild/probe_v3';output.mkdir(exist_ok=False)
    manifest=json.loads((W/'combat_rebuild/rebuild_run_001/training/MANIFEST.json').read_bytes())
    data=Data([r['compact'] for r in manifest['games']]);rows=[];seen=set();frames=set()
    for row in data.labels:
        if row['game'] in manifest['holdout_games']:continue
        key=group(row['decision']);frame=(row['game'],row['index'])
        if key in seen:continue
        seen.add(key);frames.add(frame);rows.append(row)
    # Every selected row has a real causal input. Keep rare skills,
    # research and construction rather than evaluating only common movement.
    for row in rows:
        f=data.readers[row['game']].read(data.indices[row['game']][row['index']]);data.contract.fit_facts(f['facts'])
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.25)
    model=CombatPolicy(data.contract,64).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4)
    px=data.contract.public_tensors(device);inputs=[data.input(row,device) for row in rows];started=time.time();losses=[]
    def evaluate():
        model.eval();correct=Counter();predicted=Counter()
        with torch.no_grad():
            for row,x in zip(rows,inputs):
                d,t=predict(model,x,px,owner=data.readers[row['game']].start['binding']['observer'],actor_index_override=pointer_index(x,DECODER.actor_kind_for_opcode(row['decision']['opcode']),row['decision']['actor_id']))
                if d:
                    predicted[str(d['opcode'])]+=1
                    if d['opcode']==row['decision']['opcode']:correct['opcode']+=1
                    if d['opcode']==row['decision']['opcode'] and d['actor_id']==row['decision']['actor_id']:correct['actor']+=1
        model.train();return dict(correct=correct,predicted=predicted,n=len(rows))
    baseline=evaluate();steps=900
    # Four real decision groups per step; includes coincident observations.
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        selected=random.sample(range(len(rows)),4);batch_loss=0.
        for i in selected:
            total,terms=loss(model,inputs[i],px,rows[i]['decision']);assert torch.isfinite(total)
            (total/4).backward();batch_loss+=float(total.detach())/4
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step();losses.append(batch_loss)
        if step%50==0:
            write_json(output/'PROGRESS.json',dict(step=step,steps=steps,loss=sum(losses[-50:])/len(losses[-50:]),started=started,updated=time.time()))
        if step in (299,599,899):
            score=evaluate();write_json(output/f'SCORE_{step+1:04d}.json',score)
            if score['correct'].get('opcode',0)>=.95*len(rows) and score['correct'].get('actor',0)>=.8*len(rows):break
    score=evaluate();f=data.readers[rows[0]['game']].read(data.indices[rows[0]['game']][rows[0]['index']]);alt=copy.deepcopy(f)
    fs={a['field']:a for a in alt['facts'] if a['domain']=='economy_population' and a['subject']=='own_hud' and a['knowledge']=='current'}
    fs['manpower']['value'],fs['fuel']['value']=fs['fuel']['value'],fs['manpower']['value']
    with torch.no_grad():
        a,_=model.encode(data.contract.encode(f,data.terrain[rows[0]['game']],device))
        b,_=model.encode(data.contract.encode(alt,data.terrain[rows[0]['game']],device))
    result=dict(baseline=baseline,final=score,steps=step+1,seconds=time.time()-started,
        resource_swap_changes_encoding=float((a-b).abs().max()),scratch=True,old_weights_loaded=[],synthetic_swaps_QA_only=True,
        real_decision_groups=sorted(seen),validation_scope='conditional on actual actor; no global scheduling claim',memorization_probe_only=True,checkpoint_not_deployed=True,
        passed=score['correct'].get('opcode',0)>=.8*len(rows) and len(score['predicted'])>=8)
    write_json(output/'RESULT.json',result);print(json.dumps(result))

if __name__=='__main__':run()
