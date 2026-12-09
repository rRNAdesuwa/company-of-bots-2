"""Read-only post-training verification of freshness and actual disclosure.

Never starts a game or bypasses the deployment gate. Cold replay and sequential
replay are independent; timings are local inference, not real UI acquisition.
"""
import argparse,json,time
from collections import Counter,defaultdict
from pathlib import Path
import torch
from .compact import sha,write_json
from .train import Data
from .information_training_io_v2 import Inputs
from .information_selector_v2 import InformationSelector,needed_request
from .policy_information_v2 import EncoderContract,CombatPolicy,Vocabulary,SCHEMA,verify_parameter_separation,encode_inputs
from .train_information_v1 import exposed_label
from .learning_query_v2 import predict
from .query_input_v2 import QuerySession

def run(training):
    root=Path(training);result=json.loads((root/'RESULT.json').read_bytes());manifest=json.loads((root/'MANIFEST.json').read_bytes())
    assert result['completed'] and result['from_scratch'] and result['independent_models']
    cp=result['checkpoint'];assert sha(cp['path'])==cp['sha256']
    state=torch.load(cp['path'],map_location='cpu',weights_only=False)
    assert state['schema']==SCHEMA and state['manifest_sha256']==sha(root/'MANIFEST.json')
    assert all(sha(p)==v for p,v in manifest['source_pins'].items())
    c=EncoderContract();c.fields=Vocabulary(state['fields']);c.categories=Vocabulary(state['categories'])
    assert c.symbols==state['symbols']
    selector=InformationSelector(c.symbols,state['blueprints'],width=state['selector_width'],content_width=state['width'])
    combat=CombatPolicy(c,state['width']);selector.load_state_dict(state['information'],strict=True);combat.load_state_dict(state['combat'],strict=True)
    verify_parameter_separation(selector,combat);torch.set_num_threads(2);selector.eval();combat.eval()
    data=Data([g['compact'] for g in manifest['games']],c);inputs=Inputs(data,'cpu');frames=defaultdict(list)
    for r in data.labels:
        if r['game'] in manifest['holdout_games']:frames[(r['game'],r['index'])].append(r)
    output={};checks=[]
    with torch.no_grad():
        for sequential in (False,True):
            session={};stats=defaultdict(Counter);query_counts=Counter();elapsed=[];exposed=Counter();q_fields=defaultdict(Counter)
            for n,((game,index),rows) in enumerate(sorted(frames.items())):
                q=session.setdefault(game,QuerySession(c.catalogue)) if sequential else QuerySession(c.catalogue)
                q.advance(inputs.frame(dict(game=game,index=index)),episode=game);q.begin_decision()
                for _ in range(q.max_queries):
                    begin=time.perf_counter();request,_=selector.choose(q.observation());elapsed.append(time.perf_counter()-begin)
                    if request is None:break
                    answer=q.answer(request);query_counts[request.kind]+=1
                    q_fields[request.kind]['answers']+=1;q_fields[request.kind]['facts_returned']+=len(answer['facts'])
                    q_fields[request.kind]['answers_with_native_facts']+=int(bool(answer['facts']))
                    q_fields[request.kind]['answers_with_unknown_status']+=int(answer['status']=='unknown')
                    q_fields[request.kind]['native_menu_fields']+=sum(f['subject'].startswith('ui_command:') for f in answer['facts'])
                observation=q.observation();history={(h['kind'],h['target']):h for h in observation['query_history']}
                for request in {req for r in rows if (req:=needed_request(r['decision'])) is not None}:
                    h=history.get((request.kind,request.target));v=stats[request.kind];v['required_pairs']+=1
                    if h is None:v['absent']+=1
                    elif h['status']=='unknown':v['unknown_answer']+=1
                    elif h['age_ticks']==0:v['fresh_answered']+=1
                    else:v['historical_answered']+=1
                x,px=encode_inputs(c,selector,observation,data.terrain[game])
                for row in rows:exposed[str(row['decision']['opcode'])]+=int(exposed_label(c,x,row['decision']))
                if not sequential and n<16:
                    d,_=predict(combat,x,px,owner=data.readers[game].start['binding']['observer'])
                    old=result['validation']['cold']['examples'][n]
                    previous=old['prediction'];a=dict(d or {});b=dict(previous or {})
                    pa=a.pop('position',None);pb=b.pop('position',None)
                    position_close=(pa==pb) if pa is None or pb is None else max(abs(x-y) for x,y in zip(pa,pb))<=1e-3
                    check=dict(game=game,index=index,checkpoint_reload_prediction_matches=(d==previous),
                               semantic_command_matches=(a==b and position_close))
                    checks.append(check)
                if n%100==0:write_json(root/'POST_AUDIT_PROGRESS.json',dict(sequential=sequential,frames=n,total=len(frames),at=time.time()))
            elapsed.sort()
            output['sequential' if sequential else 'cold']=dict(frames=len(frames),query_counts=query_counts,query_response_fields=dict(q_fields),
                requirements_by_kind=dict(stats),exposed_command_grammar_by_opcode=exposed,
                inference_cpu_seconds=dict(median=elapsed[len(elapsed)//2],p95=elapsed[int(.95*len(elapsed))]))
    result=dict(completed=True,all_holdout_frames=True,checks=checks,exact_reload_predictions_all_match=all(c['checkpoint_reload_prediction_matches'] for c in checks),
        semantic_reload_predictions_all_match=all(c['semantic_command_matches'] for c in checks),
        source_pins_verified=len(manifest['source_pins']),parameter_sets_disjoint=True,results=output,
        limitation='Answered with public option names does not prove current native availability; exposed grammar is not successful execution. No game was run.',
        combat_ability_proved=False,training_result_sha256=sha(root/'RESULT.json'),finished=time.time())
    write_json(root/'POST_AUDIT_RESULT.json',result);print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('training');a=p.parse_args();run(a.training)
