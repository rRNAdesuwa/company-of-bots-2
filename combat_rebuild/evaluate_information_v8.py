from .train_information_v4 import *
from .query_input_v3 import QuerySession

@torch.no_grad()
def evaluate(selector,combat,inputs,rows,progress,*,sequential=False,query_only=False):
    selector.eval();combat.eval();frames=defaultdict(list)
    for r in rows:frames[(r['game'],r['index'])].append(r)
    queries=Counter();repeat=0;needs=Counter();hits=Counter();available=Counter();totals=Counter()
    by_op=defaultdict(Counter);predictions=Counter();examples=[];sessions={}
    for n,((game,index),labels) in enumerate(sorted(frames.items())):
        row=dict(game=game,index=index)
        q=sessions.setdefault(game,QuerySession(inputs.data.contract.catalogue)) if sequential else QuerySession(inputs.data.contract.catalogue)
        q.advance(inputs.frame(row),episode=game);q.begin_decision()
        calls=acquire(selector,q)
        for request,response,_ in calls:
            queries[request.kind]+=1;repeat+=int(response['repeated_unchanged'])
        obs=q.observation();memory={(h['kind'],h['target']) for h in obs['query_history']}
        required={request for r in labels if (request:=needed_request(r['decision'])) is not None}
        for request in required:
            needs[request.kind]+=1;hits[request.kind]+=int((request.kind,request.target) in memory)
        if not query_only:
            x,px=encode_inputs(inputs.data.contract,selector,obs,inputs.data.terrain[game],inputs.device)
            d,_=predict(combat,x,px,owner=inputs.data.readers[game].start['binding']['observer'])
            if d is not None:predictions[str(d['opcode'])]+=1
            for r in labels:
                real=r['decision'];op=str(real['opcode']);c=by_op[op];c['n']+=1
                admitted=exposed_label(inputs.data.contract,x,real);c['exposed_argument_and_actor']+=int(admitted)
                available[str(real['opcode'])]+=int(admitted)
                if d is None:continue
                ok=d['opcode']==real['opcode'];c['opcode_correct']+=int(ok)
                ok=ok and d['actor_id']==real['actor_id'];c['actor_opcode_correct']+=int(ok)
                ok=ok and d.get('argument_symbol')==real.get('argument_symbol');c['argument_correct']+=int(ok)
                ok=ok and d['target_kind']==real['target_kind']
                if ok and real['target_kind']=='position':ok=np.linalg.norm(np.array(d['position'])[::2]-np.array(real['position'])[::2])<=12.
                elif ok and real['target_kind'] in ('entity','squad'):ok=d.get('target_id')==real.get('target_id')
                c['joint_correct']+=int(ok)
            if len(examples)<16:examples.append(dict(game=game,index=index,queries=[r.__dict__ for r,_,_ in calls],prediction=d))
        if n%50==0:progress(phase='query_only_validation' if query_only else 'independent_free_validation',frames=n,total=len(frames),sequential=sequential)
    macro=sum(c['opcode_correct']/c['n'] for c in by_op.values())/max(1,len(by_op))
    families={name:sum(by_op[str(o)]['argument_correct'] for o in ops) for name,ops in
              dict(production=[3],construction=[79],skills=[13,48],research=[15,45],attack=[43,47]).items()}
    dominance=max(predictions.values(),default=0)/max(1,len(frames))
    result=dict(rows=len(rows),unique_frames=len(frames),sequential_memory=sequential,query_only=query_only,
        query_counts=queries,repeated_unchanged_responses=repeat,required_query_pairs=needs,queried_required_pairs=hits,
        required_pair_recall={k:hits[k]/v for k,v in needs.items()},per_opcode=dict(by_op),predicted_opcodes_per_frame=predictions,
        macro_opcode_recall=macro,correct_actor_argument_families=families,max_single_opcode_fraction=dominance,
        offline_short_test_eligible=bool(not query_only and macro>=.15 and dominance<.9 and all(families.values())),
        combat_ability_proved=False,examples=examples,expected_action_in_inference=False,
        limitation='Generated query-relevance recall is not expert-query accuracy; memory may contain aged values, not current availability.')
    selector.train();combat.train();return result

EVALUATION_VERSION='canonical_attack_commands_43_47'
