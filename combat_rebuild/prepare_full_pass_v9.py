"""Prepare a complete pass over training frames, reusing differentiable encodings."""
from pathlib import Path

root = Path(__file__).parent
source = (root / "train_information_resume_v8.py").read_text(encoding="utf8")
source = source.replace("from .learning_query_v2 import loss",
                       "from .learning_query_v2 import loss,masked_ce,pointer_index\n"
                       "from .policy import actor_mask\nfrom .actions import OPS,DECODER\n"
                       "from .frame_loss_cache import FrameLossCache")
source = source.replace("information_run_007", "information_run_008")
source = source.replace("source['combat_steps']==800", "source['combat_steps']==600")
source = source.replace("def run(output,steps=1200):", "def run(output,steps=0):")
source = source.replace("type=int,default=1200", "type=int,default=0")
anchor = "    root=Path(output);root.mkdir(exist_ok=False);started=time.time()"
addition = """    frame_groups=defaultdict(list)
    for row in train:frame_groups[(row['game'],row['index'])].append(row)
    game_order=sorted({key[0] for key in frame_groups});rng.shuffle(game_order)
    ordered=[key for game in game_order for key in sorted(frame_groups) if key[0]==game]
    if steps>0:ordered=ordered[:steps]
    steps=len(ordered)
"""
assert anchor in source
source = source.replace(anchor, addition + anchor)
source = source.replace("manifest['parameter_auxiliary_weight']=.25",
                        "manifest['parameter_auxiliary_weight']=.1\n"
                        "    manifest.pop('decision_sampling_probabilities',None)\n"
                        "    manifest['ordered_frames']=ordered\n"
                        "    manifest['complete_frame_pass']=len(ordered)==len(frame_groups)\n"
                        "    manifest['training']='One chronological pass per whole training game; all demonstrated commands in each frame; one differentiable encoder graph per information state; acquired-menu identity fixed; no training-game leakage into holdout.'")
start = source.index("        for step in range(1,steps+1):")
end = source.index("        cold=evaluate(", start)
loop = """        sessions={}
        actor_only=Counter()
        for step,(game,index) in enumerate(ordered,1):
            if (root/'STOP').exists():raise RuntimeError('explicit stop')
            so.zero_grad(set_to_none=True);co.zero_grad(set_to_none=True)
            for _ in range(2):
                family=rng.choice(sorted(features['cases']));t,p,f=rng.choice(features['cases'][family])
                qloss,_=selector.relevance_loss_encoded(t,p,f);(qloss/2).backward()
            frame=inputs.frame(dict(game=game,index=index))
            q=sessions.setdefault(game,QuerySession(c.catalogue))
            if q.frame is not None:
                assert q.frame['completed_tick']<=frame['completed_tick']
                temporal_contexts['real_prior_frame']+=1
            q.advance(frame,episode=game);q.begin_decision();acquire(selector,q)
            obs=q.observation();contexts['autonomous_temporal_queries']+=1
            x,px=encode_inputs(c,selector,obs,data.terrain[game])
            cache=FrameLossCache(combat,x,px)
            masks=torch.stack([actor_mask(x,op) for op in OPS])
            terms_list=[]
            labels=frame_groups[(game,index)]
            for row in labels:
                key=group(row['decision']);attempted[key]+=1
                if exposed_label(c,x,row['decision']):
                    total,terms=cache.loss(row['decision']);terms_list.append(total)
                    admitted[key]+=1;heads.update(terms.keys());used.add((row['game'],row['ordinal']))
                else:
                    skips[key]+=1
                    # Actor supervision requires no undisclosed argument value.
                    actor=pointer_index(x,DECODER.actor_kind_for_opcode(row['decision']['opcode']),row['decision']['actor_id'])
                    if bool(masks.any(0)[actor]):
                        g,cs=cache.encoded
                        terms_list.append(masked_ce(combat.actor_scores(g,cs),actor,masks.any(0)))
                        actor_only[key]+=1;heads['actor_only']+=1;used.add((row['game'],row['ordinal']))
            value=0.
            if terms_list:
                total=sum(terms_list)/len(terms_list);assert torch.isfinite(total)
                total.backward();value=float(total.detach())
            # Rare parameter supervision uses the same raw frame. Its query
            # curriculum is explicit; it never supplies the inference actor.
            auxiliary_groups=defaultdict(list)
            for row in labels:
                if row['decision']['opcode'] in ARGUMENTS:
                    auxiliary_groups[(DECODER.actor_kind_for_opcode(row['decision']['opcode']),row['decision']['actor_id'],row['decision']['opcode'])].append(row)
            for rows in auxiliary_groups.values():
                view=trajectory(rows[0],frame,c.catalogue)[-1][0]
                ax,ap=encode_inputs(c,selector,view,data.terrain[game]);aux_cache=FrameLossCache(combat,ax,ap)
                losses=[]
                for row in rows:
                    assert exposed_label(c,ax,row['decision'])
                    _,terms=aux_cache.loss(row['decision'])
                    losses.append(sum(v for name,v in terms.items() if name not in ('actor','opcode')))
                    parameter_auxiliary[group(row['decision'])]+=1
                    used.add((row['game'],row['ordinal']))
                    heads.update('parameter_auxiliary/'+n for n in terms if n not in ('actor','opcode'))
                (.1*sum(losses)/max(1,len(losses)*len(auxiliary_groups))).backward()
            for family,model in [('information',selector),('combat',combat)]:
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                for name,parameter in model.named_parameters():
                    if parameter.grad is not None and bool(parameter.grad.abs().sum()):gradients[family][name]+=1
            so.step();co.step()
            if step%200==0:save(f'checkpoint_{step:06d}.pt')
            if step%100==0:progress(phase='complete_chronological_frame_pass',step=step,total=steps,
                loss=value,seen_commands=sum(attempted.values()),admitted=sum(admitted.values()),
                actor_only=sum(actor_only.values()),excluded_by_missing_queries=sum(skips.values()),
                parameter_auxiliary=sum(parameter_auxiliary.values()))
            if step in (500,1500):
                write_json(root/f'DIAGNOSTIC_{step:06d}.json',evaluate(selector,combat,inputs,quick,progress,sequential=True))
"""
source = source[:start] + loop + source[end:]
source = source.replace("parameter_auxiliary_groups=parameter_auxiliary,temporal_contexts=",
    "actor_only_action_groups=actor_only,complete_frame_pass=manifest['complete_frame_pass'],"
    "seen_commands=sum(attempted.values()),parameter_auxiliary_groups=parameter_auxiliary,temporal_contexts=")
target = root / "train_information_full_pass_v9.py"
assert not target.exists()
compile(source, str(target), "exec")
target.write_text(source, encoding="utf8")
print(target)
