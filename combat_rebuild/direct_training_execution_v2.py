"""Same direct-MoE parameters and mathematics with CPU-prepared static indices.

This is an execution optimization, not a new information/ability claim. Input,
labels, public mechanics, masks and unknowns are unchanged. No trainable cache.
"""
from collections import Counter
import torch
from torch.nn import functional as F
from .direct_player_moe_v1 import CombatPolicy as OriginalPolicy
from .policy_v2 import pool
from .alignment import REQUIRED_DOMAINS
from .learning_query_v4 import actor_mask,argument_mask
from .learning_query_v3 import target_mask
from .learning_query_v2 import target_kind_mask,pointer_index
from .learning_supervision_v5 import target_index
from .actions import OPS,MOVEMENT,DECODER
from .action_family_sampling_v1 import family
from .sparse_experts_v1 import clear_routing_losses,routing_loss

class CombatPolicy(OriginalPolicy):
    def encode(self,x):
        if '_assigned_indices' not in x:return super().encode(x)
        f=self.facts(x);dom=pool(f,x['domain'],len(REQUIRED_DOMAINS),self.domain_gate);n=len(x['keys'])
        c=pool(f.index_select(0,x['_assigned_indices']),x['_assigned_actors'],n,self.actor_gate)
        c=c+pool(f.index_select(0,x['static_fact']),x['static_actor'],n,self.actor_gate)
        c=c+self.fact_count(torch.log1p(x['_assigned_counts'][:,None])/10.)
        c=c+self.kind(x['kind'])+self.relation(x['relation'])+self.position(x['position'])
        terrain=self.terrain(x['terrain']).mean(0)+self.coverage(x['coverage'])
        tokens=torch.cat((self.decision_token[None],terrain[None],dom,c),0)
        h=self.context(self.token_norm(tokens)[None])[0]
        g,c=h[0],h[2+len(REQUIRED_DOMAINS):]
        return self.global_output_norm(g+self.current_global(x['current_global'])),self.actor_output_norm(c+self.current_actor(x['current_actor']))


def prepare(contract,x,rows,weights,device):
    if x['field'].device.type!='cpu':raise ValueError('prepare authenticated constant masks on CPU')
    assigned=torch.where(x['assignment']>=0)[0]
    x=dict(x,_assigned_indices=assigned,_assigned_actors=x['assignment'].index_select(0,assigned),
        _assigned_counts=torch.bincount(x['assignment'].index_select(0,assigned),minlength=len(x['keys'])).float())
    masks=torch.stack([actor_mask(x,op) for op in OPS]);descriptors=[];exclusions=[]
    for row in rows:
        d=row['decision'];op=d['opcode'];actor=pointer_index(x,DECODER.actor_kind_for_opcode(op),d['actor_id'])
        am=argument_mask(contract,x,op,actor) if d.get('argument_symbol') else None
        argument=contract.symbol_index[d['argument_symbol']] if d.get('argument_symbol') else None
        reason='current_actor_or_option_unavailable' if not bool(masks[OPS.index(op),actor]) else 'current_argument_unavailable' if am is not None and not bool(am[argument]) else None
        if reason:exclusions.append(dict(ordinal=row['ordinal'],reason=reason));continue
        tk=d['target_kind'];item=dict(row=row,opcode=OPS.index(op),actor=actor,argument=argument,weight=weights[family(op)],labels={
            'actor':(actor,masks.any(0)),'opcode':(OPS.index(op),masks[:,actor]),
            'target_kind':(('none','position','entity','squad').index(tk),target_kind_mask(contract,op,d.get('argument_symbol'),'cpu'))})
        if argument is not None:item['labels']['argument']=(argument,am)
        if tk in ('entity','squad'):item['labels']['target']=(target_index(x,op,tk,d['target_id']),target_mask(x,op,tk))
        if tk=='position':
            target=torch.tensor([d['position'][0],d['position'][2]])/256.;valid=x['position'][:,2]>0
            distances=((x['position'][:,:2]-target)**2).sum(1).masked_fill(~valid,float('inf'));anchor=int(distances.argmin())
            if not bool(valid[anchor]):raise ValueError('no real position anchor')
            item['labels']['ground_anchor']=(anchor,valid);item['position_target']=target-x['position'][anchor,:2]
        if 'direction_bin' in d:item['labels']['direction']=(d['direction_bin'],None)
        if op not in (3,5,11,15,39,44,45,46,86,89):item['labels']['queue']=(int(d['queued']),None)
        if op==38 and tk=='position':item['labels']['movement']=(MOVEMENT.index(d['movement_variant']),None)
        if op==44:item['labels']['count']=(d['count']-1,None)
        if op in (5,46):item['labels']['cancel_index']=(d['queue_index'],None)
        for name,(target,mask) in item['labels'].items():
            if mask is not None and not bool(mask[target]):raise ValueError('demonstrated label excluded by inference mask: '+name)
        descriptors.append(item)
    def move(v):
        if isinstance(v,torch.Tensor):return v.to(device,non_blocking=True)
        if isinstance(v,dict):return {k:move(y) for k,y in v.items()}
        return v
    result=move(x)
    for item in descriptors:
        item['labels']={k:(target,None if mask is None else mask.to(device,non_blocking=True)) for k,(target,mask) in item['labels'].items()}
        if 'position_target' in item:item['position_target']=item['position_target'].to(device,non_blocking=True)
    return result,descriptors,exclusions


def grouped_objective(model,x,public_x,descriptors):
    if not descriptors:raise ValueError('empty admitted training group')
    clear_routing_losses(model);g,c=model.encode(x);public=model.public(public_x)
    device=g.device;n=len(descriptors)
    actors=torch.tensor([v['actor'] for v in descriptors],device=device);ops=torch.tensor([v['opcode'] for v in descriptors],device=device)
    arguments=torch.tensor([v['argument'] if v['argument'] is not None else 0 for v in descriptors],device=device)
    has_argument=torch.tensor([v['argument'] is not None for v in descriptors],device=device)
    own=c.index_select(0,actors);global_=g[None].expand(n,-1);op=model.op_embedding(ops)
    q=torch.cat((global_,op,own),-1)
    conditioned=own+public.index_select(0,arguments)*has_argument[:,None] if any(v['argument'] is not None for v in descriptors) else own
    state=torch.cat((global_,op,conditioned),-1)
    heads=dict(actor=model.actor_scores(g,c)[None].expand(n,-1),opcode=model.opcode(torch.cat((global_,own),-1)),
        argument=model.argument_query(q)@public.T,target_kind=model.target_kind(state),target=model.target_query(state)@c.T,
        ground_anchor=model.ground_anchor(state)@c.T,position=model.ground(state),direction=model.direction(state),
        queue=model.queue(state),count=model.count(state),cancel_index=model.cancel_index(state),movement=model.movement(state))
    total=None;denominator=0.;terms=Counter()
    for i,item in enumerate(descriptors):
        losses=[]
        for name,(target,mask) in item['labels'].items():
            scores=heads[name][i]
            if mask is not None:scores=scores.masked_fill(~mask,-1e9)
            losses.append(-scores.log_softmax(-1)[target]);terms[name]+=1
        if 'position_target' in item:
            losses.append(20*F.smooth_l1_loss(heads['position'][i],item['position_target']));terms['position']+=1
        value=sum(losses)*item['weight'];total=value if total is None else total+value;denominator+=item['weight']
    return total/denominator+routing_loss(model),terms
