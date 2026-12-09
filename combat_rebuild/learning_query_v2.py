"""Joint supervision, authored target syntax and seeded learned sampling.

Sampling is optional; evaluation defaults to argmax. No fallback action, frozen
head or tactical action substitution is present.
"""
import torch
from torch.nn import functional as F
from .actions import OPS,DECODER,ARGUMENTS,MOVEMENT
from .policy import actor_mask
from .policy_query_v3 import argument_mask
from .policy_query import query_mask
from .query_input import KINDS, Request


def acquisition_loss(model, x, request):
    """Auxiliary query curriculum, not a recorded expert query label."""
    g, c = model.encode(x)
    gate = model.query_gate(g)
    terms = {'query_or_act': masked_ce(gate, int(request is not None)),
             'simulated_query_cost': .02*gate.softmax(-1)[1]}
    if request is not None:
        assert x['queries_remaining'] > 0
        kind = KINDS.index(request.kind)
        terms['query_kind'] = masked_ce(model.query_kind(g), kind)
        index = model.contract.symbol_index[request.target] if request.kind == 'catalogue' else x['subjects'].index(request.target)
        terms['query_target'] = masked_ce(model.query_scores(g, c, kind), index, query_mask(x, kind))
    return sum(terms.values()), terms


@torch.no_grad()
def choose_query(model, x, *, temperature=0., generator=None):
    g, c = model.encode(x)
    trace = {}
    def choose(name, scores, mask=None):
        if mask is not None:
            if not bool(mask.any()): return None
            scores = scores.masked_fill(~mask, -1e9)
        p = (scores/max(temperature, 1e-6)).softmax(-1) if temperature else scores.softmax(-1)
        i = int(torch.multinomial(p, 1, generator=generator)) if temperature else int(scores.argmax())
        trace[name] = dict(index=i, probability=float(p[i]))
        return i
    if x['queries_remaining'] <= 0: return None, dict(query_budget_exhausted=True)
    if choose('query_or_act', model.query_gate(g)) == 0: return None, trace
    valid = torch.tensor([query_mask(x, k) is None or bool(query_mask(x, k).any()) for k in range(len(KINDS))], device=g.device)
    kind = choose('query_kind', model.query_kind(g), valid)
    index = choose('query_target', model.query_scores(g, c, kind), query_mask(x, kind))
    if index is None: return None, dict(trace, unavailable_query_target=True)
    target = model.contract.symbols[index] if KINDS[kind] == 'catalogue' else x['subjects'][index]
    return Request(KINDS[kind], target), trace


def target_kind_mask(contract,op,symbol,device):
    allowed=set(DECODER.target_options(op))
    if symbol and symbol.startswith('abilities:'):
        bp=contract.catalogue.symbols[symbol]
        target=contract.catalogue.data['entries'][bp]['authored_rules'].get('ability_bag',{}).get('target')
        # Public UI target syntax, not a tactical prescription. Unknown authored
        # target semantics retain the calibrated command routes for native checks.
        known={'tp_position':{'position'},'tp_squad':{'squad'},'tp_entity':{'entity'},
               'tp_entity_and_squad_entity':{'entity','squad'},'tp_none':{'none'}}
        if target in known:allowed &= known[target]
    return torch.tensor([k in allowed for k in ('none','position','entity','squad')],device=device)


def masked_ce(scores,target,mask=None):
    if mask is not None:
        if not bool(mask[target]):raise ValueError('demonstrated label excluded by inference mask')
        scores=scores.masked_fill(~mask,-1e9)
    return F.cross_entropy(scores[None],torch.tensor([target],device=scores.device))


def pointer_index(x,kind,identity):
    key=(kind,identity)
    if kind=='player':return len(x['keys'])-1
    if key in x['keys']:return x['keys'].index(key)
    if kind=='entity' and ('point',identity) in x['keys']:return x['keys'].index(('point',identity))
    raise ValueError('label identity absent from causal pointer table')


def loss(model,x,public_x,decision,public=None):
    g,c=model.encode(x);public=model.public(public_x) if public is None else public;op=decision['opcode'];oi=OPS.index(op)
    actor=pointer_index(x,DECODER.actor_kind_for_opcode(op),decision['actor_id'])
    masks=torch.stack([actor_mask(x,o) for o in OPS])
    terms={'actor':masked_ce(model.actor_scores(g,c),actor,masks.any(0))}
    terms['opcode']=masked_ce(model.opcode_scores(g,c,actor),oi,masks[:,actor])
    symbol=decision.get('argument_symbol');argument=model.contract.symbol_index[symbol] if symbol else None
    h=model.decode(g,c,public,op_index=oi,actor_index=actor,argument_index=argument)
    if argument is not None:
        terms['argument']=masked_ce(h['argument'],argument,argument_mask(model.contract,x,op,actor))
    tk=decision['target_kind'];ti=('none','position','entity','squad').index(tk)
    mask=target_kind_mask(model.contract,op,symbol,g.device)
    terms['target_kind']=masked_ce(h['target_kind'],ti,mask)
    if tk in ('entity','squad'):
        target=pointer_index(x,tk,decision['target_id'])
        kindmask=(x['kind']==2) if tk=='squad' else ((x['kind']==1)|(x['kind']==3))
        if op==49 and tk=='squad':kindmask=kindmask & x['own']
        terms['target']=masked_ce(h['target'],target,kindmask)
    if tk=='position':
        target=torch.tensor([decision['position'][0],decision['position'][2]],device=g.device)/256.
        mask=x['position'][:,2]>0
        distances=((x['position'][:,:2]-target)**2).sum(1).masked_fill(~mask,float('inf'))
        anchor=int(distances.argmin());assert bool(mask[anchor]),'no real position anchor'
        terms['ground_anchor']=masked_ce(h['ground_anchor'],anchor,mask)
        terms['position']=20*F.smooth_l1_loss(h['position'],target-x['position'][anchor,:2])
    if 'direction_bin' in decision:terms['direction']=masked_ce(h['direction'],decision['direction_bin'])
    if op not in (3,5,11,15,39,44,45,46,86,89):terms['queue']=masked_ce(h['queue'],int(decision['queued']))
    if op==38 and tk=='position':terms['movement']=masked_ce(h['movement'],MOVEMENT.index(decision['movement_variant']))
    if op==44:terms['count']=masked_ce(h['count'],decision['count']-1)
    if op in (5,46):terms['cancel_index']=masked_ce(h['cancel_index'],decision['queue_index'])
    return sum(terms.values()),terms


@torch.no_grad()
def predict(model,x,public_x,*,owner,temperature=0.,generator=None,actor_index_override=None,actor_temperature=None):
    g,c=model.encode(x);public=model.public(public_x)
    masks=torch.stack([actor_mask(x,o) for o in OPS])
    choice_trace={}
    def choose(name,scores,mask=None):
        temp=actor_temperature if name=='actor' and actor_temperature is not None else temperature
        logits=scores if mask is None else scores.masked_fill(~mask,-1e9)
        if temp>0:
            probability=(logits/temp).softmax(-1)
            index=int(torch.multinomial(probability,1,generator=generator))
        else:
            probability=logits.softmax(-1);index=int(logits.argmax())
        choice_trace[name]=dict(index=index,probability=float(probability[index]),temperature=temp)
        return index
    if not bool(masks.any()):return None,dict(reason='no_current_owned_command_actor')
    actor_logits=model.actor_scores(g,c).masked_fill(~masks.any(0),-1e9)
    scheduler_greedy_actor=int(actor_logits.argmax())
    actor=choose('actor',actor_logits) if actor_index_override is None else actor_index_override
    if not bool(masks[:,actor].any()):return None,dict(reason='specified_actor_has_no_calibrated_route')
    oi=choose('opcode',model.opcode_scores(g,c,actor),masks[:,actor]);op=OPS[oi]
    h=model.decode(g,c,public,op_index=oi,actor_index=actor)
    symbol=None;argument=None
    if op in ARGUMENTS:
        am=argument_mask(model.contract,x,op,actor)
        if not bool(am.any()):return None,dict(reason='no_public_option_for_predicted_actor',opcode=op)
        argument=choose('argument',h['argument'],am);symbol=model.contract.symbols[argument]
        h=model.decode(g,c,public,op_index=oi,actor_index=actor,argument_index=argument)
    km=target_kind_mask(model.contract,op,symbol,g.device)
    if not bool(km.any()):return None,dict(reason='authored_ability_has_no_calibrated_target_route',opcode=op)
    ti=choose('target_kind',h['target_kind'],km);tk=('none','position','entity','squad')[ti]
    identity=owner if x['keys'][actor][0]=='player' else x['keys'][actor][1]
    d=dict(opcode=op,actor_id=identity,target_kind=tk,argument_symbol=symbol,queued=False)
    if tk in ('entity','squad'):
        mask=x['kind']==2 if tk=='squad' else (x['kind']==1)|(x['kind']==3)
        if op==49 and tk=='squad':mask=mask & x['own']
        if not bool(mask.any()):return None,dict(reason='no_observable_target_of_predicted_type',opcode=op)
        target=choose('target',h['target'],mask);d['target_id']=x['keys'][target][1]
    if tk=='position':
        mask=x['position'][:,2]>0
        if not bool(mask.any()):return None,dict(reason='no_current_observed_position_anchor',opcode=op)
        anchor=choose('ground_anchor',h['ground_anchor'],mask)
        pos=((h['position']+x['position'][anchor,:2])*256.).cpu().tolist();d['position']=[pos[0],0.,pos[1]]
    if op not in (3,5,11,15,39,44,45,46,86,89):d['queued']=bool(choose('queue',h['queue']))
    if op==38:
        d['movement_variant']=MOVEMENT[choose('movement',h['movement'])] if tk=='position' else 'move'
    if op==79 or d.get('movement_variant') in ('move_facing','reverse_facing'):d['direction_bin']=choose('direction',h['direction'])
    if op==44:d['count']=1+choose('count',h['count'])
    if op in (5,46):d['queue_index']=choose('cancel_index',h['cancel_index'])
    return d,dict(opcode=op,actor_index=actor,argument_index=argument,
        all_choices_from_model=actor_index_override is None,demonstrated_actor_conditioned=actor_index_override is not None,
        scheduler_greedy_actor=scheduler_greedy_actor,scheduler_greedy_key=x['keys'][scheduler_greedy_actor],
        scheduler_actor_probability=float(actor_logits.softmax(-1)[actor]),choices=choice_trace)

