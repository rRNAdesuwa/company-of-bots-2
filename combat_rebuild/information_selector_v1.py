"""Independent, multilabel query ranking and SE-style acquired-content gates.

Rank inputs are the disclosed basic view and query-memory metadata only. Runtime
IDs are pointers, never learned categorical values. Training relevance labels
are generated from groups of real commands, not recorded expert query intent.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .query_input_v2 import KINDS, Request, EVENT_FIELDS, basic_fact
from .policy_v4 import GLOBAL_FIELDS, known_number
from .actions import DECODER

SCHEMA='independent_information_selector_se_v1'
EVENTS=tuple(sorted(EVENT_FIELDS))
ACTOR_DIM=3+len(EVENTS)*2+4
GLOBAL_DIM=len(GLOBAL_FIELDS)*2+4

def needed_request(decision):
    kind=DECODER.actor_kind_for_opcode(decision['opcode'])
    target='own_commander' if kind=='player' else f"{kind}:{decision['actor_id']}"
    family={3:'production',13:'skills',15:'technology',45:'technology',48:'skills',79:'technology'}.get(decision['opcode'],'unit_details')
    return Request('commander' if kind=='player' else family,target)

def relevant_requests(rows,observation):
    # All compatible real commands at one causal frame are positive, rather
    # than forcing simultaneous production/skill intents to exclude each other.
    result={needed_request(r['decision']) for r in rows}
    exposed={s for v in observation['query_options'].values() for names in v.values() for s in names}
    for row in rows:
        symbol=row['decision'].get('argument_symbol')
        if symbol in exposed:result.add(Request('catalogue',symbol))
    return result

class InformationSelector(nn.Module):
    def __init__(self,symbols,blueprints,*,width=32,content_width=64):
        super().__init__();self.symbols=list(symbols);self.symbol_index={s:i+1 for i,s in enumerate(symbols)}
        self.blueprints=list(blueprints);self.bp_index={s:i+1 for i,s in enumerate(blueprints)}
        self.width=width;self.content_width=content_width
        self.name=nn.Embedding(len(symbols)+1,width);self.blueprint=nn.Embedding(len(blueprints)+1,width)
        self.kind=nn.Embedding(len(KINDS),width);self.actor_type=nn.Embedding(4,width);self.relation=nn.Embedding(3,width)
        self.actor=nn.Sequential(nn.Linear(ACTOR_DIM,width),nn.GELU(),nn.Linear(width,width))
        self.global_=nn.Sequential(nn.Linear(GLOBAL_DIM,width),nn.GELU(),nn.Linear(width,width))
        self.memory=nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,width))
        self.rank=nn.Sequential(nn.Linear(width*4,width*2),nn.GELU(),nn.Linear(width*2,1))
        # This module receives already disclosed encodings only. Its weights
        # belong to the information model, independently of the combat encoder.
        self.content_se=nn.Sequential(nn.Linear(content_width*2,content_width),nn.GELU(),nn.Linear(content_width,content_width))

    @property
    def device(self):return next(self.parameters()).device

    def tensors(self,observation):
        assert observation.get('schema')=='player_basic_view_explicit_queries_v1','private evidence cannot enter selector'
        candidates=observation['bindings']['candidates'];subjects={c['subject'] for c in candidates}
        # No full fact encoder and no static rule lookup in the acquisition path.
        facts={(f['domain'],f['subject'],f['field']):f['value'] for f in observation['facts']
               if f['knowledge']=='current' and basic_fact(f,subjects)}
        hud=[]
        for key,scale in GLOBAL_FIELDS:hud.extend(known_number(facts.get(('economy_population','own_hud',key)),scale))
        hud.extend([sum(c['known_relation']==r for c in candidates)/20. for r in ('own','visible_foreign','public_point')])
        hud.append(observation['queries_remaining']/3.)
        history={(h['kind'],h['target']):h for h in observation['query_history']}
        exposed={s for v in observation['query_options'].values() for names in v.values() for s in names}
        foreign=[c['position'] for c in candidates if c['known_relation']=='visible_foreign' and c.get('position') is not None]
        requests=[];numeric=[];types=[];relations=[];blueprints=[];names=[];mem=[];valid=[]
        def append(request,c=None):
            requests.append(request);p=c.get('position') if c else None
            values=[p[0]/256.,p[1]/256.,1.] if p is not None else [0.,0.,0.]
            for field in EVENTS:values.extend(known_number(facts.get(('unit_status',request.target,field)),1.))
            if p is not None and foreign:
                t=min(foreign,key=lambda t:(t[0]-p[0])**2+(t[1]-p[1])**2);dx,dz=t[0]-p[0],t[1]-p[1]
                values.extend([dx/100.,dz/100.,math.hypot(dx,dz)/100.,1.])
            else:values.extend([0.,0.,0.,0.])
            numeric.append(values);types.append({'entity':1,'squad':2,'point':3}.get(c.get('kind') if c else None,0))
            relations.append({'own':0,'visible_foreign':1,'public_point':2}.get(c.get('known_relation') if c else None,0))
            b=observation['bindings']['static_blueprints'].get(request.target,{})
            blueprints.append(self.bp_index.get(b.get('canonical_blueprint',c.get('blueprint') if c else None),0))
            names.append(self.symbol_index.get(request.target,0) if request.kind=='catalogue' else 0)
            h=history.get((request.kind,request.target));age=h['age_ticks'] if h else None
            mem.append([float(h is not None),math.log1p(age)/10. if age is not None else 0.,
                        float(h is not None and h['status']=='answered'),float(request.target in exposed),
                        float(request.target in observation['queried_public']),observation['queries_remaining']/3.])
            # Re-reading an unchanged frame cannot gain information; unknown
            # answers remain unknown and cannot trigger a same-tick retry loop.
            valid.append(observation['queries_remaining']>0 and not (h and age==0)
                         and not(request.kind=='catalogue' and request.target in observation['queried_public']))
        for c in candidates:
            if c['known_relation'] not in ('own','visible_foreign'):continue
            append(Request('unit_details',c['subject']),c)
            if c['known_relation']=='own':
                for k in ('production','technology','skills'):append(Request(k,c['subject']),c)
        append(Request('commander','own_commander'))
        for s in self.symbols:append(Request('catalogue',s))
        def tensor(v,dtype=torch.float32):return torch.tensor(v,dtype=dtype,device=self.device)
        return dict(requests=requests,global_=tensor(hud),actor=tensor(numeric),kind=tensor([KINDS.index(r.kind) for r in requests],torch.long),
                    type=tensor(types,torch.long),relation=tensor(relations,torch.long),blueprint=tensor(blueprints,torch.long),
                    name=tensor(names,torch.long),memory=tensor(mem),valid=tensor(valid,torch.bool))

    def scores(self,t):
        a=self.actor(t['actor'])+self.actor_type(t['type'])+self.relation(t['relation'])+self.blueprint(t['blueprint'])+self.name(t['name'])
        g=self.global_(t['global_']).expand(len(a),-1)
        return self.rank(torch.cat((g,a,self.kind(t['kind']),self.memory(t['memory'])),-1)).squeeze(-1)

    def gates(self,basic,acquired):
        # SE feedback trains this independent module; it doesn't share or freeze
        # combat weights. Detaching the context avoids a second encoder path.
        return self.content_se(torch.cat((basic.detach(),(acquired-basic).detach()),-1)).sigmoid()

    @torch.no_grad()
    def choose(self,observation):
        t=self.tensors(observation);scores=self.scores(t).masked_fill(~t['valid'],-1e9)
        if not bool(t['valid'].any()):return None,dict(reason='no_fresh_legal_query_or_budget')
        i=int(scores.argmax());prob=float(scores[i].sigmoid())
        if scores[i]<=0:return None,dict(reason='learned_relevance_below_cost_threshold',probability=prob)
        return t['requests'][i],dict(relevance_probability=prob,selected_by='independent_information_model')

    def relevance_loss(self,observation,rows):
        t=self.tensors(observation);positive=relevant_requests(rows,observation)
        y=torch.tensor([float(r in positive) for r in t['requests']],device=self.device);s=self.scores(t)
        losses=[];counts={}
        for k,name in enumerate(KINDS):
            m=(t['kind']==k)&t['valid'];p=m&(y>0);n=m&(y==0)
            if not bool(m.any()):continue
            # Unrecorded queries are unlabelled, not proven useless. Their small
            # regularizer controls cost without swamping rare positive skills.
            value=F.softplus(-s[p]).mean() if bool(p.any()) else s.sum()*0.
            if bool(n.any()):value=value+.15*F.softplus(s[n]).mean()
            losses.append(value);counts[name]=int(p.sum())
        total=(sum(losses) if losses else s.sum()*0.)/max(1,len(losses))
        if bool(t['valid'].any()):total=total+.02*s[t['valid']].sigmoid().mean()
        return total,counts
