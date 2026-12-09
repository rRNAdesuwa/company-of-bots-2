"""Independent hierarchical query policy; basic movement is not a detail query.

Generated auxiliary targets describe information needed by recorded actions,
not expert query demonstrations. Inference sees only the basic view and the
metadata of responses it has actually acquired.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .information_selector_v1 import InformationSelector as Previous
from .query_input_v2 import KINDS, Request
from .actions import DECODER

SCHEMA='hierarchical_information_selector_se_v2'

def needed_request(decision):
    op=decision['opcode'];kind=DECODER.actor_kind_for_opcode(op)
    target='own_commander' if kind=='player' else f"{kind}:{decision['actor_id']}"
    family={3:'production',5:'production',46:'production',
            13:'skills',48:'skills',86:'commander',
            15:'technology',45:'technology',79:'technology',89:'commander',
            39:'unit_details',44:'unit_details',43:'unit_details',
            47:'unit_details',52:'unit_details'}.get(op)
    return Request(family,target) if family else None

def relevant_requests(rows,observation):
    result={q for r in rows if (q:=needed_request(r['decision'])) is not None}
    exposed={s for v in observation['query_options'].values() for names in v.values() for s in names}
    # A rule-page target exists only after its menu has actually disclosed it.
    # This target is supervision, never part of the inference observation.
    for row in rows:
        symbol=row['decision'].get('argument_symbol')
        if symbol in exposed:result.add(Request('catalogue',symbol))
    return result

class InformationSelector(Previous):
    def __init__(self,symbols,blueprints,*,width=32,content_width=64):
        super().__init__(symbols,blueprints,width=width,content_width=content_width)
        self.kind_history=nn.Sequential(nn.Linear(len(KINDS)*5,width),nn.GELU(),nn.Linear(width,width))
        self.kind_choice=nn.Sequential(nn.Linear(width*2,width*2),nn.GELU(),nn.Linear(width*2,len(KINDS)+1))

    def tensors(self,observation):
        t=super().tensors(observation)
        values=[]
        for kind in KINDS:
            history=[h for h in observation['query_history'] if h['kind']==kind]
            values.extend([len(history)/8.,sum(h['age_ticks']==0 for h in history)/3.,
                sum(h['status']=='answered' for h in history)/8.,
                math.log1p(min((h['age_ticks'] for h in history),default=0))/10.,
                float(bool(history))])
        t['kind_history']=torch.tensor(values,dtype=torch.float32,device=self.device)
        return t

    def hierarchical_scores(self,t):
        pointers=super().scores(t)
        kind=self.kind_choice(torch.cat((self.global_(t['global_']),self.kind_history(t['kind_history']))))
        available=torch.stack([((t['kind']==i)&t['valid']).any() for i in range(len(KINDS))])
        kind=kind.masked_fill(~torch.cat((available,available.new_ones(1))),-1e9)
        return kind,pointers

    @torch.no_grad()
    def choose(self,observation):
        t=self.tensors(observation)
        if not bool(t['valid'].any()):return None,dict(reason='no_fresh_legal_query_or_budget')
        kind,pointers=self.hierarchical_scores(t);k=int(kind.argmax())
        if k==len(KINDS):return None,dict(reason='learned_stop',probability=float(kind.softmax(-1)[k]))
        mask=(t['kind']==k)&t['valid']
        scores=pointers.masked_fill(~mask,-1e9);i=int(scores.argmax())
        return t['requests'][i],dict(selected_by='independent_hierarchical_information_model',
            kind_probability=float(kind.softmax(-1)[k]),target_probability=float(scores.softmax(-1)[i]))

    def relevance_loss_encoded(self,t,positive,focus=None):
        if not bool(t['valid'].any()):return self.scores(t).sum()*0.,{}
        kind,pointer=self.hierarchical_scores(t)
        by_kind={}
        for k,name in enumerate(KINDS):
            ids=[i for i,r in enumerate(t['requests']) if r.kind==name and r in positive and bool(t['valid'][i])]
            if ids:by_kind[k]=ids
        counts={KINDS[k]:len(v) for k,v in by_kind.items()}
        if not by_kind:
            return F.cross_entropy(kind[None],torch.tensor([len(KINDS)],device=self.device)),counts
        # Select one auxiliary family with balanced sampling; other genuinely
        # relevant families are ignored, not asserted to be useless queries.
        fk=KINDS.index(focus) if focus in KINDS else None
        chosen=[fk] if fk in by_kind else list(by_kind)
        terms=[]
        for k in chosen:
            others=[j for j in by_kind if j!=k]
            logits=kind.clone()
            if others:logits[others]=-1e9
            terms.append(F.cross_entropy(logits[None],torch.tensor([k],device=self.device)))
            mask=(t['kind']==k)&t['valid'];scores=pointer.masked_fill(~mask,-1e9)
            logp=scores.log_softmax(-1)
            terms.append(-torch.logsumexp(logp[by_kind[k]],0))
        return sum(terms)/len(chosen),counts

    def relevance_loss(self,observation,rows):
        return self.relevance_loss_encoded(self.tensors(observation),relevant_requests(rows,observation))
