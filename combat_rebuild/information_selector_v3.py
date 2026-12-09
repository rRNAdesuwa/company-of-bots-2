"""Query-family choice also receives the disclosed actor-level evidence.

Use a proper distribution over compatible query families, rather than removing
all other positive families from its denominator (uncalibrated competing logits).
No new input channel, hidden value, hand-written family quota or shared combat
parameter is introduced.
"""
import torch
from torch.nn import functional as F
from .information_selector_v2 import InformationSelector as Previous,needed_request,relevant_requests
from .query_input_v2 import KINDS

SCHEMA='contextual_hierarchical_information_selector_se_v3'

class InformationSelector(Previous):
    def hierarchical_scores(self,t):
        kind,pointer=super().hierarchical_scores(t)
        pooled=[]
        for k in range(len(KINDS)):
            mask=(t['kind']==k)&t['valid']
            # Max pooling is invariant to duplicate candidates. It supplies
            # proximity/attack events/actor identity to family selection.
            pooled.append(pointer[mask].max() if bool(mask.any()) else pointer.sum()*0.)
        return kind+torch.stack(pooled+[pointer.sum()*0.]),pointer

    def relevance_loss_encoded(self,t,positive,focus=None):
        if not bool(t['valid'].any()):return self.scores(t).sum()*0.,{}
        kind,pointer=self.hierarchical_scores(t);by_kind={}
        for k,name in enumerate(KINDS):
            ids=[i for i,r in enumerate(t['requests']) if r.kind==name and r in positive and bool(t['valid'][i])]
            if ids:by_kind[k]=ids
        counts={KINDS[k]:len(v) for k,v in by_kind.items()}
        if not by_kind:
            return F.cross_entropy(kind[None],torch.tensor([len(KINDS)],device=self.device)),counts
        # Multiple queries can be useful in the same frame. Assign equal mass
        # to their families; the next observation changes after each answer.
        kind_loss=-kind.log_softmax(-1)[list(by_kind)].mean()
        targets=[]
        for k,ids in by_kind.items():
            scores=pointer.masked_fill(~((t['kind']==k)&t['valid']),-1e9)
            targets.append(-torch.logsumexp(scores.log_softmax(-1)[ids],0))
        return kind_loss+sum(targets)/len(targets),counts
