"""Family-balanced query targets with calibrated, competing kind probabilities."""
import torch
from torch.nn import functional as F
from .information_selector_v3 import InformationSelector as Previous,needed_request,relevant_requests
from .query_input_v2 import KINDS

SCHEMA='contextual_balanced_information_selector_se_v4'

class InformationSelector(Previous):
    def relevance_loss_encoded(self,t,positive,focus=None):
        if not bool(t['valid'].any()):return self.scores(t).sum()*0.,{}
        kind,pointer=self.hierarchical_scores(t);by_kind={}
        for k,name in enumerate(KINDS):
            ids=[i for i,r in enumerate(t['requests']) if r.kind==name and r in positive and bool(t['valid'][i])]
            if ids:by_kind[k]=ids
        counts={KINDS[k]:len(v) for k,v in by_kind.items()}
        if not by_kind:
            return F.cross_entropy(kind[None],torch.tensor([len(KINDS)],device=self.device)),counts
        # The sampler balances real action families. Preserve that balancing
        # in the target rather than relabelling every rare-family sample with
        # the many concurrent infantry actions from its whole frame.
        selected=KINDS.index(focus) if focus in KINDS else None
        weights={k:1./len(by_kind) for k in by_kind}
        if selected in by_kind:
            weights={k:.2/len(by_kind)+(.8 if k==selected else 0.) for k in by_kind}
        logk=kind.log_softmax(-1);total=kind.sum()*0.
        for k,ids in by_kind.items():
            scores=pointer.masked_fill(~((t['kind']==k)&t['valid']),-1e9)
            total=total+weights[k]*(-logk[k]-torch.logsumexp(scores.log_softmax(-1)[ids],0))
        return total,counts
