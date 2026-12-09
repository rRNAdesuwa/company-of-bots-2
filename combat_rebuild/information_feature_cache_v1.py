"""Cache only detached query features; same relevance loss as uncached path."""
import torch
from torch.nn import functional as F
from .query_input_v2 import KINDS

def relevance_loss_encoded(selector,t,positive):
    y=torch.tensor([float(r in positive) for r in t['requests']],device=selector.device);s=selector.scores(t)
    losses=[];counts={}
    for k,name in enumerate(KINDS):
        m=(t['kind']==k)&t['valid'];p=m&(y>0);n=m&(y==0)
        if not bool(m.any()):continue
        value=F.softplus(-s[p]).mean() if bool(p.any()) else s.sum()*0.
        if bool(n.any()):value=value+.15*F.softplus(s[n]).mean()
        losses.append(value);counts[name]=int(p.sum())
    total=(sum(losses) if losses else s.sum()*0.)/max(1,len(losses))
    if bool(t['valid'].any()):total=total+.02*s[t['valid']].sigmoid().mean()
    return total,counts
