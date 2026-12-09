"""Preserve field/value associations before pooling structured observations.

V1 added a field embedding to an independent numeric embedding, then averaged.
Swapping manpower and fuel therefore produced the same economy representation.
This successor binds each value to its own field before any pooling. All source
facts, unknown flags, age, static rules and terrain remain in the input.
"""
import torch
from torch import nn
from .policy import CombatPolicy as PreviousPolicy,EncoderContract,Vocabulary,average
from .alignment import REQUIRED_DOMAINS

SCHEMA='combat_structured_field_value_full_action_v2'

def pool(tokens,indices,count,gate):
    if not len(tokens):return tokens.new_zeros((count,tokens.shape[-1]))
    scores=gate(tokens).squeeze(-1).clamp(-12,12)
    maximum=scores.new_full((count,),-12).scatter_reduce_(0,indices,scores,reduce='amax',include_self=True)
    weights=(scores-maximum[indices]).exp()
    sums=tokens.new_zeros((count,tokens.shape[-1]));den=tokens.new_zeros((count,1))
    sums.index_add_(0,indices,tokens*weights[:,None]);den.index_add_(0,indices,weights[:,None])
    return sums/den.clamp_min(1e-8)

class CombatPolicy(PreviousPolicy):
    def __init__(self,contract,width=64):
        super().__init__(contract,width)
        self.field_value=nn.Sequential(nn.Linear(width*3,width),nn.GELU(),nn.Linear(width,width),nn.LayerNorm(width))
        self.domain_gate=nn.Linear(width,1);self.actor_gate=nn.Linear(width,1)
        self.fact_count=nn.Linear(1,width);self.decision_token=nn.Parameter(torch.zeros(width))
        self.token_norm=nn.LayerNorm(width)

    def facts(self,x):
        field=self.field(x['field']);value=self.category(x['category'])+self.numeric(x['numeric'])
        return self.field_value(torch.cat((field,value,field*value),-1))

    def encode(self,x):
        f=self.facts(x);dom=pool(f,x['domain'],len(REQUIRED_DOMAINS),self.domain_gate)
        assigned=x['assignment']>=0;n=len(x['keys'])
        c=pool(f[assigned],x['assignment'][assigned],n,self.actor_gate)
        c=c+pool(f[x['static_fact']],x['static_actor'],n,self.actor_gate)
        counts=torch.bincount(x['assignment'][assigned],minlength=n).to(f.dtype)
        c=c+self.fact_count(torch.log1p(counts[:,None])/10.)
        c=c+self.kind(x['kind'])+self.relation(x['relation'])+self.position(x['position'])
        terrain=self.terrain(x['terrain']).mean(0)+self.coverage(x['coverage'])
        tokens=torch.cat((self.decision_token[None],terrain[None],dom,c),0)
        h=self.context(self.token_norm(tokens)[None])[0]
        return h[0],h[2+len(REQUIRED_DOMAINS):]
