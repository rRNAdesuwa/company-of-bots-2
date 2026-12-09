"""Explicit last-known queried numbers with current/history and age channels."""
import math
import torch
from torch import nn
from .policy_query import EncoderContract as PreviousContract,CombatPolicy as PreviousPolicy,Vocabulary
from .policy_v4 import ACTOR_FIELDS,known_number

SCHEMA='player_basic_view_explicit_queries_memory_v2'


class EncoderContract(PreviousContract):
    def encode(self,frame,terrain,device='cpu'):
        x=super().encode(frame,terrain,device)
        by_key={}
        for f in frame['facts']:
            if f['knowledge'] not in ('current','last_seen'):continue
            key=(f['domain'],f['subject'],f['field']);previous=by_key.get(key)
            if previous is None or f['knowledge']=='current':by_key[key]=f
        values=[]
        for subject in x['subjects']:
            row=[]
            for domain,name,scale in ACTOR_FIELDS:
                f=by_key.get((domain,subject,name),{})
                v,known=known_number(f.get('value'),scale)
                age=f.get('query_age_ticks');age_known=age is not None
                row.extend([v,known,float(known and f.get('knowledge')=='current'),
                            math.log1p(max(0,age))/10. if age_known else 0.,float(age_known)])
            values.append(row)
        x['queried_numeric_memory']=torch.tensor(values,dtype=torch.float32,device=device)
        return x


class CombatPolicy(PreviousPolicy):
    def __init__(self,contract,width=64):
        super().__init__(contract,width)
        self.numeric_memory=nn.Sequential(nn.Linear(len(ACTOR_FIELDS)*5,width),nn.GELU(),nn.Linear(width,width))
    def encode(self,x):
        g,c=super().encode(x)
        return g,c+self.numeric_memory(x['queried_numeric_memory'])
