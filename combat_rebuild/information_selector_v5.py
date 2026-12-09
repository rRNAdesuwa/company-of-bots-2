"""Bounded freshness features for query routing; exact ages stay in observations.

Cached values remain historical. This encoding neither promotes them to current
nor removes their true timestamps from the provider/combat model.
"""
import torch
from .information_selector_v4 import InformationSelector as Previous,needed_request,relevant_requests
from .query_input_v2 import KINDS

SCHEMA='freshness_bounded_information_selector_se_v5'

def freshness_history(history,device='cpu'):
    values=[]
    for kind in KINDS:
        entries=[h for h in history if h['kind']==kind]
        fresh=[h for h in entries if h['age_ticks']==0]
        stale=[h for h in entries if h['age_ticks']>0]
        values.extend([float(bool(fresh)),len(fresh)/3.,float(bool(stale)),
                       float(any(h['status']=='unknown' for h in entries)),float(bool(entries))])
    return torch.tensor(values,dtype=torch.float32,device=device)

def convert_features(t,history):
    result=dict(t);result['memory']=t['memory'].clone()
    # Positive log(age) in the previous tensor is exactly equivalent to age>0.
    result['memory'][:,1]=(t['memory'][:,1]>0).to(t['memory'].dtype)
    result['kind_history']=freshness_history(history,t['memory'].device)
    return result

class InformationSelector(Previous):
    def tensors(self,observation):
        t=super().tensors(observation)
        return convert_features(t,observation['query_history'])
