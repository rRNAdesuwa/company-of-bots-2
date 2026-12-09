"""Current-query planning never counts historical answers as current answers.

The full observation, historical facts, exact timestamps and static query cache
still reach the combat encoder. Only the acquisition network's 'already read'
features are scoped to this frame, matching its current-information objective.
"""
import torch
from .information_selector_v4 import InformationSelector as Previous,needed_request,relevant_requests
from .query_input_v2 import KINDS

SCHEMA='current_evidence_query_routing_se_v6'

def current_features(t,history):
    result=dict(t);result['memory']=t['memory'].clone()
    old=t['memory'][:,1]>0
    result['memory'][old,:3]=0.
    values=[]
    for kind in KINDS:
        entries=[h for h in history if h['kind']==kind and h['age_ticks']==0]
        values.extend([len(entries)/8.,len(entries)/3.,sum(h['status']=='answered' for h in entries)/8.,0.,float(bool(entries))])
    result['kind_history']=torch.tensor(values,dtype=torch.float32,device=t['memory'].device)
    return result

class InformationSelector(Previous):
    def tensors(self,observation):
        t=super().tensors(observation)
        return current_features(t,observation['query_history'])
