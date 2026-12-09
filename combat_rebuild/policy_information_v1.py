"""Combat network with a separately owned information model and SE residual.

Basic visibility/resources/events always reach the combat encoder. Only the
increment from explicitly acquired information is gated. No query-ranking heads
or query parameters are owned by this combat model.
"""
from copy import deepcopy
import torch
from .policy_query_v3 import EncoderContract,CombatPolicy as MenuPolicy,Vocabulary
from .policy_v4 import CombatPolicy as NumericPolicy
from .query_input_v2 import basic_fact

SCHEMA='separate_query_selector_combat_se_v1'

def basic_observation(observation):
    result=deepcopy(observation);subjects={c['subject'] for c in result['bindings']['candidates']}
    result['facts']=[f for f in result['facts'] if basic_fact(f,subjects) or
        (f['subject'] not in subjects and f['knowledge']=='last_seen' and f['domain'] in
         ('world_visibility_events','unit_identity_body','unit_status') and
         basic_fact(f,{f['subject']}))]
    result.update(query_options={},queried_public={},query_history=[])
    result['bindings']['menus']=[]
    return result

class CombatPolicy(MenuPolicy):
    def __init__(self,contract,width=64):
        super().__init__(contract,width)
        for name in ('query_gate','query_kind','query_target','query_kind_embedding','query_symbols','query_budget'):
            delattr(self,name)

    def ungated(self,x):
        g,c=NumericPolicy.encode(self,x)
        return g,c+self.numeric_memory(x['queried_numeric_memory'])

    def encode(self,x):
        basic=x['_basic'];selector=x['_information_selector']
        bg,bc=self.ungated(basic);fg,fc=self.ungated(x)
        return bg+selector.gates(bg,fg)*(fg-bg),bc+selector.gates(bc,fc)*(fc-bc)

    def public(self,x):
        value=super().public(x)-self.option_name.weight
        gate=x['_information_selector'].gates(torch.zeros_like(value),value)
        return self.option_name.weight+gate*value

def encode_inputs(contract,selector,observation,terrain,device='cpu'):
    x=contract.encode(observation,terrain,device)
    x['_basic']=contract.encode(basic_observation(observation),terrain,device)
    x['_information_selector']=selector
    px=contract.public_tensors(device,observation=observation);px['_information_selector']=selector
    return x,px

def verify_parameter_separation(selector,combat):
    assert not ({p.data_ptr() for p in selector.parameters()}&{p.data_ptr() for p in combat.parameters()})
    assert all(p.requires_grad for p in selector.parameters()) and all(p.requires_grad for p in combat.parameters())
    assert not any(n.startswith(('query_gate.','query_kind.','query_target.')) for n,_ in combat.named_parameters())
    return True
