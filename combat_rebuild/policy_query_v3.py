"""Menu option identities are actionable without reading their whole rule page.

Only explicit menu-query responses enable option identities. Unqueried rule
values remain absent. Learned name embeddings do not import rule contents.
"""
import torch
from torch import nn
from .policy_query_v2 import EncoderContract as PreviousContract,CombatPolicy as PreviousPolicy,Vocabulary
from .alignment import RELATION
from .actions import ARGUMENTS

SCHEMA='player_explicit_query_menu_identity_v3'

class EncoderContract(PreviousContract):
    def encode(self,frame,terrain,device='cpu'):
        x=super().encode(frame,terrain,device)
        for op,relation in RELATION.items():
            x['public_actor_options'][op]=torch.tensor([
                bool(frame['query_options'].get(subject,{}).get(relation,())) for subject in x['subjects']
            ],device=device,dtype=torch.bool)
        return x

class CombatPolicy(PreviousPolicy):
    def __init__(self,contract,width=64):
        super().__init__(contract,width)
        self.option_name=nn.Embedding(len(contract.symbols),width)
    def public(self,x):
        # The name/index vocabulary was already player-queryable. Only the
        # revealed rule pages contribute numeric or textual rule contents.
        return super().public(x)+self.option_name.weight

def argument_mask(contract,x,opcode,actor_index):
    namespace=ARGUMENTS.get(opcode)
    if namespace is None:return None
    if isinstance(namespace,str):namespace=(namespace,)
    options=x['query_options'].get(x['subjects'][actor_index],{}).get(RELATION.get(opcode),())
    return torch.tensor([s in options and s.split(':')[0] in namespace for s in contract.symbols],
                        device=x['kind'].device,dtype=torch.bool)
