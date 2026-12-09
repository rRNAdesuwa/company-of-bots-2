"""Learned actor scheduling followed by that actor's conditional action.

Different units may issue valid different commands in the same observation.
Production at headquarters must not compete with every infantry move in one
global mutually exclusive opcode classifier.
"""
import torch
from torch import nn
from .policy_v2 import CombatPolicy as FieldValuePolicy,EncoderContract,Vocabulary
from .actions import OPS

SCHEMA='combat_field_value_actor_conditional_full_action_v3'


class CombatPolicy(FieldValuePolicy):
    def __init__(self,contract,width=64):
        super().__init__(contract,width)
        self.actor_query=nn.Linear(width,width)
        self.opcode=nn.Linear(width*2,len(OPS))

    def actor_scores(self,global_,candidates,op_index=None):
        return candidates@self.actor_query(global_)

    def opcode_scores(self,global_,candidates,actor_index):
        return self.opcode(torch.cat((global_,candidates[actor_index])))
