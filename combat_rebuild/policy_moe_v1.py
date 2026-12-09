"""Sparse combat context; unchanged complete actions and legal query boundary."""
from .policy_information_v5 import EncoderContract,Vocabulary,encode_inputs,verify_parameter_separation,basic_observation
from .policy_information_v5 import CombatPolicy as DensePolicy
from .sparse_experts_v1 import SparseContext,MoEConfig

SCHEMA='legal_query_sparse_expert_combat_v1'


class CombatPolicy(DensePolicy):
    def __init__(self,contract,width=64,moe=None):
        super().__init__(contract,width)
        self.moe_config=moe or MoEConfig(hidden=width)
        self.context=SparseContext(width,self.moe_config)
