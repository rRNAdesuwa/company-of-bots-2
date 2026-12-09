"""Same combat and SE architecture with a versioned hierarchical selector."""
from .policy_information_v1 import (
    EncoderContract, CombatPolicy, Vocabulary, encode_inputs,
    verify_parameter_separation, basic_observation,
)
SCHEMA='separate_hierarchical_query_combat_se_v2'
