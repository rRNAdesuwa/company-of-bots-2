"""Same learned tensors plus disclosed current option constraints."""
from .policy_information_v4 import (
    EncoderContract, CombatPolicy, Vocabulary, SCHEMA,
    verify_parameter_separation, basic_observation,
    encode_inputs as previous_encode,
)
from .queried_option_availability_v1 import current_option_states


def encode_inputs(contract, selector, observation, terrain, device="cpu"):
    x, px = previous_encode(contract, selector, observation, terrain, device)
    x["_current_option_states"] = current_option_states(observation, contract.catalogue)
    return x, px
