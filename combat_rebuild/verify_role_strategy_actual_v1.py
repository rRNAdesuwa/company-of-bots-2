"""Reuse real-action QA with an isolated larger role/memory candidate."""
from types import FunctionType
from dataclasses import asdict
from . import verify_moe_actual_v1 as base
from .role_strategy_moe_v1 import CombatPolicy,RoleStrategyConfig
from .compact import write_json


class Candidate(CombatPolicy):
    def __init__(self,contract,width=128,config=None):
        config=config if isinstance(config,RoleStrategyConfig) else RoleStrategyConfig(unit_experts=32)
        super().__init__(contract,width,config);self.moe_config=config


def record(path,value):
    assert path.name=='MOE_ACTUAL_INPUT_QA.json'
    value.update(role_strategy_config=asdict(RoleStrategyConfig(unit_experts=32)),
        sequence_training_completed=False,unit_role_specialization_proved=False,
        current_probe='real single-frame gradients and exact reload only')
    write_json(path.with_name('ROLE_STRATEGY_MOE_ACTUAL_QA.json'),value)


source=base.run
run=FunctionType(source.__code__,dict(source.__globals__,CombatPolicy=Candidate,write_json=record),source.__name__,source.__defaults__,source.__closure__)

if __name__=='__main__':run()
