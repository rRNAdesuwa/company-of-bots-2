"""Controlled capacity ablation: same data/split/loss/steps, 32 rather than 8 experts."""
import argparse
from pathlib import Path
from types import FunctionType
from . import train_moe_v1 as baseline
from .sparse_experts_v1 import MoEConfig


def capacity32(**kwargs):
    # The only experimental intervention. Router top-k and FFN width stay fixed.
    assert kwargs['experts']==8 and kwargs['top_k']==2 and kwargs['hidden']==1024
    return MoEConfig(**dict(kwargs,experts=32))


source=baseline.run
run=FunctionType(source.__code__,dict(source.__globals__,MoEConfig=capacity32),source.__name__,source.__defaults__,source.__closure__)
run.__kwdefaults__=source.__kwdefaults__

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=6000);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    run(a.inventory,a.output,a.steps,a.device)
