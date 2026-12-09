"""Capacity sweep: measure rather than assume sparse execution is cheaper."""
import time,statistics,json,gc
from dataclasses import asdict
from pathlib import Path
import torch
from .sparse_experts_v1 import SparseContext,MoEConfig
from .role_strategy_moe_v1 import RoleContext,RoleStrategyConfig,StrategicMemory
from .compact import write_json,W


def run():
    torch.set_num_threads(2);torch.manual_seed(13);rows=[]
    for tokens in (32,128):
        for name,create in [
            ('observation_8',lambda:SparseContext(128,MoEConfig(experts=8,top_k=2,hidden=1024))),
            ('observation_16',lambda:SparseContext(128,MoEConfig(experts=16,top_k=2,hidden=1024))),
            ('observation_32',lambda:SparseContext(128,MoEConfig(experts=32,top_k=2,hidden=1024))),
            ('unit_16_global_8',lambda:RoleContext(128,RoleStrategyConfig(unit_experts=16))),
            ('unit_32_global_8',lambda:RoleContext(128,RoleStrategyConfig(unit_experts=32))),
        ]:
            m=create().eval();x=torch.randn(1,tokens,128);times=[]
            with torch.inference_mode():
                for i in range(45):
                    started=time.perf_counter();y=m(x);elapsed=(time.perf_counter()-started)*1000
                    if i>=10:times.append(elapsed)
            rows.append(dict(name=name,tokens=tokens,context_parameters=sum(p.numel() for p in m.parameters()),median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*(len(times)-1))],finite=bool(torch.isfinite(y).all()),unit_experts_per_token=2))
            print(json.dumps(rows[-1]),flush=True);del m,x,y;gc.collect()
    m=StrategicMemory(128).eval();g=torch.randn(128);u=torch.randn(32,128);state=torch.zeros(128);times=[]
    with torch.inference_mode():
        for i in range(45):
            start=time.perf_counter();a,b,state=m(g,u,state,1.)
            if i>=10:times.append((time.perf_counter()-start)*1000)
    result=dict(at=time.time(),device='cpu',threads=2,width=128,hidden=1024,results=rows,memory=dict(parameters=sum(p.numel() for p in m.parameters()),median_ms=statistics.median(times)),
        synthetic_shapes_only=True,not_end_to_end_latency=True,not_evidence_of_stronger_strategy=True,all_training_data_retained=True)
    write_json(W/'combat_rebuild/train_cycle_20261026/MOE_CAPACITY_ROLE_BENCHMARK.json',result)

if __name__=='__main__':run()
