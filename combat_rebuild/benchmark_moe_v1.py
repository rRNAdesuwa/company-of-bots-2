"""Measured dense/sparse context comparison; no weights or source data changed."""
import json,time,statistics
from pathlib import Path
import torch
from torch import nn
from .sparse_experts_v1 import SparseContext,MoEConfig
from .compact import W,write_json


def run():
    torch.set_num_threads(2);torch.manual_seed(26)
    results=[]
    for width,hidden in [(64,64),(128,256)]:
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            config=MoEConfig(experts=8,top_k=2,hidden=hidden)
            models={
                'small_dense':nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,hidden*2,dropout=0.,batch_first=True),2,enable_nested_tensor=False),
                'same_capacity_dense':nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,hidden*8,dropout=0.,batch_first=True),2,enable_nested_tensor=False),
                'sparse_moe':SparseContext(width,config)}
            for tokens in (32,128):
                x=torch.randn(1,tokens,width,device=device)
                for name,m in models.items():
                    m.to(device).eval();times=[]
                    with torch.inference_mode():
                        for i in range(25):
                            if device=='cuda':torch.cuda.synchronize()
                            start=time.perf_counter();y=m(x)
                            if device=='cuda':torch.cuda.synchronize()
                            if i>=5:times.append((time.perf_counter()-start)*1000)
                    results.append(dict(name=name,width=width,hidden=hidden,device=device,tokens=tokens,
                        median_ms=statistics.median(times),p95_ms=sorted(times)[18],parameters=sum(p.numel() for p in m.parameters()),
                        expert_dispatches_per_token=2 if name=='sparse_moe' else None,finite=bool(torch.isfinite(y).all())))
            del models
    report=dict(at=time.time(),synthetic_shape_benchmark=True,end_to_end_game_latency=False,results=results,
        limitation='Includes context only; input acquisition, encoding, action heads and native game work remain additional costs.')
    write_json(W/'combat_rebuild/train_cycle_20261026/MOE_OBSERVATION_CONTEXT_BENCHMARK.json',report)
    for r in results:print(json.dumps(r))

if __name__=='__main__':run()
