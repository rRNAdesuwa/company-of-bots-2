"""Dropless top-k experts: execute only the selected token/expert pairs."""
from dataclasses import asdict,dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MoEConfig:
    experts:int=8
    top_k:int=2
    hidden:int=64
    layers:int=2
    balance_weight:float=.01
    router_z_weight:float=.001
    routing:str='observation'


class SparseExperts(nn.Module):
    def __init__(self,width,config):
        super().__init__()
        if not 1<=config.top_k<=config.experts or config.hidden<1:raise ValueError('invalid expert geometry')
        self.config=config;self.router=nn.Linear(width,config.experts,bias=False)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(width,config.hidden),nn.GELU(),nn.Linear(config.hidden,width)) for _ in range(config.experts)])
        self.pending_losses=[];self.last_counts=None

    def forward(self,value):
        shape=value.shape;x=value.reshape(-1,shape[-1])
        if not x.shape[0]:return value
        # Float32 routing remains stable under autocast. No capacity drop, no
        # hard-coded tactical expert assignment and no unselected expert pass.
        logits=F.linear(x.float(),self.router.weight.float())
        probabilities=logits.softmax(-1)
        selected=logits.topk(self.config.top_k,dim=-1).indices
        weights=probabilities.gather(1,selected)
        if self.config.top_k>1:weights=weights/weights.sum(-1,keepdim=True)
        output=torch.zeros_like(x);counts=[]
        for index,expert in enumerate(self.experts):
            tokens,slots=torch.where(selected==index)
            counts.append(tokens.numel())
            if tokens.numel():
                y=expert(x.index_select(0,tokens))
                weighted=y*weights[tokens,slots,None].to(y.dtype)
                output=output.index_add(0,tokens,weighted.to(output.dtype))
        self.last_counts=torch.tensor(counts,device=x.device)
        if self.training:
            frequencies=self.last_counts.float()/(x.shape[0]*self.config.top_k)
            balance=self.config.experts*(frequencies*probabilities.mean(0)).sum()
            z=logits.logsumexp(-1).square().mean()
            self.pending_losses.append(self.config.balance_weight*balance+self.config.router_z_weight*z)
        return output.reshape(shape)


class SparseContextLayer(nn.Module):
    def __init__(self,width,config):
        super().__init__()
        self.attention=nn.MultiheadAttention(width,4,dropout=0.,batch_first=True)
        self.norm1=nn.LayerNorm(width);self.norm2=nn.LayerNorm(width)
        self.moe=(ObservationExperts if config.routing=='observation' else SparseExperts)(width,config)

    def forward(self,x):
        y,_=self.attention(x,x,x,need_weights=False)
        x=self.norm1(x+y)
        return self.norm2(x+self.moe(x))


class SparseContext(nn.Module):
    def __init__(self,width,config):
        super().__init__();self.config=config
        self.layers=nn.ModuleList([SparseContextLayer(width,config) for _ in range(config.layers)])

    def forward(self,x):
        for layer in self.layers:x=layer(x)
        return x


def clear_routing_losses(model):
    for m in model.modules():
        if isinstance(m,(SparseExperts,ObservationExperts)):m.pending_losses.clear()


def routing_loss(model):
    losses=[v for m in model.modules() if isinstance(m,(SparseExperts,ObservationExperts)) for v in m.pending_losses]
    return torch.stack(losses).mean() if losses else next(model.parameters()).sum()*0.


def architecture_report(model):
    blocks=[m for m in model.modules() if isinstance(m,(SparseExperts,ObservationExperts))]
    total=sum(p.numel() for p in model.parameters())
    sizes=[sum(p.numel() for n,p in b.named_parameters() if not n.startswith('router.')) for b in blocks]
    experts=sum(sizes)
    active=sum(n//b.config.experts*b.config.top_k for b,n in zip(blocks,sizes))
    return dict(config=asdict(blocks[0].config) if blocks else None,total_parameters=total,
        expert_parameters=experts,shared_parameters=total-experts,
        expert_parameters_per_token=active,parameters_per_token_upper_bound=total-experts+active,
        note='Observation routing selects k experts for all tokens in one observation. Token routing can collectively activate all experts. Latency must be measured.')


class ObservationExperts(nn.Module):
    """A decision-level router; two batched GEMMs, no device/host routing sync."""
    def __init__(self,width,config):
        super().__init__()
        if not 1<=config.top_k<=config.experts or config.hidden<1:raise ValueError('invalid expert geometry')
        self.config=config;self.router=nn.Linear(width,config.experts,bias=False)
        self.up=nn.Parameter(torch.empty(config.experts,width,config.hidden))
        self.up_bias=nn.Parameter(torch.empty(config.experts,1,config.hidden))
        self.down=nn.Parameter(torch.empty(config.experts,config.hidden,width))
        self.down_bias=nn.Parameter(torch.empty(config.experts,1,width))
        nn.init.uniform_(self.up,-1/math.sqrt(width),1/math.sqrt(width));nn.init.uniform_(self.up_bias,-1/math.sqrt(width),1/math.sqrt(width))
        nn.init.uniform_(self.down,-1/math.sqrt(config.hidden),1/math.sqrt(config.hidden));nn.init.uniform_(self.down_bias,-1/math.sqrt(config.hidden),1/math.sqrt(config.hidden))
        self.pending_losses=[];self.last_counts=None;self.last_selected=None

    def forward(self,value):
        if value.ndim not in (2,3):raise ValueError('expected token or batch/token matrix')
        if not value.numel():return value
        x=value.unsqueeze(0) if value.ndim==2 else value
        batch,tokens,width=x.shape;k=self.config.top_k
        logits=F.linear(x.float().mean(1),self.router.weight.float())
        probabilities=logits.softmax(-1);selected=logits.topk(k,dim=-1).indices
        weights=probabilities.gather(1,selected)
        if k>1:weights=weights/weights.sum(-1,keepdim=True)
        ids=selected.reshape(-1)
        inputs=x[:,None].expand(batch,k,tokens,width).reshape(batch*k,tokens,width)
        # Gather only selected parameter slices. Unselected experts are never
        # evaluated and there is no per-token copy of the expert matrices.
        h=torch.bmm(inputs,self.up.index_select(0,ids))+self.up_bias.index_select(0,ids)
        y=torch.bmm(F.gelu(h),self.down.index_select(0,ids))+self.down_bias.index_select(0,ids)
        output=(y.reshape(batch,k,tokens,width)*weights[:,:,None,None].to(y.dtype)).sum(1)
        counts=F.one_hot(selected,num_classes=self.config.experts).sum((0,1))
        self.last_counts=counts.detach();self.last_selected=selected.detach()
        if self.training:
            frequencies=counts.float()/(batch*k)
            balance=self.config.experts*(frequencies*probabilities.mean(0)).sum()
            self.pending_losses.append(self.config.balance_weight*balance+self.config.router_z_weight*logits.logsumexp(-1).square().mean())
        return output.squeeze(0) if value.ndim==2 else output
