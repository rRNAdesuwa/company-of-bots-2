"""Experimental shared context, per-unit sparse roles and explicit causal memory.

Experts are learned latent transformations, not fixed tactical scripts. A role
router sees only encoded legal inputs. Memory is explicit and never global.
"""
from dataclasses import dataclass,asdict
import math
import torch
from torch import nn
from .alignment import REQUIRED_DOMAINS
from .sparse_experts_v1 import MoEConfig,ObservationExperts,SparseExperts
from .grouped_sparse_experts_v1 import GroupedExperts
from .policy_information_v5 import CombatPolicy as PreviousPolicy


@dataclass(frozen=True)
class RoleStrategyConfig:
    unit_experts:int=16
    unit_top_k:int=2
    global_experts:int=8
    global_top_k:int=2
    hidden:int=1024
    layers:int=2
    shared_hidden:int=128
    balance_weight:float=.01
    router_z_weight:float=.001
    recurrent:bool=True


class RoleLayer(nn.Module):
    def __init__(self,width,config):
        super().__init__();self.prefix=1+len(REQUIRED_DOMAINS)
        self.attention=nn.MultiheadAttention(width,4,dropout=0.,batch_first=True)
        self.norm1=nn.LayerNorm(width);self.norm2=nn.LayerNorm(width)
        def options(n,k):return MoEConfig(experts=n,top_k=k,hidden=config.hidden,
            balance_weight=config.balance_weight,router_z_weight=config.router_z_weight)
        self.global_experts=ObservationExperts(width,options(config.global_experts,config.global_top_k))
        self.unit_experts=GroupedExperts(width,options(config.unit_experts,config.unit_top_k))
        self.shared=nn.Sequential(nn.Linear(width,config.shared_hidden),nn.GELU(),nn.Linear(config.shared_hidden,width))

    def forward(self,x):
        if x.shape[1]<self.prefix:raise ValueError('missing global/domain context tokens')
        value,_=self.attention(x,x,x,need_weights=False);x=self.norm1(x+value)
        # Unit states can route to different experts in the same observation.
        # Their outputs still interact through the following attention layer.
        routed=torch.cat((self.global_experts(x[:,:self.prefix]),self.unit_experts(x[:,self.prefix:])),dim=1)
        return self.norm2(x+self.shared(x)+routed)


class RoleContext(nn.Module):
    def __init__(self,width,config):
        super().__init__();self.layers=nn.ModuleList([RoleLayer(width,config) for _ in range(config.layers)])

    def forward(self,x):
        for layer in self.layers:x=layer(x)
        return x


class StrategicMemory(nn.Module):
    """A pure state transition. The caller owns/reset/detaches chronological state."""
    def __init__(self,width):
        super().__init__();self.width=width;self.cell=nn.GRUCell(width+2,width)
        self.global_gate=nn.Linear(width*2,width);self.unit_gate=nn.Linear(width*2,width)
        self.projection=nn.Linear(width,width)
        self.global_norm=nn.LayerNorm(width);self.unit_norm=nn.LayerNorm(width)

    def forward(self,global_,units,previous=None,delta_seconds=None):
        if previous is None:previous=torch.zeros_like(global_)
        if previous.shape!=global_.shape:raise ValueError('strategy state geometry changed')
        if delta_seconds is None:age=global_.new_tensor([0.,0.])
        else:
            if not math.isfinite(delta_seconds) or delta_seconds<0:raise ValueError('noncausal strategy time')
            age=global_.new_tensor([math.log1p(delta_seconds)/10.,1.])
        state=self.cell(torch.cat((global_,age)),previous)
        p=self.projection(state);gg=self.global_gate(torch.cat((global_,state))).sigmoid()
        context=state.expand_as(units);ug=self.unit_gate(torch.cat((units,context),dim=-1)).sigmoid()
        return self.global_norm(global_+gg*p),self.unit_norm(units+ug*p),state


class CombatPolicy(PreviousPolicy):
    schema='legal_query_unit_roles_causal_strategy_moe_v1'
    def __init__(self,contract,width=128,config=None):
        super().__init__(contract,width);self.role_config=config or RoleStrategyConfig()
        self.context=RoleContext(width,self.role_config)
        self.strategy=StrategicMemory(width) if self.role_config.recurrent else None
        self.next_strategy=None

    def encode(self,x):
        g,c=super().encode(x)
        if self.strategy is not None:
            g,c,state=self.strategy(g,c,x.get('_strategic_state'),x.get('_strategic_delta_seconds'))
            self.next_strategy=state
        return g,c


class MemorySession:
    """No state crosses games or backwards frames; same-frame re-use is explicit."""
    def __init__(self):self.episode=None;self.tick=None;self.seconds=None;self.state=None

    def before(self,episode,tick,seconds=None):
        if not isinstance(tick,int) or tick<0:raise ValueError('invalid strategy tick')
        if episode!=self.episode:
            self.episode=episode;self.tick=None;self.seconds=None;self.state=None
        if self.tick is not None and tick<=self.tick:raise ValueError('strategy state requires strictly chronological decisions')
        delta=None if self.seconds is None or seconds is None else seconds-self.seconds
        if delta is not None and delta<0:raise ValueError('strategy seconds moved backwards')
        return self.state,delta

    def commit(self,tick,state,seconds=None,*,detach=False):
        if self.episode is None:raise ValueError('strategy session was not prepared')
        if self.tick is not None and tick<=self.tick:raise ValueError('duplicate or backwards strategy commit')
        if seconds is not None and not math.isfinite(seconds):raise ValueError('nonfinite strategy time')
        self.tick=tick;self.seconds=seconds;self.state=state.detach() if detach else state
