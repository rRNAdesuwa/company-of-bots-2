"""Token routing with bucketed expert GEMMs; no per-token expert weight copies."""
from collections import defaultdict
import torch
from torch.nn import functional as F
from .sparse_experts_v1 import ObservationExperts


class GroupedExperts(ObservationExperts):
    def forward(self,value):
        if not value.numel():return value
        shape=value.shape;x=value.reshape(-1,shape[-1]);n,width=x.shape;k=self.config.top_k
        logits=F.linear(x.float(),self.router.weight.float());probabilities=logits.softmax(-1)
        selected=logits.topk(k,dim=-1).indices;weights=probabilities.gather(1,selected)
        if k>1:weights=weights/weights.sum(-1,keepdim=True)
        ordered=selected.flatten().argsort(stable=True)
        counts=torch.bincount(selected.flatten(),minlength=self.config.experts)
        # One count transfer, not one host/device synchronization per expert.
        # Power-of-two buckets bound padding to less than 2x real assignments.
        buckets=defaultdict(list);start=0
        for expert,count in enumerate(counts.tolist()):
            if count:buckets[1<<(count-1).bit_length()].append((expert,start,count))
            start+=count
        output=torch.zeros_like(x);padded=0
        for capacity,group in buckets.items():
            expert=torch.tensor([r[0] for r in group],device=x.device)
            starts=torch.tensor([r[1] for r in group],device=x.device)
            lengths=torch.tensor([r[2] for r in group],device=x.device)
            offsets=torch.arange(capacity,device=x.device);valid=offsets[None]<lengths[:,None]
            assignment=ordered[(starts[:,None]+offsets[None]).clamp_max(len(ordered)-1)]
            token=assignment//k;slot=assignment%k
            h=torch.bmm(x[token],self.up.index_select(0,expert))+self.up_bias.index_select(0,expert)
            y=torch.bmm(F.gelu(h),self.down.index_select(0,expert))+self.down_bias.index_select(0,expert)
            scale=(weights[token,slot]*valid).to(y.dtype)
            output=output.index_add(0,token.flatten(),(y*scale[:,:,None]).reshape(-1,width).to(output.dtype))
            padded+=len(group)*capacity
        self.last_counts=counts.detach();self.last_selected=selected.detach();self.last_padded_assignments=padded
        if self.training:
            frequencies=counts.float()/(n*k)
            balance=self.config.experts*(frequencies*probabilities.mean(0)).sum()
            self.pending_losses.append(self.config.balance_weight*balance+self.config.router_z_weight*logits.logsumexp(-1).square().mean())
        return output.reshape(shape)
