"""Bounded RAM cache of exact encoded frames; no on-disk dataset rewrite."""
from collections import OrderedDict
import psutil
import torch
from .train import Data


class CachedData(Data):
    def __init__(self,*args,cache_bytes=4*2**30,**kwargs):
        super().__init__(*args,**kwargs);self.cache_bytes=cache_bytes
        self.cache_sizes={};self.cache_used=0;self.cache_hits=0;self.cache_misses=0

    def input(self,row,device):
        key=(row['game'],row['index'])
        if key not in self.cache:
            self.cache_misses+=1
            frame=self.readers[key[0]].read(self.indices[key[0]][key[1]])
            value=self.contract.encode(frame,self.terrain[key[0]])
            # Terrain is shared by every frame from this game, not duplicated.
            size=sum(v.numel()*v.element_size() for k,v in value.items() if torch.is_tensor(v) and k!='terrain')
            size+=sum(v.numel()*v.element_size() for v in value['public_actor_options'].values())
            size+=len(value['keys'])*512  # Conservative allowance for Python metadata.
            while self.cache and (self.cache_used+size>self.cache_bytes or psutil.virtual_memory().available<3*2**30):
                removed,_=self.cache.popitem(last=False);self.cache_used-=self.cache_sizes.pop(removed)
            self.cache[key]=value;self.cache_sizes[key]=size;self.cache_used+=size
        else:self.cache_hits+=1
        self.cache.move_to_end(key);value=self.cache[key]
        out={k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in value.items()}
        out['public_actor_options']={k:v.to(device) for k,v in value['public_actor_options'].items()}
        return out
