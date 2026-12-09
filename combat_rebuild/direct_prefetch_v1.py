"""Bounded parallel decoding; yield original frame order with original SHA checks."""
import pickle
from collections import OrderedDict,deque
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch,psutil
from .direct_player_moe_v1 import EncoderContract,Vocabulary,player_view
from .bindings import FrameReader
from .information_training_io_v2 import Inputs
from .direct_training_execution_v2 import prepare

_contract=None
_readers=None
_weights=None

def initialize(fields,categories,weights):
    global _contract,_readers,_weights
    torch.set_num_threads(1)
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.Error:pass
    _contract=EncoderContract();_contract.fields=Vocabulary(fields);_contract.categories=Vocabulary(categories)
    _readers=OrderedDict();_weights=weights

def prepare_one(task):
    game,index,compact,entry,rows=task
    if compact not in _readers:
        _readers[compact]=(FrameReader(compact),dict(np.load(Path(compact)/'terrain.npz')))
        if len(_readers)>2:_readers.popitem(last=False)
    _readers.move_to_end(compact);reader,terrain=_readers[compact]
    source=Inputs(SimpleNamespace(readers={game:reader},indices={game:{index:entry}}),'cpu')
    frame=source.frame(rows[0]);view=player_view(frame,_contract.catalogue)
    cpu=_contract.encode(view,terrain,'cpu');x,desc,excluded=prepare(_contract,cpu,rows,_weights,'cpu')
    public=_contract.public_tensors('cpu',observation=view)
    value=dict(key=(game,index),completed_tick=frame['completed_tick'],observer_row_sha256=frame['observer_row_sha256'],x=x,public=public,descriptors=desc,excluded=excluded)
    # Ordinary pickle bytes avoid transferring ownership of transient worker
    # shared-memory tensor handles. The queue is bounded and is not a dataset.
    return pickle.dumps(value,protocol=5)

class OrderedPrefetch:
    def __init__(self,tasks,*,fields,categories,weights,workers=6,capacity=12):
        if not 1<=workers<=8 or not workers<=capacity<=24:raise ValueError('bounded prefetch geometry')
        self.tasks=iter(tasks);self.pending=deque();self.capacity=capacity
        self.executor=ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(fields,categories,weights))
    def __enter__(self):return self
    def __iter__(self):return self
    def __next__(self):
        while len(self.pending)<self.capacity:
            try:task=next(self.tasks)
            except StopIteration:break
            self.pending.append((task[:2],self.executor.submit(prepare_one,task)))
        if not self.pending:raise StopIteration
        expected,task=self.pending.popleft();value=pickle.loads(task.result())
        if tuple(value['key'])!=tuple(expected):raise ValueError('prefetch changed original frame order')
        return value
    def __exit__(self,*error):
        for _,future in self.pending:future.cancel()
        self.executor.shutdown(wait=True,cancel_futures=True)

def move_tensors(value,device):
    if isinstance(value,torch.Tensor):return value.to(device,non_blocking=True)
    if isinstance(value,dict):return {k:move_tensors(v,device) for k,v in value.items()}
    if isinstance(value,list):return [move_tensors(v,device) for v in value]
    if isinstance(value,tuple):return tuple(move_tensors(v,device) for v in value)
    return value
