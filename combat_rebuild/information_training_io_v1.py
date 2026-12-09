"""Bounded evidence cache for the two-model learner on a shared desktop."""
from collections import OrderedDict
from .train_query_v4 import Inputs as PreviousInputs

class Inputs(PreviousInputs):
    def __init__(self,data,device,max_frames=4):
        super().__init__(data,device);self.max_frames=max_frames
    def frame(self,row):
        key=(row['game'],row['index'])
        if key not in self.frames:
            # Evict BEFORE decoding a several-MB JSON evidence frame. These
            # objects expand substantially in RAM; a 96-frame LRU was excessive.
            while len(self.frames)>=self.max_frames:self.frames.popitem(last=False)
            self.frames[key]=self.data.readers[key[0]].read(self.data.indices[key[0]][key[1]])
        self.frames.move_to_end(key);return self.frames[key]
