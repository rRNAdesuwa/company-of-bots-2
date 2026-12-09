"""One-frame LRU and bounded, hash-checked decompression; no evidence dropped."""
import gzip,hashlib
from .information_training_io_v1 import Inputs as PreviousInputs
from .compact import decode,require,canonical
from .bindings import augment

class Inputs(PreviousInputs):
    def __init__(self,data,device,max_frames=1):super().__init__(data,device,max_frames=max_frames)
    def frame(self,row):
        key=(row['game'],row['index'])
        if key not in self.frames:
            self.frames.clear();reader=self.data.readers[key[0]];entry=self.data.indices[key[0]][key[1]]
            size=entry['bytes'];require(0<size<64*2**20,'unexpected indexed frame size')
            with gzip.open(reader.root/entry['file'],'rb') as stream:raw=stream.read(size+1)
            require(len(raw)==size and hashlib.sha256(raw).hexdigest()==entry['sha256'],'bounded frame bytes/hash differ')
            frame=decode(raw);del raw
            require(frame['index']==entry['index'] and frame['completed_tick']==entry['completed_tick'],'compact index differs')
            self.frames[key]=reader.augment_frame(frame)
        return self.frames[key]
