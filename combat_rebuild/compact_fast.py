"""Verified-equivalent proof digest reuse for new full-input collections."""
from pathlib import Path
from types import FunctionType
from . import compact_epoch as reference
from .facts_fast import FactSource

_replay=reference.replay
replay=FunctionType(_replay.__code__,dict(_replay.__globals__,FactSource=FactSource),_replay.__name__,_replay.__defaults__,_replay.__closure__)
_convert=reference.convert
convert=FunctionType(_convert.__code__,dict(_convert.__globals__,replay_to_writer=replay,__file__=__file__),_convert.__name__,_convert.__defaults__,_convert.__closure__)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('raw_output',type=Path);p.add_argument('output',type=Path);a=p.parse_args();convert(a.raw_output,a.output)
