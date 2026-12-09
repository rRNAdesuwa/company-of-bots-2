"""Same exact compact format; authenticate the new real post-switch epoch."""
from pathlib import Path
from types import FunctionType
from . import compact
from .view_epoch import FactSource
from ai_live_ui_facts_v101 import LiveAIUILedger
from ai_live_ui_replayer_v102 import iter_original_brackets

def replay(output,*,trace_path,binding,static_catalogue,writer):
    ledger=LiveAIUILedger(episode=binding['episode'],observer=binding['observer'],static_catalogue=static_catalogue);state=None
    for frame,before,after,state in iter_original_brackets(output,trace_path=trace_path,pid=binding['pid']):
        source=FactSource(frame,before,after,episode=binding['episode'],observer=binding['observer'],pid=binding['pid'],
            view_evidence=binding['view_evidence'],static_catalogue=static_catalogue,ledger=ledger)
        writer.add(source,*source.admitted())
    compact.require(state is not None,'empty original journal')
    return dict(processed_input_count=len(writer.rows),**state)

_old=compact.convert
convert=FunctionType(_old.__code__,dict(_old.__globals__,replay_to_writer=replay,__file__=__file__),_old.__name__,_old.__defaults__,_old.__closure__)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('raw_output',type=Path);p.add_argument('output',type=Path);a=p.parse_args();convert(a.raw_output,a.output)
