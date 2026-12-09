"""Recover an interrupted offline conversion in a new directory only.

Replay every original bracket in order, reproduce every old committed frame,
and preserve the original failure. Native-fault diagnostics include the current
frame/stage and a faulthandler stack; successful recovery is not a root-cause claim.
"""
import argparse,faulthandler,json,os,time,hashlib,traceback
from pathlib import Path
from types import FunctionType
from . import compact_fast,compact
from .facts_fast import FactSource
from ai_live_ui_facts_v101 import LiveAIUILedger
from ai_live_ui_replayer_v102 import iter_original_brackets


def run(raw,failed,output):
    raw,failed,output=map(Path,(raw,failed,output))
    if output.exists():raise ValueError('recovery output already used')
    original_start=json.loads((failed/'START.json').read_bytes())
    if Path(original_start['raw_output']).resolve()!=raw.resolve():raise ValueError('failed source differs')
    if (failed/'RESULT.json').exists():raise ValueError('original conversion already completed')
    old_rows=[json.loads(v) for v in (failed/'INDEX.jsonl').read_bytes().splitlines()]
    old_index_sha=compact.sha(failed/'INDEX.jsonl')
    log=output.parent/(output.name+'_FATAL_STACK.txt')
    context=output.parent/(output.name+'_CONTEXT.json')
    def stage(index,phase):
        compact.write_json(context,dict(index=index,phase=phase,pid=os.getpid(),at=time.time(),
            raw=str(raw),failed=str(failed),output=str(output)))
    class Writer(compact.CompactWriter):
        def add(self,source,*values):
            index=len(self.rows);stage(index,'writing_and_verifying_committed_frame')
            entry=super().add(source,*values)
            if index<len(old_rows):
                compact.require(entry==old_rows[index],'reconstructed committed frame/index differs')
                compact.require(compact.sha(self.output/entry['file'])==compact.sha(failed/entry['file']),
                    'committed compressed frame bytes differ')
            return entry
    def replay(source,*,trace_path,binding,static_catalogue,writer):
        ledger=LiveAIUILedger(episode=binding['episode'],observer=binding['observer'],static_catalogue=static_catalogue)
        state=None
        for frame,before,after,state in iter_original_brackets(source,trace_path=trace_path,pid=binding['pid']):
            index=state['index'];stage(index,'authenticating_source_and_causal_ledger')
            fact_source=FactSource(frame,before,after,episode=binding['episode'],observer=binding['observer'],
                pid=binding['pid'],view_evidence=binding['view_evidence'],static_catalogue=static_catalogue,ledger=ledger)
            stage(index,'admitting_structured_facts');values=fact_source.admitted()
            writer.add(fact_source,*values)
        compact.require(state is not None,'empty original journal')
        return dict(processed_input_count=len(writer.rows),**state)
    original=compact_fast.convert
    convert=FunctionType(original.__code__,dict(original.__globals__,CompactWriter=Writer,
        replay_to_writer=replay,__file__=__file__),original.__name__,original.__defaults__,original.__closure__)
    with log.open('x',encoding='utf8') as fatal:
        faulthandler.enable(file=fatal,all_threads=True)
        try:
            stage(0,'verifying_original_raw_seal');result=convert(raw,output)
            compact.require(compact.sha(failed/'INDEX.jsonl')==old_index_sha,'original failed prefix was changed')
            stage(result['observations'],'aligning_all_original_commands')
            from .alignment import align
            align(raw,output)
            compact.write_json(output/'RECOVERY_RECEIPT.json',dict(completed=True,original_failed=str(failed),
                original_index_sha256=old_index_sha,old_committed_frames_verified=len(old_rows),
                all_frames_replayed_in_original_order=True,original_prefix_unmodified=True,
                native_fault_root_cause_confirmed=False,data_deleted=False,finished=time.time()))
            stage(result['observations'],'completed')
        except BaseException as error:
            compact.write_json(output.parent/(output.name+'_RECOVERY_FAILURE.json'),
                dict(error=repr(error),traceback=traceback.format_exc(),at=time.time(),data_deleted=False))
            raise
        finally:faulthandler.disable()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('raw');parser.add_argument('failed');parser.add_argument('output')
    args=parser.parse_args();run(args.raw,args.failed,args.output)
