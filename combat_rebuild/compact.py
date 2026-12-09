"""One copy of source evidence; compressed admitted facts with exact causal links.

No old CAS snapshots, repeated ordered payloads or per-frame ledger copies are
written. The original journal and native trace remain the reconstruction source.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

W=Path(__file__).resolve().parents[1]
O=W/'audit/training_request_20261012'
TC=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/toolchain')
sys.path[:0]=[str(O),str(W),str(TC/'src'),str(TC/'tools')]
from ai_collect_data_v84 import canonical, require, sha
from ai_io_v98 import write_json
from ai_live_ui_replayer_v102 import decode, replay_to_writer


def encode(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')


def read_frame(root, entry):
    path=Path(root)/entry['file']
    raw=gzip.decompress(path.read_bytes())
    require(hashlib.sha256(raw).hexdigest()==entry['sha256'],'compact frame hash changed')
    frame=decode(raw)
    require(frame['index']==entry['index'] and frame['completed_tick']==entry['completed_tick'], 'compact index differs')
    return frame


class CompactWriter:
    def __init__(self, output, *, binding, raw_output):
        self.output=Path(output); self.output.mkdir(parents=True,exist_ok=False)
        (self.output/'frames').mkdir()
        self.binding=binding; self.raw_output=Path(raw_output); self.rows=[]
        self.terrain_written=False; self.logical_bytes=0; self.stored_bytes=0
        self.last_progress=0.

    def add(self, source, snapshot, receipt, facts, admission):
        require(source.pid==self.binding['pid'] and source.observer==self.binding['observer']
                and source.episode==self.binding['episode']
                and source.view_binding['process_create_time']==self.binding['process_create_time'], 'source identity changed')
        require(hashlib.sha256(canonical(facts)).hexdigest()==admission['admitted_sha256'],'admitted facts differ')
        end=receipt['completed_tick']
        require(not self.rows or end>=self.rows[-1]['completed_tick'],'causal order regressed')
        if not self.terrain_written:
            import numpy as np
            arrays, terrain_receipt=source.terrain_tokens()
            require(terrain_receipt['dropped_source_samples']==0,'terrain incomplete')
            np.savez_compressed(self.output/'terrain.npz',**arrays)
            write_json(self.output/'TERRAIN.json',dict(receipt=terrain_receipt,sha256=sha(self.output/'terrain.npz')))
            self.terrain_written=True
        bindings=dict(candidates=source.candidate_bindings(),menus=source.menu_bindings(),
            static_blueprints=source.static_blueprint_bindings(),production_blueprints=source.production_blueprint_bindings(),
            ui_identities=source.ui_identity_bindings())
        index=len(self.rows)
        frame=dict(schema='compact_admitted_facts_v1',index=index,completed_tick=end,
            native_sequence=source.frame['sequence'],input_complete=admission['input_complete'],
            facts=facts,bindings=bindings,receipt=receipt,admission=admission,
            snapshot_sha256=hashlib.sha256(canonical(snapshot)).hexdigest(),
            observer_row_sha256=hashlib.sha256(canonical(source.observer_row)).hexdigest(),
            original_journal_index=index,all_admitted_facts_retained=True,
            raster_input=False,training_eligible=False)
        raw=encode(frame); compressed=gzip.compress(raw,compresslevel=3,mtime=0)
        path=self.output/'frames'/f'{index:06d}.json.gz'
        with path.open('xb') as stream: stream.write(compressed)
        entry=dict(index=index,file=path.relative_to(self.output).as_posix(),
            completed_tick=end,native_sequence=source.frame['sequence'],
            input_complete=admission['input_complete'],sha256=hashlib.sha256(raw).hexdigest(),
            bytes=len(raw),stored_bytes=len(compressed),fact_count=len(facts))
        with (self.output/'INDEX.jsonl').open('ab') as stream:
            stream.write(encode(entry)+b'\n'); stream.flush()
        self.rows.append(entry); self.logical_bytes+=len(raw); self.stored_bytes+=len(compressed)
        if time.monotonic()-self.last_progress>3:
            write_json(self.output/'PROGRESS.json',dict(phase='converting',pid=os.getpid(),
                observations=len(self.rows),complete=sum(r['input_complete'] for r in self.rows),
                logical_bytes=self.logical_bytes,stored_bytes=self.stored_bytes,updated=time.time()))
            self.last_progress=time.monotonic()
        return entry


def convert(raw_output, output):
    from ai_collect_v86 import CATALOGUE,CATALOGUE_SHA
    from fresh_start_20261006_trial.evaluation.human_static_mechanics_v66 import StaticMechanicsCatalogue
    p=Path(raw_output)
    closed=decode((p/'RAW_JOURNAL_CLOSED_V94.json').read_bytes())
    require(closed['verified'] is True and all(closed['cleanup'].values()),'closed natural lifetime required')
    for name,field in [('BRACKET_JOURNAL_V94.jsonl','journal_sha256'),('CALLBACKS_V90.jsonl','callbacks_sha256'),('JOURNAL_START_V94.json','start_sha256')]:
        require(sha(p/name)==closed[field],'raw evidence changed: '+name)
    trace=closed['closed_trace']; require(trace['verified'] and sha(trace['path'])==trace['sha256'],'trace changed')
    start=decode((p/'JOURNAL_START_V94.json').read_bytes())
    require(all(sha(f)==h for f,h in start['source_pins'].items()),'capture source pins changed')
    binding=start['binding']; require(binding['pid']==trace['pid'] and binding['process_create_time']==trace['create_time'],'lifetime differs')
    writer=CompactWriter(output,binding=binding,raw_output=p)
    cat=StaticMechanicsCatalogue(CATALOGUE,expected_sha256=CATALOGUE_SHA)
    write_json(writer.output/'START.json',dict(raw_output=str(p),binding=binding,
        raw_closed_sha256=sha(p/'RAW_JOURNAL_CLOSED_V94.json'),
        source_pins={str(Path(__file__)):sha(__file__)},started=time.time(),pid=os.getpid()))
    result=replay_to_writer(p,trace_path=trace['path'],binding=binding,static_catalogue=cat,writer=writer)
    require(result['processed_input_count']==closed['journal_records'] and result['chain_sha256']==closed['journal_chain_sha256'],
        'full original journal not reproduced')
    for entry in writer.rows: read_frame(writer.output,entry)  # Every saved frame, not a sample.
    result.update(completed=True,observations=len(writer.rows),complete=sum(r['input_complete'] for r in writer.rows),
        logical_bytes=writer.logical_bytes,stored_bytes=writer.stored_bytes,
        index_sha256=sha(writer.output/'INDEX.jsonl'),original_evidence_retained=True,
        training_eligible=False,finished=time.time())
    write_json(writer.output/'RESULT.json',result)
    print(json.dumps(result))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw_output',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    try: convert(args.raw_output,args.output)
    except BaseException as e:
        if args.output.exists():write_json(args.output/'FAILED.json',dict(error=type(e).__name__+': '+str(e),at=time.time()))
        raise
