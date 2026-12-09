"""Replay an actual compressed capture prefix through unchanged input checks."""
from pathlib import Path
import itertools,json,time
from .compact import W,CompactWriter,read_frame,write_json,sha
from .facts_fast import FactSource
from .compressed_raw_storage_v1 import compressed
from .reclaim_closed_raw_20261023 import allocated
from ai_live_ui_facts_v101 import LiveAIUILedger
from ai_live_ui_replayer_v102 import iter_original_brackets
from ai_collect_v86 import CATALOGUE,CATALOGUE_SHA
from fresh_start_20261006_trial.evaluation.human_static_mechanics_v66 import StaticMechanicsCatalogue

def run(raw):
    raw=Path(raw);start=json.loads((raw/'JOURNAL_START_V94.json').read_bytes());binding=start['binding']
    trace=raw/'native_logs'/f"coh2_player_render_semantic_{binding['pid']}.jsonl"
    assert compressed(trace) and compressed(raw/'CALLBACKS_V90.jsonl')
    cat=StaticMechanicsCatalogue(CATALOGUE,expected_sha256=CATALOGUE_SHA)
    ledger=LiveAIUILedger(episode=binding['episode'],observer=binding['observer'],static_catalogue=cat)
    output=W/'combat_rebuild/compressed_prefix_20261023'
    writer=CompactWriter(output,binding=binding,raw_output=raw)
    for frame,before,after,state in itertools.islice(iter_original_brackets(raw,trace_path=trace,pid=binding['pid']),8):
        source=FactSource(frame,before,after,episode=binding['episode'],observer=binding['observer'],pid=binding['pid'],
            view_evidence=binding['view_evidence'],static_catalogue=cat,ledger=ledger)
        writer.add(source,*source.admitted())
    assert len(writer.rows)==8
    for entry in writer.rows:read_frame(output,entry)
    receipt=dict(passed=True,scope='first eight actual ordered frames only',whole_game_qualified=False,
        raw=str(raw),saved_frames=8,complete_frames=sum(r['input_complete'] for r in writer.rows),
        source_pins_unchanged=all(sha(p)==h for p,h in start['source_pins'].items()),
        strict_raw_sequence_and_causal_readback=True,all_saved_frames_reloaded_exactly=True,
        storage=[dict(path=str(p),logical_bytes=p.stat().st_size,allocated_bytes=allocated(p),ntfs_compressed=compressed(p))
                 for p in [trace,raw/'CALLBACKS_V90.jsonl',raw/'episode_0001/states.jsonl']],at=time.time())
    assert receipt['source_pins_unchanged']
    write_json(W/'combat_rebuild/COMPRESSED_RAW_ACTUAL_PREFIX_QA_20261023.json',receipt)
    print(json.dumps(receipt))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('raw');run(p.parse_args().raw)
