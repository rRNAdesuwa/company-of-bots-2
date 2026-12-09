"""Compare the optimized live model interpreter to original genuine brackets."""
import itertools,json,time
from pathlib import Path
from .compact import W,canonical,sha,write_json
from .online import FastSource
from model_live_ui_facts_v109 import ModelLiveUIFactSource,ModelLiveUILedger
from ai_live_ui_replayer_v102 import iter_original_brackets
from ai_collect_v86 import CATALOGUE,CATALOGUE_SHA
from fresh_start_20261006_trial.evaluation.human_static_mechanics_v66 import StaticMechanicsCatalogue

def run():
    raw=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/model_tests_v117/game_003')
    view=json.loads((raw/'MODEL_OWNER_BINDING_V109.jsonl').read_bytes().splitlines()[0])
    life=json.loads((raw/'NATIVE_LIFECYCLE.json').read_bytes());trace=life['native_trace_integrity']
    path=trace.get('path') or trace.get('trace_path')
    if path is None:
        print(json.dumps(trace));raise ValueError('trace path unknown')
    cat=StaticMechanicsCatalogue(CATALOGUE,expected_sha256=CATALOGUE_SHA)
    ledgers=[ModelLiveUILedger(episode=view['episode'],observer=view['observer'],static_catalogue=cat) for _ in range(2)]
    rows=[]
    for frame,before,after,_ in itertools.islice(iter_original_brackets(raw,trace_path=path,pid=view['pid']),8):
        values=[]
        for cls,ledger in zip((ModelLiveUIFactSource,FastSource),ledgers):
            source=cls(frame,before,after,episode=view['episode'],observer=view['observer'],pid=view['pid'],view_evidence=view,static_catalogue=cat,ledger=ledger)
            values.append(canonical(source.admitted()))
        assert values[0]==values[1],'optimized source changed actual model input'
        rows.append(dict(sequence=frame['sequence'],exact=True))
    assert len(rows)==8
    write_json(W/'combat_rebuild/ONLINE_FACTS_REAL_QA.json',dict(rows=rows,all_exact=True,old_game_used_only_for_interpreter_QA=True,new_training_data=False,at=time.time()))
    print('eight actual human-owner brackets exactly matched')

if __name__=='__main__':run()
