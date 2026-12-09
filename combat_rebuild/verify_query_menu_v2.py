"""Reconstruct genuine live brackets to verify corrected technology responses."""
import hashlib,json
from pathlib import Path
from .compact import W,canonical,write_json,sha
from .online import FastSource
from .query_input_v2 import QuerySession,Request
from .bindings import augment
from model_live_ui_facts_v109 import ModelLiveUILedger
from ai_live_ui_replayer_v102 import iter_original_brackets
from ai_collect_v86 import CATALOGUE,CATALOGUE_SHA
from fresh_start_20261006_trial.evaluation.human_static_mechanics_v66 import StaticMechanicsCatalogue


def run():
    raw=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/combat_rebuild_20261016/query_interface_001')
    v=json.loads((raw/'MODEL_OWNER_BINDING_V109.jsonl').read_bytes().splitlines()[0]);result=json.loads((raw/'RESULT.json').read_bytes())
    cat=StaticMechanicsCatalogue(CATALOGUE,expected_sha256=CATALOGUE_SHA)
    ledger=ModelLiveUILedger(episode=v['episode'],observer=v['observer'],static_catalogue=cat);rows=[]
    for frame,before,after,_ in iter_original_brackets(raw,trace_path=result['native_trace_integrity']['path'],pid=v['pid']):
        source=FastSource(frame,before,after,episode=v['episode'],observer=v['observer'],pid=v['pid'],view_evidence=v,static_catalogue=cat,ledger=ledger)
        _,receipt,facts,admission=source.admitted()
        f=dict(facts=facts,receipt=receipt,admission=admission,completed_tick=receipt['completed_tick'],
               observer_row_sha256=hashlib.sha256(canonical(source.observer_row)).hexdigest(),
               bindings=dict(candidates=source.candidate_bindings(),menus=source.menu_bindings(),
               static_blueprints=source.static_blueprint_bindings(),production_blueprints=source.production_blueprint_bindings(),ui_identities=source.ui_identity_bindings()))
        f=augment(f,source.observer_row)
        if receipt['completed_tick']!=85:continue
        q=QuerySession();q.advance(f,episode=v['episode'])
        assert not any(x['field'].startswith('menu:') for x in q.observation()['facts'])
        response=q.answer(Request('technology','squad:50001'))
        keys={canonical(x) for x in facts}
        assert all(canonical(x) in keys for x in response['facts'])
        fields=[x['field'] for x in response['facts']]
        assert any('reasonUnavailable' in k for k in fields)
        assert any('cost.fuel' in k for k in fields)
        assert any(k.endswith('.available') for k in fields)
        rows.append(dict(tick=receipt['completed_tick'],facts=len(response['facts']),
                         reason_fields=sum('reasonUnavailable' in k for k in fields),
                         source_observer_sha256=response['source_observer_sha256'],all_returned_facts_exact_original=True))
    assert len(rows)==1
    report=dict(passed=True,rows=rows,original_live_result_sha256=sha(raw/'RESULT.json'),
                reinterpreted_original_brackets=True,new_game_started=False,live_technology_missing_fields_corrected=True)
    write_json(W/'combat_rebuild/QUERY_TECHNOLOGY_MENU_V2_QA.json',report);print(json.dumps(report))


if __name__=='__main__':run()
