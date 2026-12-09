"""Verify the callback-only boundary on every real model-control callback."""
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path
from .compact import canonical, sha, write_json
from .callback_query_source_v1 import CallbackQuerySource
from .bindings import augment
from .query_input_v3 import QuerySession
from fresh_start_20261006_trial.evaluation.human_static_mechanics_v66 import StaticMechanicsCatalogue
from ai_collect_v86 import CATALOGUE, CATALOGUE_SHA


def run():
    p = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/"
             "human_input_v68/diagnostics/combat_rebuild_20261016/information_live_diagnostic_005")
    proof = json.loads((p/"MODEL_OWNER_BINDING_V109.jsonl").read_text().splitlines()[0])
    cat = StaticMechanicsCatalogue(CATALOGUE, expected_sha256=CATALOGUE_SHA)
    q = QuerySession()
    rows = []
    first_sample = None
    for line in (p/"CALLBACKS_V90.jsonl").open():
        sample = json.loads(line)
        if sample["label"] != "model_control_tick":
            continue
        first_sample = first_sample or sample
        started = time.perf_counter()
        src = CallbackQuerySource(sample, episode=proof["episode"], observer=proof["observer"],
                                  pid=proof["pid"], static_catalogue=cat)
        _, receipt, facts, admission = src.admitted()
        bindings = dict(candidates=src.candidate_bindings(), menus=src.menu_bindings(),
                        static_blueprints=src.static_blueprint_bindings(),
                        production_blueprints=src.production_blueprint_bindings(),
                        ui_identities=src.ui_identity_bindings())
        frame = dict(facts=facts, bindings=bindings, admission=admission, receipt=receipt,
                     input_complete=False, completed_tick=receipt["completed_tick"],
                     observer_row_sha256=hashlib.sha256(canonical(src.observer_row)).hexdigest())
        frame = augment(frame, src.observer_row)
        q.advance(frame, episode=proof["episode"])
        observation = q.observation()
        assert not observation["query_options"] and not observation["queried_public"]
        assert observation["bindings"]["menus"] == []
        basic = {(f["domain"], f["subject"], f["field"]): f["value"] for f in observation["facts"]}
        assert all(("economy_population", "own_hud", k) in basic for k in ("manpower", "munition", "fuel"))
        assert not any(f["domain"] in ("unit_health", "unit_members", "unit_equipment") for f in observation["facts"])
        assert not admission["input_complete"] and src.frame is None
        rows.append(dict(seq=sample["row"]["seq"], tick=receipt["completed_tick"],
                         seconds=time.perf_counter()-started, facts=len(facts),
                         basic_facts=len(observation["facts"]), candidates=len(bindings["candidates"]),
                         ui_frame_created=False, input_complete=False))
    assert len(rows) == 21
    rejected = []
    for kind in ("wrong_owner", "backward_wall_span", "raw_callback_disagrees"):
        damaged = deepcopy(first_sample)
        owner = proof["observer"]
        if kind == "wrong_owner":
            owner += 1
        elif kind == "backward_wall_span":
            damaged["before"] = damaged["after"] + 1
        else:
            damaged["row"]["own_auxiliary"]["fuel"] = -987654
        try:
            CallbackQuerySource(damaged, episode=proof["episode"], observer=owner,
                                pid=proof["pid"], static_catalogue=cat)
        except (ValueError, KeyError, TypeError, AssertionError):
            rejected.append(kind)
        else:
            raise AssertionError("invalid callback accepted: "+kind)
    report = dict(actual_source=str(p), all_control_callbacks=len(rows), rows=rows,
                  source_sha256=sha(Path(__file__).with_name("callback_query_source_v1.py")),
                  no_ui_frame_created=True, no_unrequested_details_exposed=True,
                  invalid_callbacks_rejected=rejected, live_cadence_not_yet_measured=True)
    write_json(Path(__file__).with_name("CALLBACK_QUERY_BASIC_QA_20261020.json"), report)
    print(json.dumps(dict(callbacks=len(rows), mean_seconds=sum(r["seconds"] for r in rows)/len(rows))))


if __name__ == "__main__":
    run()
