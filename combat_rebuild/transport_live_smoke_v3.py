"""Short transport verification; scripted probes, never a model battle."""
import argparse
import math
import time
import threading
from pathlib import Path
from types import SimpleNamespace
from .compact import W, write_json, sha
from .backend_construction_v3 import open_match
from .actions_public_capture_v2 import bind
from .catalogue import ArmyCatalogue
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import submit, verify_roles
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema="public_capture_transport_smoke_v3", model_test=False,
                  scripted_transport_probe=True, learned_policy=False, finished=False)
    write_json(output / "RESULT.json", report)
    options = SimpleNamespace(speed=8, lane=0, output=output,
        native_ready=W / "fresh_start_20261006_trial/native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json",
        diagnostic=True, release_receipt=None, commander_mode="ordinary_available",
        collection_only=False, takeover_candidate=False, takeover_dev=False,
        collector="fresh_start_20261006_trial.evaluation.human_native_collector_model_v112:create_collector")
    bound = None
    try:
        with open_match(options) as bound:
            adapter, session = bound["adapter"], bound["session"]
            channel = bound["attachment"]["channel"]
            sampler = bound["attachment"]["sampler"]
            observer = fresh_observer(adapter, session, expected_token=channel.expected_session_token)
            roles = verify_roles(observer.players)
            own = next(p for p in observer.players if p["player_id"] == roles["model_player_id"])
            assert own["human"] and not own["ai_is_ai_player"] and not own["ai_enabled"]
            report["roles"] = roles
            stop = threading.Event()
            def sample():
                result = adapter.poll(session, bound["request"], 1, 3., stop)
                row = sampler.last_completed_state_row
                if row is None or row["game_state"] != 0:
                    raise ValueError("transport probe requires actual active own callback")
                return row
            first = sample()
            aux = first["own_auxiliary"]
            squad = aux["squads"][0]
            points = aux["player_information"]["domains"]["player_view_v23"]["public_points"]
            vp = min((p for p in points if p["kind"] == "victory"),
                     key=lambda p: (p["position"][0]-squad["position"][0])**2
                                   +(p["position"][1]-squad["position"][2])**2)
            decision = dict(opcode=42, actor_id=squad["id"], target_kind="entity",
                            target_id=vp["runtime_entity_id"], argument_symbol=None, queued=False)
            action, context, transport = bind(decision, first, roles, ArmyCatalogue().symbols)
            report.update(initial_callback=first, point=vp, decision=decision, transport=transport)
            report["ack"] = submit(channel, action, context)
            write_json(output / "RESULT.json", report)
            records, start = [], time.monotonic()
            while time.monotonic() - start < 30.:
                row = sample()
                current = next((s for s in row["own_auxiliary"]["squads"] if s["id"] == squad["id"]), None)
                point = next(p for p in row["own_auxiliary"]["player_information"]["domains"]
                             ["player_view_v23"]["public_points"]
                             if p["runtime_entity_id"] == vp["runtime_entity_id"])
                records.append(dict(tick=row["sample_completed_world_ticks"],
                                    own_squad=current, point=point))
                if current is not None:
                    movement = math.hypot(current["position"][0]-squad["position"][0],
                                          current["position"][2]-squad["position"][2])
                    report["max_observed_squad_displacement"] = max(
                        report.get("max_observed_squad_displacement", 0.), movement)
                time.sleep(.15)
            report["actual_after_callbacks"] = records
            report["movement_observed"] = report.get("max_observed_squad_displacement", 0.) > 5.
        report.update(finished=True, cleanup=bound["cleanup"],
                      native_trace_integrity=bound["native_trace_integrity"],
                      native_speed=bound["speed_observation"])
        assert all(report["cleanup"].values())
        assert report["native_trace_integrity"]["verified"]
        assert report["movement_observed"], "ACK alone is insufficient for transport acceptance"
    finally:
        if bound is not None:
            report["cleanup"] = bound.get("cleanup")
        report["ended_at"] = time.time()
        write_json(output / "RESULT.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    run(p.parse_args().output)
