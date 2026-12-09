"""Bounded paid-construction transport probe; no model performance claim."""
import argparse
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from .compact import W, write_json
from .backend_construction_v3 import open_match
from .actions_public_capture_v2 import bind
from .catalogue import ArmyCatalogue
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import submit, verify_roles
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema="paid_barracks_transport_probe_v4", model_test=False,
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
            channel, sampler = bound["attachment"]["channel"], bound["attachment"]["sampler"]
            observer = fresh_observer(adapter, session, expected_token=channel.expected_session_token)
            roles = verify_roles(observer.players)
            own = next(p for p in observer.players if p["player_id"] == roles["model_player_id"])
            assert own["human"] and not own["ai_is_ai_player"] and not own["ai_enabled"]
            stop = threading.Event()
            def sample():
                adapter.poll(session, bound["request"], 1, 3., stop)
                row = sampler.last_completed_state_row
                if row is None or row["game_state"] != 0:
                    raise ValueError("active actual callback required")
                return row
            first = sample()
            squad = first["own_auxiliary"]["squads"][0]
            hq = next(e for e in first["entities"] if e["owner_id"] == roles["model_player_id"]
                      and e["blueprint"].endswith("/hq/hq_mp"))
            angle = math.pi / 32.
            probes, position = [], None
            for dx, dz in ((10, 0), (-10, 0), (0, 10), (0, -10), (14, 14), (-14, -14),
                           (14, -14), (-14, 14), (20, 0), (-20, 0), (0, 20), (0, -20)):
                x, z = hq["x"] + dx, hq["z"] + dz
                legal = channel.can_construct(squad["id"], "barracks_mp", x, z,
                    player_index=roles["model_player_index"], orientation_radians=angle)
                probes.append(dict(x=x, z=z, native_placement_valid=legal))
                if legal:
                    position = [x, 0., z]
                    break
            assert position is not None, "no native-confirmed test placement"
            before = sample()
            decision = dict(opcode=79, actor_id=squad["id"], target_kind="position",
                            position=position, argument_symbol="ebps:1610",
                            direction_bin=0, queued=False)
            action, context, transport = bind(decision, before, roles, ArmyCatalogue().symbols)
            report.update(roles=roles, placement_probes=probes, initial_callback=before,
                          decision=decision, transport=transport)
            report["ack"] = submit(channel, action, context)
            write_json(output / "RESULT.json", report)
            start = time.monotonic()
            records = []
            while time.monotonic() - start < 30.:
                row = sample()
                buildings = [e for e in row["entities"] if e["owner_id"] == roles["model_player_id"]
                             and e["blueprint"].endswith("/base_building/barracks_mp")]
                tech = row["own_auxiliary"]["player_information"]["domains"].get("own_technology", {})
                records.append(dict(tick=row["sample_completed_world_ticks"], buildings=buildings,
                                    resources=row["resources"], technology=tech))
                report["building_observed"] = bool(buildings) or report.get("building_observed", False)
                completed = any(b.get("blueprint") == "barracks_mp" and b.get("progress") == 1
                                for b in tech.get("buildings", []))
                if completed:
                    report["building_completed"] = True
                    break
                time.sleep(.15)
            report["actual_after_callbacks"] = records
        report.update(finished=True, cleanup=bound["cleanup"],
                      native_trace_integrity=bound["native_trace_integrity"],
                      native_speed=bound["speed_observation"])
        assert all(report["cleanup"].values()) and report["native_trace_integrity"]["verified"]
        assert report.get("building_observed"), "ACK alone does not verify construction"
        message = report["ack"]["ack"]["message"]
        assert "resource_debit_verified=1" in message
        assert "manpower_cost=160" in message and "fuel_cost=10" in message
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
