"""Reconstruct only saved query replies; no new game or future disclosure."""
import json, gzip
from collections import defaultdict
from pathlib import Path
import torch
from .compact import W, write_json, sha
from .query_input_v3 import bind_response_to_original_actor
from .policy_information_v4 import EncoderContract, CombatPolicy, Vocabulary, encode_inputs
from .information_selector_v6 import InformationSelector
from .learning_query_v2 import predict
from .train import Data


def run():
    root = W / "combat_rebuild/information_run_007"
    live = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/"
                "human_input_v68/diagnostics/combat_rebuild_20261016/information_live_diagnostic_003")
    state = torch.load(root / "checkpoint.pt", map_location="cpu", weights_only=False)
    c = EncoderContract(); c.fields = Vocabulary(state["fields"]); c.categories = Vocabulary(state["categories"])
    s = InformationSelector(state["symbols"], state["blueprints"]); s.load_state_dict(state["information"])
    model = CombatPolicy(c, 64); model.load_state_dict(state["combat"]); model.eval(); s.eval()
    manifest = json.loads((root / "MANIFEST.json").read_bytes())
    data = Data([g["compact"] for g in manifest["games"]], c)
    compact = Path(manifest["games"][0]["compact"])
    stored_terrain = json.loads((compact / "TERRAIN.json").read_bytes())
    assert sha(compact / "terrain.npz") == stored_terrain["sha256"]
    runtime_terrain = json.loads((live / "MODEL_TERRAIN_RECEIPTS.jsonl").read_text().splitlines()[0])
    assert stored_terrain["receipt"]["identity"] == runtime_terrain["identity"]
    assert stored_terrain["receipt"]["sources"] == runtime_terrain["sources"]
    terrain = next(iter(data.terrain.values()))
    with (live / "MODEL_INFORMATION_QUERIES.jsonl").open(encoding="utf8") as stream:
        responses = [json.loads(line) for line in stream]
    origins = defaultdict(dict)
    for response in responses:
        fixed = bind_response_to_original_actor(response)
        for old, new in zip(response["facts"], fixed["facts"]):
            if "query_ui_actor_binding" not in new:
                continue
            key = (response["completed_tick"], old["subject"], old["field"], json.dumps(old["value"], sort_keys=True))
            origins[key][new["subject"]] = new["query_ui_actor_binding"]
    results = []
    corrected = live / "corrected_query_inputs_v3"
    corrected.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    with (live / "MODEL_ACTIONS.jsonl").open(encoding="utf8") as stream:
        actions = [json.loads(line) for line in stream]
    for index, action in enumerate(r for r in actions if r["kind"] == "model_command_ack"):
        frame = json.loads(gzip.decompress(Path(action["input_file"]).read_bytes()))
        old = json.loads(json.dumps(frame))
        changed = 0
        for fact in frame["facts"]:
            if not fact["subject"].startswith("ui_command:"):
                continue
            key = (frame["completed_tick"] - fact.get("query_age_ticks", 0), fact["subject"],
                   fact["field"], json.dumps(fact["value"], sort_keys=True))
            matches = origins.get(key, {})
            if not matches:
                continue
            assert len(matches) == 1, "ambiguous original acquired actor"
            actor, proof = next(iter(matches.items()))
            fact["query_ui_original_subject"] = fact["subject"]
            fact["query_ui_actor_binding"] = proof
            fact["subject"] = actor
            changed += 1
        frame["query_handler_version"] = 3
        target = corrected / f"{index:03d}.json.gz"
        target.write_bytes(gzip.compress(json.dumps(frame).encode(), mtime=0))
        # This is an encoding counterfactual, not a claim of live behavior.
        predictions = {}
        for name, obs in (("before", old), ("after", frame)):
            x, px = encode_inputs(c, s, obs, terrain)
            d, trace = predict(model, x, px, owner=1003)
            predictions[name] = dict(prediction=d, actor_probability=trace.get("scheduler_actor_probability"))
        results.append(dict(index=index, tick=frame["completed_tick"], rebound_facts=changed,
                            predictions=predictions, corrected_input=str(target)))
    report = dict(source=str(live), frames=results, menu_binding_fixed=True, original_inputs_unchanged=True,
                  behavioral_counterfactual_not_live=True, terrain_source="retained same-map training terrain",
                  combat_ability_proved=False)
    write_json(root / "ACTUAL_MENU_IDENTITY_ENCODING_QA.json", report)
    print(json.dumps([dict(index=r["index"], before=r["predictions"]["before"]["prediction"],
                           after=r["predictions"]["after"]["prediction"]) for r in results]))


if __name__ == "__main__":
    run()
