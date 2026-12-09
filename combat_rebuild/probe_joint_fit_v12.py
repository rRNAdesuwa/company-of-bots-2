"""Bounded representation/loss diagnostic on known training inputs.

Teacher queries are explicit generated curricula. This is a memorization probe,
not validation, not an autonomous-query score and never a deployable checkpoint.
"""
import json
import random
import time
from collections import Counter
import torch
from .compact import W, write_json, sha
from .train import Data
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector
from .policy_information_v5 import EncoderContract, CombatPolicy, Vocabulary, encode_inputs
from .query_curriculum_v5 import trajectory
from .learning_supervision_v5 import loss
from .learning_query_v4 import predict


def run():
    torch.set_num_threads(2)
    torch.manual_seed(2026102012)
    root = W / "combat_rebuild"
    output = root / "joint_fit_probe_012"
    output.mkdir(exist_ok=False)
    baseline = root / "information_run_008"
    receipt = json.loads((baseline / "RESULT.json").read_bytes())["checkpoint"]
    assert sha(receipt["path"]) == receipt["sha256"]
    state = torch.load(receipt["path"], map_location="cpu", weights_only=False)
    manifest = json.loads((baseline / "MANIFEST.json").read_bytes())
    contract = EncoderContract()
    contract.fields = Vocabulary(state["fields"])
    contract.categories = Vocabulary(state["categories"])
    data = Data([g["compact"] for g in manifest["games"]], contract)
    indexed = {(r["game"], r["ordinal"]): r for r in data.labels}
    preflight = json.loads((root / "FAMILY_TRAINING_V11_PREFLIGHT.json").read_bytes())
    selector = InformationSelector(state["symbols"], state["blueprints"])
    selector.load_state_dict(state["information"])
    model = CombatPolicy(contract, state["width"])
    model.load_state_dict(state["combat"])
    inputs = Inputs(data, "cpu")
    cases = []
    for item in preflight["real_opcode_joint_gradients"]:
        row = indexed[item["game"], item["ordinal"]]
        assert row["game"] in manifest["train_games"]
        obs = trajectory(row, inputs.frame(row), contract.catalogue)[-1][0]
        x, px = encode_inputs(contract, selector, obs, data.terrain[row["game"]])
        cases.append((row, x, px))
    inputs.frames.clear()
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(selector.parameters()), lr=.001)
    started = time.time()
    def evaluate(step):
        counts = Counter()
        examples = []
        with torch.no_grad():
            for row, x, px in cases:
                d = row["decision"]
                p, _ = predict(model, x, px, owner=data.readers[row["game"]].start["binding"]["observer"])
                actor = bool(p and p["actor_id"] == d["actor_id"])
                action = actor and p["opcode"] == d["opcode"]
                argument = action and p.get("argument_symbol") == d.get("argument_symbol")
                counts["actor"] += int(actor)
                counts["actor_opcode"] += int(action)
                counts["actor_opcode_argument"] += int(argument)
                examples.append(dict(expected=d, prediction=p, actor_action_argument=argument))
        value = dict(step=step, cases=len(cases), matches=counts, examples=examples,
                     elapsed=time.time()-started, teacher_queries=True,
                     training_data_only=True, heldout_used=False,
                     capacity_probe_only=True, combat_ability_proved=False)
        write_json(output / f"EVALUATION_{step:06d}.json", value)
        print(json.dumps({k: v for k, v in value.items() if k != "examples"}), flush=True)
        return value
    initial = evaluate(0)
    rng = random.Random(2026102012)
    for step in range(1, 301):
        optimizer.zero_grad(set_to_none=True)
        for row, x, px in rng.sample(cases, 4):
            total, _ = loss(model, x, px, row["decision"])
            assert torch.isfinite(total)
            (total/4).backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(selector.parameters()), 2.)
        optimizer.step()
        if step % 100 == 0:
            final = evaluate(step)
    write_json(output / "RESULT.json", dict(completed=True, steps=300,
               parent_sha256=receipt["sha256"], source_sha256=sha(__file__),
               initial=initial, final=final, no_checkpoint_saved=True,
               no_game_started=True, no_data_deleted=True,
               not_autonomous_query_training=True, not_validation=True))


if __name__ == "__main__":
    run()
