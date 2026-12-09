"""Bounded real-record split, sampling, and joint-gradient preflight."""
import json
import random
from collections import Counter
import torch
from .compact import W, sha, write_json
from .train import Data
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector
from .policy_information_v5 import EncoderContract, CombatPolicy, Vocabulary, encode_inputs
from .query_curriculum_v5 import trajectory
from .action_family_sampling_v1 import strata, batch
from .learning_supervision_v5 import loss
from .learning_query_v4 import actor_mask, argument_mask
from .learning_query_v2 import pointer_index
from .actions import DECODER


def run():
    torch.set_num_threads(2)
    root = W / "combat_rebuild/information_run_008"
    manifest = json.loads((root / "MANIFEST.json").read_bytes())
    receipt = json.loads((root / "RESULT.json").read_bytes())["checkpoint"]
    assert sha(receipt["path"]) == receipt["sha256"]
    state = torch.load(receipt["path"], map_location="cpu", weights_only=False)
    contract = EncoderContract()
    contract.fields = Vocabulary(state["fields"])
    contract.categories = Vocabulary(state["categories"])
    data = Data([g["compact"] for g in manifest["games"]], contract)
    train = [r for r in data.labels if r["game"] not in manifest["holdout_games"]]
    grouped = strata(train)
    assert {id(r) for ops in grouped.values() for rows in ops.values() for r in rows} == {id(r) for r in train}
    rng = random.Random(202610206)
    samples = [p for step in range(1, 601) for p in batch(grouped, step, 4, rng)]
    counts = Counter(name for name, _ in samples)
    assert max(counts.values()) - min(counts.values()) <= 1
    assert all(r["game"] in manifest["train_games"] for _, r in samples)
    assert {r["decision"]["opcode"] for _, r in samples} == {r["decision"]["opcode"] for r in train}
    selector = InformationSelector(state["symbols"], state["blueprints"])
    model = CombatPolicy(contract, state["width"])
    selector.load_state_dict(state["information"])
    model.load_state_dict(state["combat"])
    inputs = Inputs(data, "cpu")
    results = []
    for family, ops in grouped.items():
        for opcode, rows in ops.items():
            checked = False
            for row in rows[:20]:
                frame = inputs.frame(row)
                observation = trajectory(row, frame, contract.catalogue)[-1][0]
                x, px = encode_inputs(contract, selector, observation, data.terrain[row["game"]])
                decision = row["decision"]
                actor = pointer_index(x, DECODER.actor_kind_for_opcode(opcode), decision["actor_id"])
                if not bool(actor_mask(x, opcode)[actor]):
                    continue
                symbol = decision.get("argument_symbol")
                if symbol and not bool(argument_mask(contract, x, opcode, actor)[contract.symbol_index[symbol]]):
                    continue
                model.zero_grad(set_to_none=True)
                selector.zero_grad(set_to_none=True)
                try:
                    total, terms = loss(model, x, px, decision)
                except ValueError:
                    print(json.dumps(dict(failed_decision=decision, game=row["game"],
                                          index=row["index"], keys=x["keys"],
                                          kinds=x["kind"].tolist())), flush=True)
                    raise
                assert torch.isfinite(total)
                total.backward()
                gradients = {name: float(p.grad.norm()) for name, p in model.named_parameters()
                             if p.grad is not None and bool(p.grad.abs().sum())}
                assert "actor_query.weight" in gradients, gradients.keys()
                assert any("opcode" in name for name in gradients)
                if symbol:
                    assert "argument" in terms
                    assert any("argument_query" in name for name in gradients)
                results.append(dict(family=family, opcode=opcode, game=row["game"],
                                    ordinal=row["ordinal"], terms=list(terms), gradients=gradients))
                checked = True
                break
            assert checked, f"no legal joint-gradient example for {family}/{opcode}"
    assert all(p.requires_grad for model_ in (model, selector) for p in model_.parameters())
    report = dict(passed=True, training_rows=len(train), sampled_commands=len(samples),
                  family_samples=counts, train_games=manifest["train_games"],
                  holdout_excluded=True, all_parameters_trainable=True,
                  real_opcode_joint_gradients=results, optimizer_steps=0,
                  no_game_started=True, parent_sha256=receipt["sha256"])
    write_json(W / "combat_rebuild/FAMILY_TRAINING_V11_PREFLIGHT.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "real_opcode_joint_gradients"}))


if __name__ == "__main__":
    run()
