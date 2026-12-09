"""Cold, autonomous decisions on every retained development skill frame.

The expected action is used only for scoring, never for query or action choice.
No game, command execution, optimizer step or expert query is involved.
"""
import argparse
import json
import math
from collections import defaultdict, Counter
from pathlib import Path
import torch
from .compact import sha, write_json
from .train import Data
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector
from .policy_information_v5 import EncoderContract, CombatPolicy, Vocabulary, encode_inputs
from .query_input_v3 import QuerySession
from .train_information_v4 import acquire
from .learning_query_v4 import predict, argument_mask
from .learning_query_v2 import pointer_index
from .actions import DECODER


def run(root):
    torch.set_num_threads(2)
    root = Path(root)
    result = json.loads((root / "RESULT.json").read_bytes())
    assert result["completed"]
    checkpoint = result["checkpoint"]
    assert checkpoint["reloaded_exact"] and sha(checkpoint["path"]) == checkpoint["sha256"]
    state = torch.load(checkpoint["path"], map_location="cpu", weights_only=False)
    manifest = json.loads((root / "MANIFEST.json").read_bytes())
    contract = EncoderContract()
    contract.fields = Vocabulary(state["fields"])
    contract.categories = Vocabulary(state["categories"])
    data = Data([g["compact"] for g in manifest["games"]], contract)
    inputs = Inputs(data, "cpu")
    selector = InformationSelector(state["symbols"], state["blueprints"])
    selector.load_state_dict(state["information"])
    selector.configure_sampling(temperature=1., seed=20261020)
    combat = CombatPolicy(contract, state["width"])
    combat.load_state_dict(state["combat"])
    selector.eval()
    combat.eval()
    frames = defaultdict(list)
    for row in data.labels:
        if row["game"] in manifest["holdout_games"] and row["decision"]["opcode"] in (13, 48):
            frames[(row["game"], row["index"])].append(row)
    details, scores = [], defaultdict(Counter)
    with torch.no_grad():
        for (game, index), rows in sorted(frames.items()):
            q = QuerySession(contract.catalogue)
            q.advance(inputs.frame(dict(game=game, index=index)), episode=game)
            calls = acquire(selector, q)
            observation = q.observation()
            x, px = encode_inputs(contract, selector, observation, data.terrain[game])
            prediction, trace = predict(combat, x, px, owner=data.readers[game].start["binding"]["observer"])
            outcomes = []
            for row in rows:
                expected = row["decision"]
                symbol = expected["argument_symbol"]
                count = scores[symbol]
                count["examples"] += 1
                actor = pointer_index(x, DECODER.actor_kind_for_opcode(expected["opcode"]), expected["actor_id"])
                mask = argument_mask(contract, x, expected["opcode"], actor)
                disclosed = bool(mask[contract.symbol_index[symbol]])
                count["queried_option_present"] += int(disclosed)
                actor_action = bool(prediction and prediction["opcode"] == expected["opcode"]
                                    and prediction["actor_id"] == expected["actor_id"])
                argument = actor_action and prediction.get("argument_symbol") == symbol
                joint = argument and prediction["target_kind"] == expected["target_kind"]
                if joint and expected["target_kind"] == "position":
                    joint = math.dist(prediction["position"][::2], expected["position"][::2]) <= 12.
                elif joint and expected["target_kind"] in ("entity", "squad"):
                    joint = prediction.get("target_id") == expected.get("target_id")
                count["actor_action_correct"] += int(actor_action)
                count["argument_correct"] += int(argument)
                count["target_correct"] += int(joint)
                outcomes.append(dict(ordinal=row["ordinal"], expected=expected,
                                     queried_option_present=disclosed,
                                     actor_action_correct=actor_action,
                                     argument_correct=argument, target_correct=joint))
            details.append(dict(game=game, index=index,
                                queries=[request.__dict__ for request, _, _ in calls],
                                prediction=prediction, scoring_only=outcomes))
    report = dict(checkpoint=checkpoint, cold_autonomous_query=True,
                  development_holdout_reused=True, frames=len(frames),
                  per_ability=dict(scores), details=details,
                  no_expert_query_or_action_in_inference=True, optimizer_steps=0,
                  game_started=False, combat_ability_proved=False,
                  limitation="Retained demonstration matching only; no actual skill cast or damage is established.",
                  source_sha256=sha(__file__))
    write_json(root / "SKILL_DECISION_AUDIT.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "details"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    run(parser.parse_args().root)
