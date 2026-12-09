"""Measured bounded-device comparison on actual retained training frames."""
import json
import time
from pathlib import Path
import torch
from .compact import W, sha, write_json
from .train import Data
from .information_training_io_v2 import Inputs
from .information_selector_v7 import InformationSelector
from .policy_information_v4 import EncoderContract, CombatPolicy, Vocabulary, encode_inputs
from .query_curriculum_v5 import trajectory
from .frame_loss_cache import FrameLossCache
from .train_information_v4 import exposed_label


def run():
    torch.set_num_threads(2)
    root = W / "combat_rebuild/information_run_009"
    cp = json.loads((root / "LATEST_CHECKPOINT.json").read_bytes())
    assert sha(cp["path"]) == cp["sha256"]
    state = torch.load(cp["path"], map_location="cpu", weights_only=False)
    manifest = json.loads((root / "MANIFEST.json").read_bytes())
    contract = EncoderContract()
    contract.fields = Vocabulary(state["fields"])
    contract.categories = Vocabulary(state["categories"])
    data = Data([g["compact"] for g in manifest["games"]], contract)
    inputs = Inputs(data, "cpu")
    rows = [r for r in data.labels if r["game"] not in manifest["holdout_games"]]
    examples = [rows[i] for i in (0, len(rows)//2, len(rows)-1)]
    observations = [(r, trajectory(r, inputs.frame(r), contract.catalogue)[-1][0]) for r in examples]
    result = dict(checkpoint=cp, training_data_only=True, timed_frame_count=3,
                  cuda_allocator_fraction=.15, no_optimizer_or_weights_changed=True)
    for device in ("cpu", "cuda"):
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(.15)
        selector = InformationSelector(state["symbols"], state["blueprints"]).to(device)
        model = CombatPolicy(contract, state["width"]).to(device)
        selector.load_state_dict(state["information"])
        model.load_state_dict(state["combat"])
        measurements = []
        for row, observation in observations:
            times = []
            for repeat in range(3):
                model.zero_grad(set_to_none=True)
                selector.zero_grad(set_to_none=True)
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                x, px = encode_inputs(contract, selector, observation, data.terrain[row["game"]], device)
                assert exposed_label(contract, x, row["decision"])
                cache = FrameLossCache(model, x, px)
                loss, terms = cache.loss(row["decision"])
                assert torch.isfinite(loss)
                loss.backward()
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter()-start)
            measurements.append(dict(game=row["game"], index=row["index"], opcode=row["decision"]["opcode"],
                                     loss=float(loss.detach()), seconds=times))
        result[device] = dict(frames=measurements,
                              warmed_seconds=sum(sum(m["seconds"][1:])/2 for m in measurements))
        if device == "cuda":
            result[device]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            result[device]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        del selector, model
    result["warmed_speed_ratio"] = result["cpu"]["warmed_seconds"]/result["cuda"]["warmed_seconds"]
    result["maximum_loss_difference"] = max(abs(a["loss"]-b["loss"]) for a, b in
                                             zip(result["cpu"]["frames"], result["cuda"]["frames"]))
    assert result["maximum_loss_difference"] < .01
    write_json(W / "combat_rebuild/DEVICE_BENCHMARK_20261020.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run()
