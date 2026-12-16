"""Read our own disposable session using the project's exact-build read-only observer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

GYM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GYM))
import reverse_smoke
from history_presets import _read_slots
import preflight

READER = GYM.parent/"fresh_start_20261006_trial/ops/read_frontend_inventory_v11.py"


def saved_copy(user):
    """One unchanged, manifest-verified active user file in the throwaway directory only."""
    account, root = preflight.active_account()
    filename = account+"item-coh2-coh2.dat"
    raw = preflight.snapshot(preflight.documents()/filename)[0]
    if raw != preflight.snapshot(user/filename)[0]:
        raise ValueError("Stage and inventory differ")
    items,_ = preflight.inventory(raw,account)
    data,meta = preflight.remote_snapshot(root)
    saved = preflight.join_slots(preflight.loadout_log.decode(data),items,preflight.catalog())
    if any(s["state"] not in ("empty","matched") for row in saved["by_faction"].values() for s in row):
        raise ValueError("Unresolved item")
    if (account,root)!=preflight.active_account() or data!=preflight.remote_snapshot(root)[0]:
        raise ValueError("Profile changed")
    target = user/"loading.log"
    with target.open("xb") as out:
        out.write(data)
    if target.read_bytes()!=data:
        raise ValueError("Copy mismatch")
    print("unchanged private preferences", meta["sha256"],flush=True)


def summarize(doc):
    managers = doc["inventory_managers"]
    inv, = [m for m in managers if "server_items" in m]
    cache, = [m for m in managers if "cached_loadouts" in m]
    items = {i["instance_value"]: (i["definition"]["registry_key_i64"],
                                   i["session_filter_fields_raw"]["category_i32"])
             for i in inv["server_items"]}
    if not inv["server_item_vector_stable"] or len(items) != inv["server_item_count"]:
        raise ValueError("Unstable inventory")
    result = dict(inventory_count=len(items), active_key=cache["active_loadout_key_raw"],
                  at_location3=[d for d,loc in items.values() if loc==3],
                  frontend_keys=[r["key_raw"] for r in cache["cached_loadouts"]])
    try:
        result["frontend"] = _read_slots(cache, items)
    except (KeyError, ValueError):
        result["frontend"] = "unresolved"
    local = inv["session_inventory_map"]
    result["local_session"] = []
    for row in local["players"]:
        if "local_participant_2c0" not in row["matches_identity_labels"]:
            continue
        if not (local["map_stable"] and local["head_stable"] and row["node_stable"] and row["vector_stable"]):
            raise ValueError("Unstable session inventory")
        data = {v["instance_value"]:v["definition_key_i64"] for v in row["items"]}
        result["local_session"].append(dict(count=len(data),matched_location3=[
            d for k,(d,loc) in items.items() if loc==3 and data.get(k)==d],
            matched_frontend_slots=[items[v["value_raw"]][0] for r in cache["cached_loadouts"]
                if r["active_key_match"] for v in r["identifiers_raw"]
                if v["slot"] in (2,3,4) and v["value_raw"] in items
                and data.get(v["value_raw"])==items[v["value_raw"]][0]]))
    setup = doc["session_setup_frontend"]
    if not (setup["global_stable"] and setup["setup_header_stable"]):
        raise ValueError("Unstable SessionSetup")
    result["setup_types"] = {r["player_id"]:[[s["kind"],s["item_type"]]
                              for s in r["commander_wrapper_header_raw"]] for r in setup["players"]}
    return result


def observe(session, cfg, stage, folder):
    if hashlib.sha256(READER.read_bytes()).hexdigest() != "f950492e4933b76f0a53a52b56791f80b16f3c4c40c3d6574f3f5bd062365571":
        raise ValueError("Unexpected diagnostic reader")
    exe = str(stage/"engine/Coh2Battle.exe")
    registration = dict(pid=session.pid, create_time=session.create_time,
                        exe=exe, command=[exe,*cfg.arguments])
    # Raw reader output stays inside the short-lived stage. Persist no account or item instances.
    with tempfile.TemporaryDirectory(dir=stage) as scratch:
        path = Path(scratch)/"registration.json"
        path.write_text(json.dumps(registration), encoding="utf8")
        out = path.with_name("observation.json")
        subprocess.run([sys.executable, "-B", str(READER), "--read-only", "--registration", str(path),
                        "--registration-sha256", hashlib.sha256(path.read_bytes()).hexdigest(),
                        "--output", str(out)], check=True, stdout=subprocess.DEVNULL, timeout=15)
        result = summarize(json.loads(out.read_bytes()))
    status = (stage/"user/__promoter_session_observer.txt").read_text("utf8")
    result.update(pid=session.pid, roster=status.split("|")[13], loading_in_stage=(stage/"user/loading.log").exists())
    (folder/"handoff.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("faction", choices=["soviet","german"])
    p.add_argument("--saved-copy",action="store_true")
    args = p.parse_args()
    reverse_smoke.run(args.output, faction=args.faction, observe=observe,
                      prepare_profile=saved_copy if args.saved_copy else None)
