"""Read historical frontend observations only. Never stage inventory or authorize a slot."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path("F:/Programs/Promoter_Game_training/coh2training/"
            "fresh_start_20261006_trial/human_input_v68/diagnostics")
SNAPSHOTS = ("PRE_MATCH_FRONTEND.json", "POST_BOOTSTRAP_FRONTEND.json")
# All five keys were joined to commander definitions from the local blueprints.
# Support only the layout actually observed. Do not guess new preset dimensions.
FACTIONS = ("german", "soviet", "west_german", "aef", "british")


def _read_slots(cache, inventory):
    rows = cache["cached_loadouts"]
    if (not cache["map_header_stable"] or len(rows) != cache["cached_loadout_count"]
            or len(rows) != len(FACTIONS)):
        raise ValueError("unexpected loadout map")
    active = cache["active_loadout_key_raw"]
    keys = {(0, i): faction for i, faction in enumerate(FACTIONS)}
    if tuple(active) not in keys:
        raise ValueError("unknown active key")
    result = {}
    for row in rows:
        faction = keys.pop(tuple(row["key_raw"]))
        if row["active_key_match"] != (row["key_raw"] == active):
            raise ValueError("inconsistent active key")
        identifiers = row["identifiers_raw"]
        slots = {x["slot"]: x for x in identifiers}
        if len(slots) != len(identifiers) or set(slots) != set(range(15)):
            raise ValueError("unexpected frontend slot map")
        values = []
        for slot in (2, 3, 4):
            item = slots[slot]
            kind = item["kind_raw"], item["item_type_raw"]
            if kind == (0, 0):
                values.append(None)
            elif kind == (1, 2):
                values.append(inventory[item["value_raw"]][0])
            else:
                raise ValueError("unexpected slot type")
        result[faction] = values
    return {f: result[f] for f in FACTIONS}


def _observation(path, current):
    raw = path.read_bytes()
    doc = json.loads(raw)
    managers = doc["inventory_managers"]
    inv, = [m for m in managers if "server_items" in m]
    cache, = [m for m in managers if "cached_loadouts" in m]
    items = {x["instance_value"]: (x["definition"]["registry_key_i64"],
                                   x["session_filter_fields_raw"]["category_i32"])
             for x in inv["server_items"]}
    if (not inv["server_item_vector_stable"] or len(items) != inv["server_item_count"]
            or len(items) != len(inv["server_items"])):
        raise ValueError("unstable or ambiguous inventory")
    if (items.keys() != current.keys() or
            any(items[key][0] != current[key][0] for key in items)):
        return None
    life = json.loads(path.with_name("NATIVE_LIFECYCLE.json").read_bytes())
    reg_raw = path.with_name(path.stem + "_REGISTRATION.json").read_bytes()
    reg = json.loads(reg_raw)
    # Legacy post-bootstrap readers could shadow their top-level pid with a
    # game player ID. Join via the hashed registration and creation time.
    if (sha256(reg_raw).hexdigest() != doc["registration_sha256"]
            or reg["pid"] != life["session"]["pid"]
            or reg["create_time"] != life["session"]["create_time"]
            or abs(doc["create_time"] - reg["create_time"]) > .0001):
        raise ValueError("registration mismatch")
    digest = sha256(raw).hexdigest()
    manifest = life.get(path.stem.lower())
    if manifest is not None and manifest["snapshot_sha256"] != digest:
        raise ValueError("snapshot hash mismatch")
    if manifest is None and (path.name != SNAPSHOTS[0] or doc["pid"] != reg["pid"]):
        raise ValueError("unbound observation")
    def local_time(stamp):
        return datetime.fromtimestamp(stamp).astimezone().isoformat(timespec="seconds")
    # Omit file paths containing potential account identifiers, instance keys,
    # runtime identifiers, registration data and raw manager fields.
    return dict(started=local_time(life["started"]), modified=local_time(path.stat().st_mtime),
                source=path.name, sha256=digest, manifest_verified=manifest is not None,
                active_key=cache["active_loadout_key_raw"], by_faction=_read_slots(cache, items),
                locations_match=items == current, inventory_count=len(items))


def matching_presets(items):
    """Match every instance and definition, reporting location agreement separately.

    Input is a verified current DAT itemInstances list. A history match can never
    establish current ownership, current online slots or what a new match received.
    """
    current = {i["id"]: (i["itemDefinition.id"], i["locationID"]) for i in items}
    if len(current) != len(items) or not current:
        raise ValueError("empty or ambiguous DAT inventory")
    rows, excluded = [], Counter()
    for depth in (1, 2, 3):
        for name in SNAPSHOTS:
            for path in sorted(ROOT.glob("*/" * depth + name)):
                try:
                    row = _observation(path, current)
                except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError):
                    excluded["unverified"] += 1
                    continue
                if row is None:
                    excluded["different_inventory"] += 1
                else:
                    rows.append(row)
    rows.sort(key=lambda r: (r["started"], r["source"] == SNAPSHOTS[1]))
    variants = {}
    for row in rows:
        key = tuple(tuple(v) for v in row["by_faction"].values())
        group = variants.setdefault(key, dict(by_faction=row["by_faction"], first=row["started"],
                                             pre=0, post=0, manifest_verified=0, locations_match=0))
        group["last"] = row["started"]
        group["pre" if row["source"] == SNAPSHOTS[0] else "post"] += 1
        group["manifest_verified"] += row["manifest_verified"]
        group["locations_match"] += row["locations_match"]
    scanned = len(rows) + sum(excluded.values())
    return dict(status="historical_only" if rows else "no_match" if scanned else "unavailable",
                current_verified=False, scanned=scanned, matched=len(rows), excluded=dict(excluded),
                latest=rows[-1] if rows else None, variants=list(variants.values()),
                latest_manifest_verified=next((r for r in reversed(rows) if r["manifest_verified"]), None),
                scope="diagnostics depth 1..3, PRE and POST counted separately, frontend slots 2/3/4",
                evidence="Full instance and definition match. Registration hash and session checked. "
                         "manifest_verified denotes lifecycle snapshot digest agreement only.")
