"""Pure in-memory layout and provenance tests. No game files or account access."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import history_presets as history
else:
    import history_presets as history


class HistoricalPresetsTests(unittest.TestCase):
    def setUp(self):
        self.items = [dict(id=f"test-{n}", locationID=0, **{"itemDefinition.id": n})
                      for n in range(1, 4)]
        self.reg = b'{"pid": 42, "create_time": 1}'
        self.life = dict(session=json.loads(self.reg), started=1700000000)
        rows = []
        for i in reversed(range(5)):
            slots = []
            for slot in reversed(range(15)):
                present = i == 1 and 2 <= slot <= 4
                slots.append(dict(slot=slot, kind_raw=int(present), item_type_raw=2*int(present),
                                  value_raw=f"test-{slot-1}" if present else None))
            rows.append(dict(key_raw=[0, i], active_key_match=i == 1, identifiers_raw=slots))
        self.cache = dict(map_header_stable=True, active_loadout_key_raw=[0, 1],
                          cached_loadout_count=5, cached_loadouts=rows)
        inv = [dict(instance_value=i["id"], definition=dict(registry_key_i64=i["itemDefinition.id"]),
                    session_filter_fields_raw=dict(category_i32=0)) for i in self.items]
        self.doc = dict(registration_sha256=sha256(self.reg).hexdigest(), pid=42, create_time=1,
                        inventory_managers=[self.cache, dict(server_items=inv, server_item_count=3,
                                                             server_item_vector_stable=True)])

    def inspect(self):
        pre = Path("case/PRE_MATCH_FRONTEND.json")
        raw = {pre.name: json.dumps(self.doc).encode(),
               "PRE_MATCH_FRONTEND_REGISTRATION.json": self.reg,
               "NATIVE_LIFECYCLE.json": json.dumps(self.life).encode()}
        with patch.object(Path, "glob", lambda _, pattern: [pre] if pattern == "*/" + pre.name else []), \
             patch.object(Path, "read_bytes", lambda p: raw[p.name]), \
             patch.object(Path, "stat", return_value=SimpleNamespace(st_mtime=1700000001)):
            return history.matching_presets(self.items)

    def test_slot_numbers_override_iteration_order_and_registration_only_is_labeled(self):
        result = self.inspect()
        latest = result["latest"]
        self.assertFalse(result["current_verified"])
        self.assertFalse(latest["manifest_verified"])
        self.assertIsNone(result["latest_manifest_verified"])
        self.assertEqual(latest["by_faction"]["soviet"], [1, 2, 3])
        self.assertEqual(latest["by_faction"]["german"], [None] * 3)
        self.assertNotIn("test-", json.dumps(result))
        self.life["pre_match_frontend"] = dict(snapshot_sha256=latest["sha256"])
        self.assertTrue(self.inspect()["latest_manifest_verified"]["manifest_verified"])

    def test_reject_changed_manifest_or_registration(self):
        self.life["pre_match_frontend"] = dict(snapshot_sha256="mismatch")
        self.assertIsNone(self.inspect()["latest"])
        del self.life["pre_match_frontend"]
        self.doc["registration_sha256"] = "mismatch"
        self.assertEqual(self.inspect()["excluded"], {"unverified": 1})

    def test_full_instance_and_definition_match_required_locations_independent(self):
        self.items[0]["locationID"] = 3
        self.assertFalse(self.inspect()["latest"]["locations_match"])
        self.items[0]["id"] = "test-other"
        self.assertEqual(self.inspect()["excluded"], {"different_inventory": 1})
        self.items[0].update(id="test-1", **{"itemDefinition.id": 99})
        self.assertIsNone(self.inspect()["latest"])

    def test_reject_inconsistent_or_ambiguous_slot_map(self):
        original = deepcopy(self.cache)
        self.cache["map_header_stable"] = False
        self.assertIsNone(self.inspect()["latest"])
        self.cache.update(original)
        self.cache["cached_loadouts"][0]["identifiers_raw"][0]["slot"] = 2
        self.assertIsNone(self.inspect()["latest"])
