"""Offline receipt/cache tests; fabricated fixtures are never native proof."""
import copy
import json
import unittest

import torch

from .production_support_receipt_v1 import (
    attach_support, build_receipt, digest, restore_receipt,
)
from ..learner.production_legality_candidate_v1.policy import ProductionPolicyCandidate


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.snapshot = dict(schema="owned_production_availability_v1", query_source_sha256="a" * 64,
                             owner=1003, token="offline-fixture", completed_tick=10,
                             resources=dict(manpower=310, munition=0, fuel=90),
                             population=dict(used=85, cap=100), items=[dict(
                                 producer_id=42, blueprint="tank", producer_owned=True,
                                 producer_complete=True, menu_item_available=True,
                                 requirements_met=True, queue_has_capacity=True,
                                 modified_cost=dict(manpower=310, munition=0, fuel=90),
                                 cost_source="Player_GetSquadBPCost", population_cost=10)])
        self.bindings = dict(callback_sha256=None, query_source_sha256="a" * 64,
                             owner=1003, token="offline-fixture", completed_tick=10,
                             action_tick=11, keys=[("entity", 42), ("entity", 43), ("squad", 5)],
                             vocabulary=["infantry", "tank", "other"], tokens=4)

    def staged(self, snapshot=None, bindings=None):
        raw = json.dumps(snapshot or self.snapshot, allow_nan=False).encode()
        binding = dict(self.bindings if bindings is None else bindings)
        binding["callback_sha256"] = digest(raw)
        receipt = build_receipt(raw, **binding)
        record = restore_receipt(receipt, raw, receipt_sha256=digest(receipt), **binding)
        return raw, receipt, binding, record

    def test_exact_boolean_persisted_and_padding_false(self):
        _, _, _, record = self.staged()
        self.assertEqual(record["production_support"], [[False, True, False], [False] * 3,
                                                       [False] * 3, [False] * 3])

    def test_each_resource_shortfall_persists_reason_and_zero_support(self):
        for resource in ("manpower", "munition", "fuel"):
            value = copy.deepcopy(self.snapshot)
            value["items"][0]["modified_cost"][resource] = value["resources"][resource] + 1
            _, _, _, record = self.staged(value)
            self.assertIn(resource + "_insufficient", record["decisions"][0]["reasons"])
            self.assertFalse(any(map(any, record["production_support"])))

    def test_current_resource_callback_cannot_replace_original(self):
        raw, receipt, binding, _ = self.staged()
        changed = copy.deepcopy(self.snapshot); changed["resources"]["manpower"] = 0
        with self.assertRaises(ValueError):
            restore_receipt(receipt, json.dumps(changed).encode(), receipt_sha256=digest(receipt), **binding)

    def test_resigned_mask_tamper_still_rejected_by_recompute(self):
        raw, receipt, binding, record = self.staged()
        record["production_support"][1][0] = True
        changed = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        with self.assertRaises(ValueError):
            restore_receipt(changed, raw, receipt_sha256=digest(changed), **binding)

    def test_external_identity_source_time_and_orders_cannot_be_replaced(self):
        raw, receipt, binding, _ = self.staged()
        for field, value in (("owner", 1001), ("token", "wrong"), ("action_tick", 10),
                             ("completed_tick", 9), ("query_source_sha256", "b" * 64),
                             ("keys", [("entity", 43), ("entity", 42), ("squad", 5)]),
                             ("vocabulary", ["tank", "infantry", "other"])):
            b = dict(binding); b[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                restore_receipt(receipt, raw, receipt_sha256=digest(receipt), **b)

    def test_duplicate_nonfinite_oversize_and_invalid_id_rejected(self):
        for raw in (b'{"owner":1003,"owner":1001}', b'{"owner":NaN}', b" " * 65537):
            b = dict(self.bindings); b["callback_sha256"] = digest(raw)
            with self.assertRaises(ValueError):
                build_receipt(raw, **b)
        for keys in ([('entity', True)], [('entity', 0)], [('entity', 42), ('entity', 42)]):
            b = dict(self.bindings); b["keys"] = keys
            with self.assertRaises(ValueError):
                self.staged(bindings=b)

    def test_missing_conditions_stay_unknown_and_nominal_cost_forbidden(self):
        for field in ("menu_item_available", "requirements_met", "queue_has_capacity"):
            value = copy.deepcopy(self.snapshot); del value['items'][0][field]
            _, _, _, record = self.staged(value)
            self.assertFalse(any(map(any, record["production_support"])))
        value = copy.deepcopy(self.snapshot); value['items'][0]['cost_source'] = 'nominal_RGD'
        _, _, _, record = self.staged(value)
        self.assertFalse(any(map(any, record["production_support"])))

    def test_staged_receipt_live_and_cached_cpu_probabilities_exact(self):
        raw, receipt, binding, live = self.staged()
        restored = restore_receipt(receipt, raw, receipt_sha256=digest(receipt), **binding)
        batch = dict(features=torch.zeros(1, 4, 24), blueprints=torch.zeros(1, 4, dtype=torch.long),
                     scalar=torch.zeros(1, 16), present=torch.tensor([[True, True, True, False]]),
                     actor_types=torch.tensor([[1, 1, 2, 0]]),
                     construction_actor=torch.zeros(1, 4, dtype=torch.bool),
                     reserved_actor=torch.zeros(1, 4, dtype=torch.bool),
                     retreat_actor=torch.zeros(1, 4, dtype=torch.bool))
        model = ProductionPolicyCandidate(tokens=4, width=12, heads=3,
                                          blueprint_buckets=32, production_count=3).eval()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        with torch.inference_mode():
            output = model.sample(attach_support(batch, [live]), generator=torch.Generator().manual_seed(17))
            action = dict(opcode_index=torch.tensor([output['sampled_opcode_index']]),
                          actor=torch.tensor([output['sampled_actor']]))
            cache = model.evaluate_actions(attach_support(batch, [restored]), action)
        self.assertEqual(float(output['log_probability']), float(cache['log_probability'][0]))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))
        self.assertNotIn('production_support', batch)

    def test_cache_batch_boolean_and_vocabulary_bound(self):
        _, _, _, record = self.staged()
        batch = dict(present=torch.zeros(2, 4, dtype=torch.bool))
        second = copy.deepcopy(record); second['vocabulary'].reverse()
        with self.assertRaises(ValueError): attach_support(batch, [record, second])
        second = copy.deepcopy(record); second['production_support'][0][0] = 1
        with self.assertRaises(ValueError): attach_support(batch, [record, second])


if __name__ == '__main__':
    unittest.main()
