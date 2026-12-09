import json
import unittest
from pathlib import Path
from unittest.mock import patch
from .query_online_v3 import QueryCapture, PreviousCapture
from .query_input_v2 import QuerySession, Request
from .information_training_io_v2 import Inputs
from .policy_information_v4 import EncoderContract, Vocabulary
from .train import Data
from .compact import W
import torch


class UnitSheetAcquisition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = W / "combat_rebuild/information_run_007"
        manifest = json.loads((root / "MANIFEST.json").read_bytes())
        state = torch.load(root / "checkpoint.pt", map_location="cpu", weights_only=False)
        contract = EncoderContract()
        contract.fields = Vocabulary(state["fields"])
        contract.categories = Vocabulary(state["categories"])
        data = Data([g["compact"] for g in manifest["games"]], contract)
        row = data.labels[0]
        cls.frame = Inputs(data, "cpu").frame(row)
        cls.game = row["game"]
        cls.catalogue = contract.catalogue

    def capture(self):
        capture = QueryCapture.__new__(QueryCapture)
        capture.queries = QuerySession(self.catalogue, mode="live_normal_player_query")
        capture.queries.advance(self.frame, episode=self.game)
        capture.records = []
        capture.record = lambda path, row: capture.records.append((path, row))
        def forbidden(*args, **kwargs):
            raise AssertionError("unit sheet must not select, poll or refresh hidden data")
        capture.dispatch_selection = forbidden
        capture.bracket = forbidden
        capture.drain = forbidden
        return capture

    def test_actual_admitted_sheet_equal_without_selection(self):
        actual = self.capture()
        reference = self.capture()
        request = next(r for r in actual.queries.requests() if r.kind == "unit_details")
        before = actual.queries.observation()
        self.assertFalse(any(f["domain"] == "unit_health" for f in before["facts"]))
        expected = reference.queries.answer(request)
        obs, response = actual.request_information(request)
        for field in ("facts", "options", "public", "completed_tick", "content_sha256", "status"):
            self.assertEqual(response[field], expected[field])
        self.assertFalse(response["selection_dispatched"])
        self.assertEqual(obs["completed_tick"], before["completed_tick"])
        self.assertEqual(actual.queries.used, 1)
        self.assertEqual(len(actual.records), 1)
        with self.assertRaises(ValueError):
            actual.request_information(Request("unit_details", "squad:999999999"))

    def test_menu_queries_retain_normal_readback(self):
        capture = self.capture()
        request = next(r for r in capture.queries.requests() if r.kind == "skills")
        with patch.object(PreviousCapture, "request_information", return_value=("normal", "readback")) as normal:
            self.assertEqual(capture.request_information(request), ("normal", "readback"))
            normal.assert_called_once_with(request)


if __name__ == "__main__":
    unittest.main()
