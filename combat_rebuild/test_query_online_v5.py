import json
import unittest
from copy import deepcopy
from .query_online_v5 import current_menu_proof, QueryCapture, PreviousCapture
from .query_input_v3 import QuerySession, Request
from .test_query_menu_memory_v3 import RUN
from unittest.mock import patch


class CurrentMenuAcquisition(unittest.TestCase):
    def fixture(self):
        with (RUN / "MODEL_INFORMATION_QUERIES.jsonl").open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        response = next(r for r in rows if r["kind"] == "technology" and r["menus"])
        target = response["target"]
        frame = dict(completed_tick=response["completed_tick"], facts=deepcopy(response["facts"]),
                     bindings=dict(menus=deepcopy(response["menus"]),
                       candidates=[dict(subject=target, known_relation="own")]))
        return frame, Request("technology", target)

    def test_real_menu_identity_and_current_status(self):
        frame, request = self.fixture()
        self.assertIsNotNone(current_menu_proof(frame, request))
        self.assertIsNone(current_menu_proof(frame, Request("technology", "squad:9999")))
        old = deepcopy(frame)
        for f in old["facts"]:
            f["knowledge"] = "last_seen"
        self.assertIsNone(current_menu_proof(old, request))
        wrong = deepcopy(frame)
        for m in wrong["bindings"]["menus"]:
            m["actor_subject"] = "squad:9999"
        self.assertIsNone(current_menu_proof(wrong, request))
        unbound = deepcopy(frame)
        for m in unbound["bindings"]["menus"]:
            m["callback_sha256"] = []
        self.assertIsNone(current_menu_proof(unbound, request))

    def test_panel_reuse_never_reselects_but_other_target_does(self):
        frame, request = self.fixture()
        capture = QueryCapture.__new__(QueryCapture)
        class Session:
            def requests(self): return [request]
            def answer(self, r, **kwargs):
                return dict(completed_tick=self.frame["completed_tick"], facts=self.frame["facts"])
            def observation(self): return "disclosed_after_request"
        capture.queries = Session(); capture.queries.frame = frame
        capture.record = lambda *args: None
        with patch.object(PreviousCapture, "request_information", side_effect=AssertionError("extra selection")):
            obs, result = capture.request_information(request)
            self.assertFalse(result["selection_dispatched"])
            self.assertEqual(result["facts"], frame["facts"])
        with patch.object(PreviousCapture, "request_information", return_value=("normal", "readback")) as original:
            other = Request("technology", "squad:9999")
            self.assertEqual(capture.request_information(other), ("normal", "readback"))
            original.assert_called_once_with(other)


if __name__ == "__main__":
    unittest.main()
