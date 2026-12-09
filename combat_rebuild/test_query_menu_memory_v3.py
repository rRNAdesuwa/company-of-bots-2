import json
import unittest
from copy import deepcopy
from pathlib import Path
from .query_input_v3 import bind_response_to_original_actor, QuerySession, Request


RUN = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/"
           "human_input_v68/diagnostics/combat_rebuild_20261016/information_live_diagnostic_003")


class MenuMemoryIdentity(unittest.TestCase):
    def test_all_actual_responses_keep_original_actor(self):
        with (RUN / "MODEL_INFORMATION_QUERIES.jsonl").open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        examined = 0
        for row in rows:
            bound = bind_response_to_original_actor(row)
            self.assertEqual(row["completed_tick"], bound["completed_tick"])
            self.assertEqual(row["options"], bound["options"])
            self.assertEqual(row["public"], bound["public"])
            for before, after in zip(row["facts"], bound["facts"]):
                self.assertEqual(before["value"], after["value"])
                self.assertEqual(before["knowledge"], after["knowledge"])
                if "query_ui_actor_binding" in after:
                    examined += 1
                    self.assertEqual(before["subject"], after["query_ui_original_subject"])
                    self.assertEqual(after["subject"], after["query_ui_actor_binding"]["actor_subject"])
                    self.assertEqual(row["completed_tick"], after["query_ui_actor_binding"]["acquisition_tick"])
            self.assertEqual(bound, bind_response_to_original_actor(bound))
        self.assertGreater(examined, 1000)

    def test_historical_menu_cannot_attach_to_new_selection(self):
        first = dict(subject="ui_command:same_node:selection.upgradeCardIssuables:0",
                     domain="abilities_upgrades", field="available", value=False,
                     knowledge="current", age_seconds=0.)
        def response(actor, tick):
            return dict(kind="technology", target=actor, completed_tick=tick, status="answered", facts=[deepcopy(first)],
                        options={}, public={}, menus=[dict(node="same_node", route="selection.upgradeCardIssuables",
                        actor_subject=actor, callback_sha256=["before", "after"], frame_sha256="frame")])
        a = bind_response_to_original_actor(response("entity:1", 10))
        b = bind_response_to_original_actor(response("squad:2", 20))
        same_actor_later = bind_response_to_original_actor(response("entity:1", 30))
        self.assertEqual(a["content_sha256"], same_actor_later["content_sha256"])
        session = QuerySession.__new__(QuerySession)
        # Exercise real observation assembly across reused menu nodes.
        session.memory = {("technology", "entity:1"): a, ("technology", "squad:2"): b}
        session.used = 2
        session.max_queries = 3
        session.max_memory_responses = 8
        session.evicted_responses = 0
        session.mode = "test"
        session.sightings = {}
        session.frame = dict(completed_tick=20, facts=[], bindings=dict(
            candidates=[dict(subject=s, kind=k, runtime_id=i, known_relation="own", position=[0, 0],
                             blueprint="test") for s,k,i in [("entity:1","entity",1),("squad:2","squad",2)]],
            static_blueprints={}, menus=[]))
        observation = session.observation()
        old = next(f for f in observation["facts"] if f.get("query_ui_actor_binding", {}).get("acquisition_tick") == 10)
        self.assertEqual(old["subject"], "entity:1")
        self.assertEqual(old["knowledge"], "last_seen")
        self.assertEqual(old["query_age_ticks"], 10)
        self.assertEqual(observation["bindings"]["menus"][0]["actor_subject"], "squad:2")
        from .policy_information_v4 import EncoderContract
        from .policy import flatten_facts
        encoded = EncoderContract().encode(observation, {"features": [[0.] * 24]})
        flattened = list(flatten_facts(observation["facts"]))
        for i, fact in enumerate(flattened):
            proof = fact.get("query_ui_actor_binding")
            if proof:
                expected = 0 if proof["acquisition_tick"] == 10 else 1
                self.assertEqual(int(encoded["assignment"][i]), expected)

    def test_conflicting_identity_rejected(self):
        response = dict(completed_tick=1, facts=[], options={}, public={},
            menus=[dict(node="same", route="menu", actor_subject=x) for x in ("squad:1", "squad:2")])
        with self.assertRaises(ValueError):
            bind_response_to_original_actor(response)


if __name__ == "__main__":
    unittest.main()
