import json
import unittest
from copy import deepcopy
from pathlib import Path
from .actions_public_capture_v2 import bind, capture_context
from .actions import bind as old_bind
from .catalogue import ArmyCatalogue
from .construction_costs_v2 import extension

ROOT = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/"
            "human_input_v68/diagnostics/combat_rebuild_20261016/information_live_diagnostic_004")


class ActualPublicTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roles = json.loads((ROOT / "RESULT.json").read_bytes())["roles"]
        with (ROOT / "CALLBACKS_V90.jsonl").open() as stream:
            cls.rows = [json.loads(line)["row"] for line in stream]
        with (ROOT / "MODEL_ACTIONS.jsonl").open() as stream:
            cls.event = next(row for row in map(json.loads, stream)
                             if row.get("kind") == "binding_rejected"
                             and row.get("prediction", {}).get("opcode") == 42)
        cls.row = next(r for r in cls.rows
                       if r["sample_completed_world_ticks"] == cls.event["completed_tick"])
        cls.catalogue = ArmyCatalogue()

    def test_real_rejected_public_capture_and_route_scope(self):
        decision = self.event["prediction"]
        with self.assertRaises(ValueError):
            old_bind(decision, self.row, self.roles, self.catalogue.symbols)
        action, context, transport = bind(decision, self.row, self.roles, self.catalogue.symbols)
        self.assertEqual(transport["transport"], "FULL_CAPTURE")
        self.assertEqual(action.target_id, 11168)
        self.assertEqual(action.actor_id, decision["actor_id"])
        self.assertIn(11168, context.visible_entities)
        for op in (43, 49):
            with self.assertRaises(ValueError):
                bind(dict(decision, opcode=op), self.row, self.roles, self.catalogue.symbols)

    def test_unknown_or_wrong_owner_is_not_public_point(self):
        with self.assertRaises(ValueError):
            capture_context(self.row, self.roles, self.catalogue.symbols, 999999999)
        row = deepcopy(self.row)
        row["own_auxiliary"]["player_information"]["domains"]["player_view_v23"]["observer_player_id"] = 1001
        with self.assertRaises(ValueError):
            capture_context(row, self.roles, self.catalogue.symbols, 11168)

    def test_all_real_build_options_have_exact_costs(self):
        text, receipt = extension(self.catalogue)
        self.assertEqual(len(receipt["entries"]), 20)
        actual = {r["symbol"]: r for r in receipt["entries"]}
        self.assertEqual(actual["ebps:2096"]["shortname"], "light_anti_vehicle_mines")
        self.assertEqual(actual["ebps:2096"]["cost"]["munition"], 10)
        self.assertEqual(actual["ebps:1610"]["cost"]["fuel"], 10)
        self.assertIn('["light_anti_vehicle_mines"] = {0,0,10}', text)
        self.assertIn("return CombatCostPrevious(blueprint)", text)
        self.assertNotIn("Player_AddResource", text)


if __name__ == "__main__":
    unittest.main()
