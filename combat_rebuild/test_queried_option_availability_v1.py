import gzip
import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import torch
from .catalogue import ArmyCatalogue
from .queried_option_availability_v1 import current_option_states
from .learning_query_v4 import argument_mask, actor_mask

ROOT = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/"
            "human_input_v68/diagnostics/combat_rebuild_20261016/information_live_diagnostic_005")


class CurrentMenuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = ArmyCatalogue()
        cls.actual = json.loads(gzip.decompress((ROOT/"inputs/000005.json.gz").read_bytes()))
        cls.key = ("squad:50001", "upgrade", "upgrade:385")

    def test_actual_menu_blocks_unaffordable_upgrade_only(self):
        states = current_option_states(self.actual, self.catalogue)
        self.assertFalse(states[self.key]["available"])
        symbols = sorted(self.catalogue.symbols)
        x = dict(subjects=["squad:50001"], query_options=self.actual["query_options"],
                 _current_option_states=states, kind=torch.tensor([2]), own=torch.tensor([True]),
                 public_actor_options={45: torch.tensor([True])})
        mask = argument_mask(SimpleNamespace(symbols=symbols), x, 45, 0)
        self.assertFalse(mask[symbols.index("upgrade:385")])
        self.assertFalse(mask[symbols.index("upgrade:387")])
        self.assertFalse(actor_mask(x, 45)[0])
        self.assertTrue(actor_mask(x, 38)[0])
        x["_current_option_states"] = {}
        self.assertTrue(argument_mask(SimpleNamespace(symbols=symbols), x, 45, 0)[symbols.index("upgrade:385")])
        self.assertTrue(actor_mask(x, 45)[0])

    def test_old_or_foreign_or_missing_proof_does_not_exclude(self):
        for case in ("old", "foreign", "missing_menu", "wrong_tick", "wrong_sha"):
            with self.subTest(case=case):
                o = deepcopy(self.actual)
                if case == "missing_menu":
                    o["bindings"]["menus"] = []
                if case == "foreign":
                    for c in o["bindings"]["candidates"]:
                        c["known_relation"] = "visible_foreign"
                for f in o["facts"]:
                    if "query_ui_actor_binding" not in f:
                        continue
                    if case == "old":
                        f["knowledge"] = "last_seen"; f["query_age_ticks"] = 1
                    if case == "wrong_tick":
                        f["query_ui_actor_binding"]["acquisition_tick"] -= 1
                    if case == "wrong_sha":
                        f["query_ui_actor_binding"]["frame_sha256"] = "unproved"
                self.assertNotIn(self.key, current_option_states(o, self.catalogue))

    def test_conflicting_value_stays_unknown(self):
        o = deepcopy(self.actual)
        f = next(f for f in o["facts"] if f["field"] == "available"
                 and f["knowledge"] == "current"
                 and f.get("query_ui_actor_binding", {}).get("acquisition_tick") == o["completed_tick"]
                 and f.get("query_ui_original_subject", "").endswith("upgradeCardIssuables:0"))
        duplicate = deepcopy(f); duplicate["value"] = True; o["facts"].append(duplicate)
        self.assertNotIn(self.key, current_option_states(o, self.catalogue))

    def test_duplicate_authored_icon_is_not_identity(self):
        c = deepcopy(self.catalogue)
        a, b = [c.data["entries"][c.symbols[s]] for s in ("upgrade:385", "upgrade:387")]
        b["authored_rules"]["upgrade_bag"]["ui_info"]["icon_name"] = a["authored_rules"]["upgrade_bag"]["ui_info"]["icon_name"]
        self.assertNotIn(self.key, current_option_states(self.actual, c))

    def test_queried_options_and_actual_icon_required(self):
        o = deepcopy(self.actual); o["query_options"] = {}
        self.assertNotIn(self.key, current_option_states(o, self.catalogue))
        o = deepcopy(self.actual)
        for f in o["facts"]:
            if f["field"] == "icon":
                f["value"] = "unknown_icon"
        self.assertNotIn(self.key, current_option_states(o, self.catalogue))


if __name__ == "__main__":
    unittest.main()
