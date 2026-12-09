"""Isolated source tests; no engine, rollout, training or checkpoint mutation."""
import copy
import unittest
from fresh_start_20261006_trial.evaluation.production_availability_v1 import availability, production_support


class Tests(unittest.TestCase):
    def snapshot(self):
        return dict(owner=1003, token="test", completed_tick=10,
                    resources=dict(manpower=310, munition=0, fuel=90),
                    population=dict(used=85, cap=100), items=[dict(
                        producer_id=42, blueprint="t_34_76_squad_mp", producer_owned=True,
                        producer_complete=True, menu_item_available=True, requirements_met=True,
                        queue_has_capacity=True, modified_cost=dict(manpower=310, munition=0, fuel=90),
                        cost_source="Player_GetSquadBPCost", population_cost=10)])

    def call(self, value):
        return availability(value, owner=1003, token="test", completed_tick=10, action_tick=11)

    def test_exact_threshold_available(self):
        self.assertTrue(self.call(self.snapshot())[0]["available"])

    def test_each_insufficient_resource_masks(self):
        for resource in ("manpower", "munition", "fuel"):
            value=self.snapshot();value["items"][0]["modified_cost"][resource]=value["resources"][resource]+1
            result=self.call(value)[0]
            self.assertFalse(result["available"]);self.assertIn(resource+"_insufficient", result["reasons"])

    def test_population_cannot_overbook(self):
        value=self.snapshot();value["population"]["used"]=91
        self.assertFalse(self.call(value)[0]["available"])

    def test_wrong_owner_token_or_same_tick_rejected(self):
        for field,new in (("owner",1001),("token","other"),("completed_tick",11)):
            value=self.snapshot();value[field]=new
            with self.assertRaises(ValueError):self.call(value)

    def test_missing_or_invalid_cost_never_enables(self):
        for new in (None, -1, float("nan"), float("inf"), True):
            value=self.snapshot();value["items"][0]["modified_cost"]["fuel"]=new
            self.assertFalse(self.call(value)[0]["available"])
        value=self.snapshot();value["items"][0]["cost_source"]="nominal_RGD"
        self.assertFalse(self.call(value)[0]["available"])

    def test_unknown_menu_tech_queue_and_builder_do_not_enable(self):
        for key in ("producer_owned","producer_complete","menu_item_available","requirements_met","queue_has_capacity"):
            for flag in (False,None):
                value=self.snapshot();value["items"][0][key]=flag
                self.assertFalse(self.call(value)[0]["available"])

    def test_no_support_on_squad_or_wrong_producer(self):
        decisions=self.call(self.snapshot())
        mask=production_support(decisions,[("squad",42),("entity",43),("entity",42)], ["conscript_squad_mp","t_34_76_squad_mp"])
        self.assertEqual(mask,[[False,False],[False,False],[False,True]])

    def test_all_blocked_production_support_empty(self):
        value=self.snapshot();value["resources"]["fuel"]=0
        self.assertEqual(production_support(self.call(value),[("entity",42)],["t_34_76_squad_mp"]),[[False]])

    def test_two_producers_keep_independent_menu_support(self):
        value=self.snapshot();other=copy.deepcopy(value["items"][0]);other.update(producer_id=43,menu_item_available=False)
        value["items"].append(other)
        self.assertEqual(production_support(self.call(value),[("entity",42),("entity",43)],["t_34_76_squad_mp"]),[[True],[False]])

    def test_duplicate_or_oversize_queries_rejected(self):
        value=self.snapshot();value["items"]*=2
        with self.assertRaises(ValueError):self.call(value)
        value=self.snapshot();value["items"]*=4097
        with self.assertRaises(ValueError):self.call(value)


if __name__ == "__main__":
    unittest.main()
