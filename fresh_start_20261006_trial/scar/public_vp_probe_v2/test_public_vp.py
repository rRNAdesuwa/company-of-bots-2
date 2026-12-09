"""Synthetic Lua5.1 tests of the retained retail SCAR ticker helper, no game."""
from pathlib import Path
import hashlib
import importlib.util
import json
import re
import unittest

HERE = Path(__file__).resolve().parent
ORIGINAL_TEST = HERE.parent / "test_trial_observer_scar.py"
OFFICIAL = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261004/unpacked/Data/scar/prototype/vptickerwin-annihilate_functions.scar")
assert hashlib.sha256(ORIGINAL_TEST.read_bytes()).hexdigest() == "3ccc36c2da1218c136dac96f496a432ed878f817e0179dadf49d58357ac28609"
spec = importlib.util.spec_from_file_location("_vp_trial_fixture", ORIGINAL_TEST)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
fixture.SOURCE = HERE / "promoter_trial_observer_extension.scar"
raw = OFFICIAL.read_text(encoding="utf-8")
retail_getter = re.search(r"function VPTicker_GetTeamTickers\(teamId\).*?\nend", raw, re.S).group()
assert "VPTickerData.team_data[teamId].tickers" in retail_getter


def runtime():
    lua = fixture.runtime()
    lua.execute("""
        model.team=0;enemy.team=1;engine_calls=0;helper_calls=0
        VPTickerData={team_data={[0]={tickers=500},[1]={tickers=425}}}
        function World_GetTeamVictoryTicker(team)
            engine_calls=engine_calls+1;error('engine team convention not certified')
        end
    """)
    lua.execute(retail_getter)
    lua.execute("""
        retail_vp_getter=VPTicker_GetTeamTickers
        function VPTicker_GetTeamTickers(team)
            helper_calls=helper_calls+1;return retail_vp_getter(team)
        end
    """)
    return lua


def public(lua):
    ok, message = fixture.request(lua)
    assert ok
    fields = fixture.fields(message)
    info = json.loads(bytes.fromhex(fields["aux_information_hex"]))
    return fields, info["domains"]["public_vp"]


class PublicVPTests(unittest.TestCase):
    def test_raw_zero_one_teams_use_official_table_keys_without_remap(self):
        lua = runtime()
        fields, vp = public(lua)
        self.assertTrue(vp["available"])
        self.assertEqual(vp["getter"], "VPTicker_GetTeamTickers")
        self.assertEqual(vp["own_team_id"], 0)
        self.assertEqual(vp["teams"], [
            {"team_id": 0, "available": True, "tickets": 500},
            {"team_id": 1, "available": True, "tickets": 425}])
        self.assertEqual(lua.globals().engine_calls, 0)
        self.assertEqual(lua.globals().helper_calls, 2)
        self.assertEqual(len(lua.globals().reads), 6)
        self.assertEqual(lua.globals().clock_calls, 1)
        self.assertEqual(fields["aux_resource_player_id"], "1003")
        self.assertEqual(fields["aux_resource_player_ai_enabled"], "0")
        self.assertNotIn("8002", fields["aux_visible_entities"])

    def test_missing_or_invalid_helper_is_unavailable_without_engine_fallback(self):
        for change in ("VPTicker_GetTeamTickers=nil", "VPTickerData.team_data[0]=nil",
                       "VPTickerData.team_data[0].tickers=0/0"):
            with self.subTest(change=change):
                lua = runtime()
                lua.execute(change)
                fields, vp = public(lua)
                self.assertFalse(vp["available"])
                self.assertIsNone(vp["teams"][0]["tickets"])
                self.assertEqual(lua.globals().engine_calls, 0)
                self.assertEqual(fields["aux_available"], "1")

    def test_unique_raw_team_queried_once(self):
        lua = runtime()
        lua.execute("enemy.team=0")
        _, vp = public(lua)
        self.assertTrue(vp["available"])
        self.assertEqual(vp["teams"], [{"team_id": 0, "available": True, "tickets": 500}])
        self.assertEqual(lua.globals().helper_calls, 1)

    def test_only_information_changes_resource_owner_clock_and_fow_identical(self):
        new = runtime()
        old_source = fixture.SOURCE
        try:
            fixture.SOURCE = HERE.parent / "promoter_trial_observer_extension.scar"
            old = runtime()
        finally:
            fixture.SOURCE = old_source
        new_fields, _ = public(new)
        old_fields, _ = public(old)
        for fields in (new_fields, old_fields):
            fields.pop("aux_information_hex")
        self.assertEqual(new_fields, old_fields)


if __name__ == "__main__":
    unittest.main()
