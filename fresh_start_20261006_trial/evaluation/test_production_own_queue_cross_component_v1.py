"""Offline real Lua-serializer to Python-decoder integration, no native APIs.

All game getters come from the prior explicitly synthetic Lua fixtures.
This tests serialization compatibility, not the original game's API semantics.
"""
import hashlib
import importlib.util
from pathlib import Path
import unittest

from production_own_queue_receipt_v1 import bounded_json, decode_owned_queue_payload

TRIAL = Path(__file__).resolve().parents[1]
FIXTURE = TRIAL / "scar/test_production_own_queue_census_v2.py"
SCAR = TRIAL / "scar/production_own_queue_census_v2.scar"
assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == "1c3ce42f9cf54ca66bbea03b08c3278694610e537ca26ca7b3cf74319f9f314a"
assert hashlib.sha256(SCAR.read_bytes()).hexdigest() == "34720215807e8722ae51f6019de59cef8fb55666dbca9b41183cba0837cb1ef2"
spec = importlib.util.spec_from_file_location("synthetic_own_census_fixture", FIXTURE)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def sample(lua):
    g = lua.globals()
    raw = g.PromoterProduction_OwnQueueCensus_v2(g.model, g.request).encode("utf-8")
    return raw, decode_owned_queue_payload(
        raw, payload_sha256=hashlib.sha256(raw).hexdigest(), owner=1003,
        token="fixture-episode", source_sha256="a" * 64, request_sequence=7)


class CrossComponentFixtures(unittest.TestCase):
    def test_actual_candidate_lua_serializer_to_decoder(self):
        raw, result = sample(fixture.runtime())
        self.assertEqual(bytes.fromhex(result["original_payload_hex"]), raw)
        self.assertEqual(result["payload"]["own_squads"][0]["squad_id"], 20)
        self.assertEqual([r["is_spawn"] for r in result["payload"]["producers"][0]["items"]],
                         [True, False])
        self.assertEqual(result["producer_spawn_causation"], "UNKNOWN")
        self.assertEqual(result["availability"], "UNKNOWN")

    def test_empty_fixture_groups_remain_unknown(self):
        lua = fixture.runtime(); lua.execute("entities={};squads={}")
        _, result = sample(lua)
        self.assertEqual(result["payload"]["entity_count"], 0)
        self.assertEqual(result["payload"]["own_squads"], [])
        self.assertEqual(result["availability"], "UNKNOWN")

    def test_candidate_lua_escaping_roundtrips(self):
        lua = fixture.runtime()
        lua.execute("tank.bp='quote\" slash\\\\ line'..string.char(10)..'tab'..string.char(9)")
        _, result = sample(lua)
        self.assertEqual(result["payload"]["own_squads"][0]["blueprint_short_name"],
                         lua.globals().tank.bp)

    def test_exact_payload_byte_bound(self):
        raw, _ = sample(fixture.runtime())
        padded = raw + b" " * (262144 - len(raw))
        result = decode_owned_queue_payload(
            padded, payload_sha256=hashlib.sha256(padded).hexdigest(), owner=1003,
            token="fixture-episode", source_sha256="a" * 64, request_sequence=7)
        self.assertEqual(result["payload_bytes"], 262144)
        with self.assertRaises(ValueError):
            bounded_json(padded + b" ")

    def test_json_preparser_exact_depth_eight(self):
        # The schema is shallower. This checks the generic pre-parser boundary;
        # it does not make a deeply nested foreign schema a valid census.
        raw = b"[" * 8 + b"0" + b"]" * 8
        result = bounded_json(raw)
        for _ in range(8):
            result = result[0]
        self.assertEqual(result, 0)
        with self.assertRaises(ValueError):
            bounded_json(b"[" + raw + b"]")


if __name__ == "__main__":
    unittest.main()
