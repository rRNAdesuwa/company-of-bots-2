"""Offline payload fixtures only; these execute no native getter or game."""
import copy
import hashlib
import json
import unittest

from production_own_queue_receipt_v1 import decode_owned_queue_payload


def fixture():
    return dict(schema="owned_production_queue_census_v2", diagnostic_only=True,
                atomic_snapshot=False, availability_proven=False,
                producer_spawn_causation="UNKNOWN", new_id_is_birth_proof=False,
                absence_is_loss_proof=False, owner=1003, token="private_episode",
                completed_sequence=7, source_sha256="b" * 64,
                sample_start_game_seconds=12.5, sample_complete_game_seconds=13.25,
                entity_count=1, squad_count=1,
                producers=[dict(entity_id=41, blueprint_short_name="barracks",
                                queue_size=1, items=[dict(index=0, type_name="PITEM_Spawn",
                                is_spawn=True, blueprint_short_name="conscript")])],
                own_squads=[dict(squad_id=61, blueprint_short_name="engineer")])


def decode(payload=None, raw=None, **overrides):
    if raw is None:
        raw = json.dumps(fixture() if payload is None else payload,
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    args = dict(payload_sha256=hashlib.sha256(raw).hexdigest(), owner=1003,
                token="private_episode", source_sha256="b" * 64, request_sequence=7)
    args.update(overrides)
    return decode_owned_queue_payload(raw, **args)


class PayloadFixtures(unittest.TestCase):
    def test_original_bytes_and_unknowns(self):
        result = decode()
        self.assertEqual(bytes.fromhex(result["original_payload_hex"]),
                         json.dumps(fixture(), separators=(",", ":")).encode())
        self.assertEqual(result["producer_spawn_causation"], "UNKNOWN")
        self.assertEqual(result["availability"], "UNKNOWN")
        self.assertIsNone(result["external_query_clock"])
        self.assertFalse(result["new_id_is_birth_proof"])

    def reject(self, payload):
        with self.assertRaises(ValueError):
            decode(payload)

    def test_request_bindings(self):
        for key, value in dict(owner=1004, token="another", completed_sequence=8,
                               source_sha256="c" * 64).items():
            with self.subTest(key=key):
                p = fixture(); p[key] = value; self.reject(p)

    def test_external_identity_and_sha(self):
        for args in [dict(owner=True), dict(request_sequence=True), dict(token="x;y"),
                     dict(source_sha256="x" * 64), dict(payload_sha256="a" * 64)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                decode(**args)

    def test_exact_schema_and_proof_flags(self):
        for key, value in dict(atomic_snapshot=True, availability_proven=True,
                               producer_spawn_causation="PROVEN", new_id_is_birth_proof=True,
                               absence_is_loss_proof=True, diagnostic_only=False).items():
            p = fixture(); p[key] = value; self.reject(p)
        p = fixture(); p["foreign_squads"] = []; self.reject(p)

    def test_clock_and_count_types(self):
        for key, value in [("sample_complete_game_seconds", 1), ("sample_start_game_seconds", True),
                           ("sample_start_game_seconds", -1), ("entity_count", True),
                           ("entity_count", 257), ("squad_count", 513), ("squad_count", 0)]:
            p = fixture(); p[key] = value; self.reject(p)

    def test_empty_interval_is_not_production_support(self):
        p = fixture(); p.update(entity_count=0, squad_count=0, producers=[], own_squads=[])
        self.assertEqual(decode(p)["availability"], "UNKNOWN")

    def test_duplicate_native_ids(self):
        p = fixture(); p["entity_count"] = 2; p["producers"] *= 2; self.reject(p)
        p = fixture(); p["squad_count"] = 2; p["own_squads"] *= 2; self.reject(p)

    def test_native_ids_are_exact_integers(self):
        for value in (True, 0, -1, 1.0, 4294967296):
            p = fixture(); p["producers"][0]["entity_id"] = value; self.reject(p)
            p = fixture(); p["own_squads"][0]["squad_id"] = value; self.reject(p)

    def test_queue_indexes_and_types(self):
        for key, value in [("index", True), ("index", 1), ("is_spawn", 1),
                           ("type_name", None), ("blueprint_short_name", "")]:
            p = fixture(); p["producers"][0]["items"][0][key] = value; self.reject(p)
        p = fixture(); p["producers"][0]["queue_size"] = 2; self.reject(p)

    def test_queue_limits(self):
        p = fixture(); row = p["producers"][0]
        row["queue_size"] = 64
        row["items"] = [dict(index=i, type_name="native_enum", is_spawn=False,
                             blueprint_short_name="upgrade") for i in range(64)]
        p["entity_count"] = 8
        p["producers"] = [dict(copy.deepcopy(row), entity_id=i + 1) for i in range(8)]
        self.assertEqual(decode(p)["total_observed_queue_items"], 512)
        p["entity_count"] = 9; p["producers"].append(dict(copy.deepcopy(row), entity_id=9))
        self.reject(p)
        p = fixture(); p["producers"][0]["queue_size"] = 65; self.reject(p)

    def test_utf8_byte_length_and_surrogates(self):
        p = fixture(); p["own_squads"][0]["blueprint_short_name"] = "中" * 86; self.reject(p)
        raw = json.dumps(fixture()).replace('"engineer"', '"\\ud800"').encode()
        with self.assertRaises(ValueError): decode(raw=raw)

    def test_duplicate_json_fields(self):
        raw = json.dumps(fixture()).replace('"entity_id": 41', '"entity_id": 41, "entity_id": 42').encode()
        with self.assertRaises(ValueError): decode(raw=raw)

    def test_nonfinite_and_overflow_json(self):
        for value in (b"NaN", b"Infinity", b"1e999"):
            raw = json.dumps(fixture()).encode().replace(b"12.5", value)
            with self.assertRaises(ValueError): decode(raw=raw)
        p = fixture(); p["sample_start_game_seconds"] = 10 ** 400; self.reject(p)

    def test_bounds_nesting_and_malformed(self):
        for raw in (b" " * 262145, b"[" * 9 + b"0" + b"]" * 9, b"\xff", b'{"x":'):
            with self.assertRaises(ValueError): decode(raw=raw)

    def test_structural_characters_inside_strings(self):
        p = fixture(); p["own_squads"][0]["blueprint_short_name"] = '[\\\"{}]'
        self.assertEqual(decode(p)["payload"]["own_squads"], p["own_squads"])


if __name__ == "__main__":
    unittest.main()
