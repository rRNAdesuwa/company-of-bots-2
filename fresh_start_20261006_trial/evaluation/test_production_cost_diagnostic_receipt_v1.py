"""Offline Lua 5.1 to host codec fixtures; no engine or native API proof."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scar"))
from test_production_cost_shape_callback_candidate_v1 import callback_runtime, install
from .production_cost_diagnostic_receipt_v1 import decode_cost_shape


class CostReceiptTests(unittest.TestCase):
    def setUp(self):
        lua = callback_runtime()
        # Offline base-aux fixture mirrors the retained controlled-owner wire
        # fields. These strings are not evidence of a real native role or API.
        lua.execute('''
            function PromoterCapability_ObserverAux(p)
                return ';observer_id=1003;aux_available=1;aux_observer_id=1003;aux_resource_available=1;'..
                    'aux_resource_player_id=1003;aux_resource_request_observer_id=1003;'..
                    'aux_resource_owner_mode=trial_model_controlled;'..
                    'aux_resource_producer_version=controlled_soviet_resource_owner_v5;'..
                    'aux_resource_player_race=soviet;aux_resource_player_is_ai=0;'..
                    'aux_resource_player_ai_enabled=0;aux_resource_player_is_human=1;'..
                    'aux_resource_callback_token=fixture-episode;aux_resource_callback_sequence=10;'
            end
        ''')
        install(lua)
        ok, message = lua.globals().PromoterCapability_Execute(lua.globals().fields)
        self.assertTrue(ok)
        self.raw = message.encode()
        self.bindings = dict(ack_sha256=hashlib.sha256(self.raw).hexdigest(),
                             source_sha256="a" * 64, owner=1003, token="fixture-episode",
                             request_sequence=10, sample_tick=100, completed_tick=101,
                             action_tick=102, blueprints=["t_34_76_squad_mp"],
                             native_pid=123, native_create_time=123.5)

    def decode(self, raw=None, **changes):
        return decode_cost_shape(self.raw if raw is None else raw, **dict(self.bindings, **changes))

    def mutate_payload(self, change):
        fields = [item for item in self.raw.decode().split(";") if item]
        index = next(i for i, item in enumerate(fields) if item.startswith("production_cost_shape_hex="))
        value = json.loads(bytes.fromhex(fields[index].split("=", 1)[1]))
        change(value)
        fields[index] = "production_cost_shape_hex=" + json.dumps(value, allow_nan=False).encode().hex()
        raw = (";" + ";".join(fields)).encode()
        return raw, hashlib.sha256(raw).hexdigest()

    def test_original_lua_fixture_bytes_preserved_without_enabling_production(self):
        r = self.decode()
        self.assertFalse(r["availability_proven"])
        self.assertFalse(r["native_authentication_verified_by_codec"])
        self.assertEqual(r["payload"]["resources"], dict(manpower=310, munition=0, fuel=90))
        self.assertEqual(r["runtime_cost_resource_component_semantics"], "UNKNOWN")
        self.assertNotIn("modified_cost", r)
        self.assertEqual(hashlib.sha256(bytes.fromhex(r["original_shape_hex"])).hexdigest(), r["shape_sha256"])

    def test_raw_sha_not_reconstructed_from_nominal_costs(self):
        with self.assertRaises(ValueError):
            self.decode(self.raw + b" ")

    def test_external_episode_source_owner_sequence_and_order_must_match(self):
        for name, value in (("token", "another"), ("source_sha256", "b" * 64),
                            ("owner", 1001), ("request_sequence", 11),
                            ("blueprints", ["conscript_squad_mp"])):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.decode(**{name: value})

    def test_past_tick_and_native_lifetime_types(self):
        for changes in (dict(sample_tick=102), dict(action_tick=101), dict(completed_tick=True),
                        dict(native_pid=True), dict(native_create_time=float("nan"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.decode(**changes)

    def test_duplicate_ACK_field_rejected_even_with_new_external_hash(self):
        raw = self.raw + b";aux_resource_available=1"
        with self.assertRaises(ValueError):
            self.decode(raw, ack_sha256=hashlib.sha256(raw).hexdigest())

    def test_missing_or_rejected_base_resource_sample_never_accepted(self):
        for raw in (b";aux_resource_available=0;aux_observer_id=1003", self.raw.replace(b"aux_resource_available=1", b"aux_resource_available=0")):
            with self.assertRaises(ValueError):
                self.decode(raw, ack_sha256=hashlib.sha256(raw).hexdigest())

    def test_payload_cannot_claim_availability_or_interpreted_cost(self):
        for change in (lambda p: p.update(availability_proven=True),
                       lambda p: p["items"][0].update(production_available=True),
                       lambda p: p["items"][0]["cost_shape"].update(component_semantics="manpower_fuel")):
            raw, h = self.mutate_payload(change)
            with self.assertRaises(ValueError):
                self.decode(raw, ack_sha256=h)

    def test_resigned_foreign_or_changed_request_payload_rejected(self):
        for key, value in (("owner", 1001), ("token", "other"), ("completed_sequence", True)):
            raw, h = self.mutate_payload(lambda p: p.update({key: value}))
            with self.assertRaises(ValueError):
                self.decode(raw, ack_sha256=h)

    def test_invalid_resource_population_and_blueprint_identity_rejected(self):
        for change in (lambda p: p["resources"].update(manpower=True),
                       lambda p: p["population"].update(cap=-1),
                       lambda p: p["items"][0].update(resolved_blueprint="enemy")):
            raw, h = self.mutate_payload(change)
            with self.assertRaises(ValueError):
                self.decode(raw, ack_sha256=h)

    def test_userdata_remains_unindexed_and_unknown(self):
        def change(p):
            p["items"][0]["cost_shape"] = dict(return_type="userdata", fields=[], component_semantics="UNKNOWN")
        raw, h = self.mutate_payload(change)
        r = self.decode(raw, ack_sha256=h)
        self.assertFalse(r["availability_proven"])
        self.assertEqual(r["payload"]["items"][0]["cost_shape"]["fields"], [])

    def test_base_owner_alias_role_and_source_conflicts_rejected(self):
        for old, new in ((b"aux_resource_player_id=1003", b"aux_resource_player_id=1001"),
                         (b"aux_resource_player_ai_enabled=0", b"aux_resource_player_ai_enabled=1"),
                         (b"aux_resource_player_is_human=1", b"aux_resource_player_is_human=0"),
                         (b"aux_resource_owner_mode=trial_model_controlled", b"aux_resource_owner_mode=unknown"),
                         (b"aux_resource_callback_sequence=10", b"aux_resource_callback_sequence=11")):
            raw = self.raw.replace(old, new)
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.decode(raw, ack_sha256=hashlib.sha256(raw).hexdigest())

    def test_payload_hex_bounds_and_canonical_case(self):
        raw = self.raw.replace(b"production_cost_shape_hex=", b"production_cost_shape_hex=A")
        with self.assertRaises(ValueError):
            self.decode(raw, ack_sha256=hashlib.sha256(raw).hexdigest())
        raw = self.raw.split(b"production_cost_shape_hex=")[0] + b"production_cost_shape_hex=" + b"00" * 65537
        with self.assertRaises(ValueError):
            self.decode(raw, ack_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    unittest.main()
