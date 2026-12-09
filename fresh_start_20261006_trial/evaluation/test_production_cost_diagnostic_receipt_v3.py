"""Root offline fixtures only; no native callback or production proof."""
import copy
import hashlib
import unittest
from . import test_production_cost_diagnostic_receipt_v1 as wire_fixture
from .production_cost_diagnostic_receipt_v3 import decode_original_ack_file


class DiagnosticEnvelopeTests(unittest.TestCase):
    def setUp(self):
        fixture = wire_fixture.CostReceiptTests()
        fixture.setUp()
        self.message = fixture.raw + b";aux_game_time=12.5;aux_resource_callback_game_time=12.5;aux_resource_clock_getter=World_GetGameTime;aux_resource_clock_units=game_seconds"
        self.raw = b"10|ok|" + self.message + b"\r\n"
        self.bindings = copy.deepcopy(fixture.bindings)
        for key in ("ack_sha256", "sample_tick", "completed_tick", "action_tick"):
            del self.bindings[key]
        self.bindings.update(query_started_tick=100, query_completed_tick=101, query_started_game_time=12., query_completed_game_time=13.)

    def decode(self, raw=None, **changes):
        raw = self.raw if raw is None else raw
        return decode_original_ack_file(raw, original_ack_file_sha256=hashlib.sha256(raw).hexdigest(),
                                        **dict(self.bindings, **changes))

    def test_exact_file_and_message_slice_preserved_no_future_tick(self):
        result = self.decode()
        self.assertEqual(bytes.fromhex(result["original_ack_file_hex"]), self.raw)
        self.assertEqual(result["ack_sha256"], hashlib.sha256(self.message).hexdigest())
        self.assertIsNone(result["action_tick"])
        self.assertEqual(result["decision_past_frame_binding"], "UNKNOWN_DIAGNOSTIC_NO_ACTION")
        self.assertFalse(result["availability_proven"])

    def test_original_envelope_sequence_not_only_payload(self):
        with self.assertRaises(ValueError): self.decode(self.raw.replace(b"10|", b"11|", 1))

    def test_rejected_status(self):
        with self.assertRaises(ValueError): self.decode(self.raw.replace(b"|ok|", b"|error|", 1))

    def test_multiple_ACK_lines_and_trailing_control_rejected(self):
        for raw in (b"9|ok|previous\n" + self.raw, self.raw + b"\n", self.raw[:-2] + b"\r"):
            with self.subTest(raw=raw[:30]), self.assertRaises(ValueError): self.decode(raw)

    def test_external_sha_must_bind_whole_original_file(self):
        with self.assertRaises(ValueError):
            decode_original_ack_file(self.raw, original_ack_file_sha256="f"*64, **self.bindings)

    def test_observed_ticks_never_fabricated_from_sequence(self):
        for changes in (dict(query_started_tick=102), dict(query_completed_tick=None),
                        dict(query_completed_tick=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError): self.decode(**changes)

    def test_same_observed_tick_allowed_without_action_claim(self):
        result = self.decode(query_completed_tick=100)
        self.assertIsNone(result["action_tick"])

    def test_foreign_source_episode_or_native_identity_rejected(self):
        for changes in (dict(source_sha256="b"*64), dict(token="foreign"),
                        dict(native_pid=True), dict(native_create_time=float("inf"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError): self.decode(**changes)

    def test_bounded_original_file(self):
        for raw in (b"", b"x"*(5*1024**2+1)):
            with self.assertRaises(ValueError): self.decode(raw)

    def test_BOM_is_only_envelope_encoding_not_payload_reconstruction(self):
        raw = b"\xef\xbb\xbf" + self.raw
        result = self.decode(raw)
        self.assertEqual(bytes.fromhex(result["original_ack_file_hex"]), raw)
        self.assertEqual(result["ack_sha256"], hashlib.sha256(self.message).hexdigest())



    def test_original_full_envelope_and_message_both_exact(self):
        r = self.decode()
        self.assertEqual(bytes.fromhex(r["original_ack_message_hex"]), self.message)
        self.assertEqual(bytes.fromhex(r["original_ack_file_hex"]), self.raw)

    def test_clock_alias_provenance_and_observed_window(self):
        for old, new in ((b"aux_game_time=12.5", b"aux_game_time=12.6"),
                         (b"aux_resource_clock_units=game_seconds", b"aux_resource_clock_units=ticks"),
                         (b"aux_resource_clock_getter=World_GetGameTime", b"aux_resource_clock_getter=other")):
            raw = self.raw.replace(old, new)
            with self.subTest(old=old), self.assertRaises(ValueError): self.decode(raw)
        for changes in (dict(query_started_game_time=12.6), dict(query_completed_game_time=12.4),
                        dict(query_started_game_time=True), dict(query_completed_game_time=float("nan"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError): self.decode(**changes)

    def test_missing_clock_is_unknown_and_rejected(self):
        raw = self.raw.replace(b"aux_game_time=12.5;", b"")
        with self.assertRaises(ValueError): self.decode(raw)

    def test_sequential_cost_clock_within_query_not_atomic_or_past_action_claim(self):
        fixture = wire_fixture.CostReceiptTests()
        fixture.setUp()
        raw, _ = fixture.mutate_payload(lambda p: p.update(game_time=12.75))
        raw = b"10|ok|" + raw + b";aux_game_time=12.5;aux_resource_callback_game_time=12.5;aux_resource_clock_getter=World_GetGameTime;aux_resource_clock_units=game_seconds"
        r = self.decode(raw)
        self.assertEqual(r["cost_query_game_time"], 12.75)
        self.assertIsNone(r["action_tick"])
        self.assertFalse(r["native_authentication_verified_by_codec"])
        self.assertFalse(r["availability_proven"])
        with self.assertRaises(ValueError): self.decode(raw, query_completed_game_time=12.6)

if __name__ == '__main__': unittest.main()

