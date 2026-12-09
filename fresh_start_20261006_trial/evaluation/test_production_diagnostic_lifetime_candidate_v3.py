"""Fixture backend deliberately has no OS or native capability."""
import contextlib
import copy
import hashlib
import json
import unittest
from . import production_diagnostic_backend_plan_candidate_v2 as plan_module
from . import test_production_diagnostic_backend_plan_candidate_v1 as plan_fixture
from . import test_production_cost_diagnostic_receipt_v3 as wire_fixture
from .production_diagnostic_lifetime_candidate_v3 import READINESS_FACTS, run_cooperative_diagnostic


class FixtureBackend:
    def __init__(self, plan, raw):
        self.plan, self.raw = plan, raw
        self.events, self.time, self.sequence = [], 100.0, 9
        self.gates = dict.fromkeys(READINESS_FACTS, True)
        self.gates.update(ready_sha256="d"*64, diagnostic_id=plan["diagnostic_id"])
        self.failure = None
        self.players = [dict(id=1003, race="soviet", is_human=True, is_ai=False, ai_enabled=False, team=1),
                        dict(id=1001, race="german", is_human=False, is_ai=True, ai_enabled=True, difficulty=0, team=2)]
        self.identity = dict(pid=123, create_time=123.5, executable=plan["instance"]["executable"],
            argv=[plan["instance"]["executable"], "-multiple_instances", "-userdir", plan["instance"]["user_data"]],
            loaded_DLLs_verified=True, OS_process_HANDLE_verified=True)
        self.closure_ok, self.lease_closed = True, True
        self.fail_query = None

    def call(self, name, deadline):
        self.events.append(name)
        if self.failure == name: raise RuntimeError("fixture fault: " + name)
        self.time += 1

    @contextlib.contextmanager
    def private_lease(self, path, *, deadline):
        self.events.append("lease_acquire")
        try: yield
        finally: self.events.append("lease_release")

    def verify_readiness(self, plan, bundle, sha, *, deadline):
        self.call("readiness", deadline); return self.gates

    def admit_once(self, plan, gate, *, deadline):
        self.call("admission", deadline); return dict(no_retry=True, diagnostic_id=plan["diagnostic_id"])

    def launch_once(self, plan, admission, *, deadline):
        self.call("launch", deadline); return "fixture_owned_handle"

    def authenticate_native(self, session, plan, *, deadline):
        self.call("identity", deadline); return copy.deepcopy(self.identity)

    def bootstrap_once(self, session, plan, *, deadline):
        self.call("bootstrap", deadline); return dict(script_loaded=True, start_called=True)

    def registered_episode_token(self, session, *, deadline):
        self.call("token", deadline); return "fixture-episode"

    def observe_roles(self, session, *, deadline):
        self.call("roles", deadline); return None if self.players is None else dict(players=self.players)

    def query_OWN_cost_callback(self, session, plan, *, owner, token, deadline):
        self.call("query", deadline)
        from .production_diagnostic_lifetime_candidate_v3 import identity_key
        self.sequence += 1
        if self.fail_query == self.sequence - 9: raise RuntimeError("fixture callback fault")
        # Generated offline fixture wire bytes, never native observations.
        message = self.raw.split(b"|", 2)[2].rstrip(b"\r\n")
        fields = message.split(b";")
        for i, item in enumerate(fields):
            if item.startswith(b"aux_resource_callback_sequence="):
                fields[i] = b"aux_resource_callback_sequence=" + str(self.sequence).encode()
            if item.startswith(b"production_cost_shape_hex="):
                payload = json.loads(bytes.fromhex(item.split(b"=", 1)[1].decode()))
                payload["completed_sequence"] = self.sequence
                fields[i] = b"production_cost_shape_hex=" + json.dumps(payload).encode().hex().encode()
        raw = str(self.sequence).encode() + b"|ok|" + b";".join(fields) + b"\r\n"
        return dict(native_identity_key=identity_key(self.identity, plan), ack_path=plan["instance"]["ack"],
                    original_ack_bytes=raw, original_ack_sha256=hashlib.sha256(raw).hexdigest(),
                    request_sequence=self.sequence, query_started_tick=100, query_completed_tick=101,
                    query_started_game_time=12.,query_completed_game_time=13.,
                    original_ack_same_FD_SHARE7_stable=True)

    def shutdown_exact_owned(self, session, admission, *, deadline):
        self.call("shutdown_owned", deadline); return self.closure()

    def verify_partial_launch_closed(self, admission, *, deadline):
        self.call("partial_launch_closure", deadline); return self.closure()

    def closure(self):
        return dict(diagnostic_id=self.plan["diagnostic_id"], native_and_children_gone=self.closure_ok,
                    all_handles_closed=self.closure_ok, owned_cleanup_verified=self.closure_ok)

    def persist_failed_first_and_result(self, result, *, deadline):
        self.events.append("FAILED" if result["failures"] else "RESULT")
        self.persisted = copy.deepcopy(result)

    def verify_original_lease_closed(self, path, *, deadline):
        self.events.append("lease_verify"); return self.lease_closed

    def finalize_and_readback(self, result, *, deadline):
        self.events.append("readback"); return result


class LifetimeTests(unittest.TestCase):
    def setUp(self):
        fixture = plan_fixture.PlanTests(); fixture.setUp()
        self.bundle = fixture.bundle
        self.bundle.update(blueprints=["t_34_76_squad_mp"], diagnostic_sources_sha256="a"*64)
        self.plan = plan_module.prepare_backend_plan(self.bundle, fixture.staging)
        wire = wire_fixture.DiagnosticEnvelopeTests(); wire.setUp()
        self.backend = FixtureBackend(self.plan, wire.raw)

    def run_fixture(self):
        return run_cooperative_diagnostic(self.plan, bundle=self.bundle, expected_ready_sha256="d"*64,
                                         backend=self.backend, monotonic=lambda: self.backend.time)

    def test_missing_each_real_gate_prevents_admission_and_launch(self):
        for name in READINESS_FACTS:
            with self.subTest(name=name):
                self.setUp(); self.backend.gates[name] = False
                result = self.run_fixture()
                self.assertEqual(result["status"], "BLOCKED_NO_NATIVE_LAUNCH")
                self.assertNotIn("launch", self.backend.events)
                self.assertNotIn("admission", self.backend.events)

    def test_READY_SHA_or_diagnostic_rebinding_rejected(self):
        for key in ("ready_sha256", "diagnostic_id"):
            self.setUp(); self.backend.gates[key] = "e"*64
            self.assertEqual(self.run_fixture()["native_launch_attempts"], 0)

    def test_launch_failure_uses_own_partial_closure_never_retries(self):
        self.backend.failure = "launch"
        result = self.run_fixture()
        self.assertEqual(result["status"], "FAILED_CLOSED_NO_RETRY")
        self.assertEqual(self.backend.events.count("launch"), 1)
        self.assertIn("partial_launch_closure", self.backend.events)
        self.assertNotIn("shutdown_owned", self.backend.events)

    def test_uncertain_admission_failure_remains_no_retry_without_launch(self):
        self.backend.failure = "admission"
        result = self.run_fixture()
        self.assertEqual(result["status"], "FAILED_ADMISSION_UNKNOWN_NO_RETRY")
        self.assertNotIn("launch", self.backend.events)
        self.assertIn("FAILED", self.backend.events)

    def test_None_observer_protected_and_cleanup_owned_session(self):
        self.backend.players = None
        result = self.run_fixture()
        self.assertEqual(result["status"], "FAILED_CLOSED_NO_RETRY")
        self.assertNotIn("query", self.backend.events)
        self.assertIn("shutdown_owned", self.backend.events)

    def test_foreign_role_AI_and_team_never_query(self):
        for key, value in (("ai_enabled", True), ("is_human", False), ("team", 2)):
            self.setUp(); self.backend.players[0][key] = value
            self.assertEqual(self.run_fixture()["callbacks"], [])
            self.assertNotIn("query", self.backend.events)

    def test_foreign_userdir_and_unverified_DLL_never_bootstrap(self):
        for kind in ("userdir", "DLL"):
            self.setUp()
            if kind == "userdir": self.backend.identity["argv"][-1] = "F:/foreign/user"
            else: self.backend.identity["loaded_DLLs_verified"] = False
            self.run_fixture()
            self.assertNotIn("bootstrap", self.backend.events)

    def test_callback_then_failure_retains_proof_but_FAILED_overrides(self):
        self.backend.fail_query = 2
        result = self.run_fixture()
        self.assertEqual(len(result["callbacks"]), 1)
        self.assertIsNone(result["callbacks"][0]["action_tick"])
        self.assertFalse(result["availability_proven"])
        self.assertEqual(result["status"], "FAILED_CLOSED_NO_RETRY")
        self.assertIn("FAILED", self.backend.events)
        self.assertLess(self.backend.events.index("shutdown_owned"), self.backend.events.index("lease_release"))

    def test_unknown_cleanup_never_closed_result(self):
        self.backend.closure_ok = False
        result = self.run_fixture()
        self.assertIsNone(result["closure"])
        self.assertEqual(result["status"], "FAILED_UNKNOWN_OWNERSHIP_NO_RETRY")

    def test_three_successful_fixture_callbacks_remain_diagnostic_only(self):
        result = self.run_fixture()
        self.assertEqual(len(result["callbacks"]), 3)
        self.assertEqual(result["status"], "DIAGNOSTIC_CALLBACKS_CLOSED_NOT_AVAILABLE_FOR_TRAINING")
        self.assertFalse(result["training_eligible"])
        self.assertEqual(self.backend.events.count("launch"), 1)
        self.assertEqual(self.backend.events.count("bootstrap"), 1)
        self.assertTrue(result["lease_closed"])

    def test_lifetime_replaced_before_second_query_rejected(self):
        original = self.backend.authenticate_native
        def replaced(*args, **kwargs):
            value = original(*args, **kwargs)
            if self.backend.events.count("identity") >= 4: value["create_time"] += 1
            return value
        self.backend.authenticate_native = replaced
        result = self.run_fixture()
        self.assertEqual(len(result["callbacks"]), 1)
        self.assertEqual(result["status"], "FAILED_CLOSED_NO_RETRY")

    def test_native_changed_during_callback_read_rejects_returned_bytes(self):
        original = self.backend.authenticate_native
        def replaced(*args, **kwargs):
            value = original(*args, **kwargs)
            if self.backend.events.count("identity") >= 3: value["create_time"] += 1
            return value
        self.backend.authenticate_native = replaced
        result = self.run_fixture()
        self.assertEqual(result["callbacks"], [])
        self.assertEqual(result["status"], "FAILED_CLOSED_NO_RETRY")

    def test_cleanup_overrun_never_accepts_closed_success(self):
        original = self.backend.shutdown_exact_owned
        def late(*args, **kwargs):
            value = original(*args, **kwargs); self.backend.time += 241; return value
        self.backend.shutdown_exact_owned = late
        with self.assertRaisesRegex(ValueError, "deadline before durable persistence"):
            self.run_fixture()
        self.assertNotIn("RESULT", self.backend.events)
        self.assertNotIn("readback", self.backend.events)
        self.assertIn("lease_release", self.backend.events)

    def test_blocking_operation_overrun_is_failure_not_hard_budget_claim(self):
        original = self.backend.verify_readiness
        def late(*args, **kwargs):
            value = original(*args, **kwargs); self.backend.time += 211; return value
        self.backend.verify_readiness = late
        result = self.run_fixture()
        self.assertTrue(result["deadline_is_cooperative_not_OS_hard_bound"])
        self.assertNotIn("launch", self.backend.events)

    def test_lease_unknown_cannot_accepted_readback(self):
        self.backend.lease_closed = False
        with self.assertRaises(ValueError): self.run_fixture()
        self.assertNotIn("readback", self.backend.events)

    def test_restart_or_production_order_permission_rejected_before_lease(self):
        for key in ("bootstrap_restart_allowed", "production_orders_allowed"):
            self.setUp(); self.plan["lifetime"][key] = True
            with self.assertRaises(ValueError): self.run_fixture()
            self.assertEqual(self.backend.events, [])

    def test_isolated_desktop_does_not_use_default_desktop_hider(self):
        config = self.plan["adapter_configuration"]
        self.assertTrue(config["isolate_game_desktop"])
        self.assertFalse(config["hide_game_window"])
        self.assertFalse(self.plan["request"]["show_status_console"])

    def test_boolean_zero_native_launch_count_rejected(self):
        fixture = plan_fixture.PlanTests(); fixture.setUp(); fixture.staging["native_launch_count"] = False
        with self.assertRaises(ValueError): plan_module.prepare_backend_plan(fixture.bundle, fixture.staging)

    def test_clock_window_rechecked_by_controller_not_only_transport(self):
        original = self.backend.query_OWN_cost_callback
        def changed(*args, **kwargs):
            record = original(*args, **kwargs)
            record['query_started_game_time'] = 12.6
            return record
        self.backend.query_OWN_cost_callback = changed
        result = self.run_fixture()
        self.assertEqual(result['callbacks'], [])
        self.assertEqual(result['status'], 'FAILED_CLOSED_NO_RETRY')
        self.assertEqual(self.backend.events.count('query'), 1)
        self.assertIn('FAILED', self.backend.events)
        self.assertIn('shutdown_owned', self.backend.events)

    def test_unknown_clock_never_persisted_as_accepted_cost_receipt(self):
        for value in (None, True, float('inf')):
            self.setUp()
            original = self.backend.query_OWN_cost_callback
            def changed(*args, **kwargs):
                record = original(*args, **kwargs)
                record['query_completed_game_time'] = value
                return record
            self.backend.query_OWN_cost_callback = changed
            with self.subTest(value=value):
                result = self.run_fixture()
                self.assertEqual(result['callbacks'], [])
                self.assertEqual(result['status'], 'FAILED_CLOSED_NO_RETRY')

    def test_current_cost_receipts_keep_whole_ACK_clock_no_mask_no_action(self):
        result = self.run_fixture()
        self.assertEqual(result['schema'], 'production_diagnostic_lifetime_candidate_result_v3')
        for receipt in result['callbacks']:
            self.assertEqual(receipt['schema'], 'production_cost_diagnostic_receipt_v3')
            self.assertEqual(receipt['callback_game_time'], 12.5)
            self.assertEqual(receipt['query_started_game_time'], 12.)
            self.assertEqual(receipt['query_completed_game_time'], 13.)
            self.assertFalse(receipt['availability_proven'])
            self.assertFalse(receipt['native_authentication_verified_by_codec'])
            self.assertIsNone(receipt['action_tick'])
            self.assertEqual(hashlib.sha256(bytes.fromhex(receipt['original_ack_file_hex'])).hexdigest(),
                             receipt['original_ack_file_sha256'])

    def test_persist_overrun_never_accepted_and_does_not_finalize(self):
        original = self.backend.persist_failed_first_and_result
        def late(*args, **kwargs):
            original(*args, **kwargs); self.backend.time += 241
        self.backend.persist_failed_first_and_result = late
        with self.assertRaisesRegex(ValueError, 'after durable persistence'): self.run_fixture()
        self.assertNotIn('lease_verify', self.backend.events)
        self.assertNotIn('readback', self.backend.events)
        self.assertIn('lease_release', self.backend.events)

    def test_lease_exit_overrun_never_verifies_or_accepts_readback(self):
        original = self.backend.private_lease
        @contextlib.contextmanager
        def late(*args, **kwargs):
            with original(*args, **kwargs): yield
            self.backend.time += 241
        self.backend.private_lease = late
        with self.assertRaisesRegex(ValueError, 'after original lease exit'): self.run_fixture()
        self.assertNotIn('lease_verify', self.backend.events)
        self.assertNotIn('readback', self.backend.events)

    def test_lease_verification_receives_deadline_and_overrun_never_finalizes(self):
        original = self.backend.verify_original_lease_closed
        def late(path, *, deadline):
            self.assertEqual(deadline, 340.)
            value=original(path, deadline=deadline); self.backend.time += 241
            return value
        self.backend.verify_original_lease_closed = late
        with self.assertRaisesRegex(ValueError, 'after original lease verification'): self.run_fixture()
        self.assertNotIn('readback', self.backend.events)

    def test_final_readback_receives_deadline_and_overrun_is_not_success(self):
        original = self.backend.finalize_and_readback
        def late(result, *, deadline):
            self.assertEqual(deadline, 340.)
            value=original(result, deadline=deadline); self.backend.time += 241
            return value
        self.backend.finalize_and_readback = late
        with self.assertRaisesRegex(ValueError, 'after final durable readback'): self.run_fixture()


if __name__ == '__main__': unittest.main()
