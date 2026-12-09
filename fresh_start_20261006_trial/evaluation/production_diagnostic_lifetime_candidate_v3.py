"""Undeployed cooperative finite controller, without a native backend or CLI.

This is source for the future isolated diagnostic entry, not a READY entry.
An independently reviewed backend must implement actual same-object leases,
SHA/QA/READY authentication, HANDLE-bound native ownership, bounded operations,
original callback reads, and durable admission/FAILED/CLOSURE persistence.
Passing a Python dictionary cannot authenticate those OS or source facts.
An exception or deadline during durable finalization is never an accepted
success, even if an earlier backend RESULT exists. The required original-job
supervisor must persist FAILED on any worker error/timeout before accepting
closure/readback. This cooperative component supplies no such supervisor.

Absolute deadlines are passed to every backend operation and checked after
return. This controller cannot preempt a blocked OS operation. A separately
owned supervisor and a verified cleanup path are required for a wall-clock
bound before any native deployment. Offline fixtures do not satisfy gates.
"""
from __future__ import annotations

import math
import time

from .production_diagnostic_backend_plan_candidate_v2 import canonical, digest, require
from .production_cost_diagnostic_receipt_v3 import decode_original_ack_file

TOTAL_SECONDS = 240
CLEANUP_RESERVE_SECONDS = 30
MAX_CALLBACKS = 3
READINESS_FACTS = (
    "independent_source_QA", "runner_READY", "all_source_and_DLL_pins",
    "current_private_FileIDs", "no_channel_or_mutable_FileID_alias",
    "all_related_processes_queryable", "no_prior_admission_or_FAILED",
    "bounded_owned_supervisor_available",
)


def clock_value(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "finite monotonic time required")
    return float(value)


def identity_key(identity, plan):
    require(type(identity) is dict, "authenticated native identity receipt required")
    pid, birth = identity.get("pid"), identity.get("create_time")
    require(type(pid) is int and pid > 0 and type(birth) in (int, float)
            and math.isfinite(birth) and birth > 0, "native PID and creation time")
    require(canonical(identity.get("executable")) == canonical(plan["instance"]["executable"]),
            "private native executable mismatch")
    argv = identity.get("argv")
    require(type(argv) is list and all(type(x) is str for x in argv) and len(argv) >= 4,
            "complete native argv required")
    require(canonical(argv[0]) == canonical(identity["executable"]), "argv executable mismatch")
    indexes = [i for i, x in enumerate(argv) if x.casefold() == "-userdir"]
    require(len(indexes) == 1 and indexes[0] + 1 < len(argv) and
            canonical(argv[indexes[0] + 1]) == canonical(plan["instance"]["user_data"]),
            "exact private native userdir required")
    require(identity.get("loaded_DLLs_verified") is True and
            identity.get("OS_process_HANDLE_verified") is True,
            "independent current HANDLE and loaded DLL authentication required")
    return pid, float(birth), canonical(identity["executable"]), tuple(argv)


def verify_roles(roles):
    # None/uninitialised observer evidence stays UNKNOWN; never dereference or
    # substitute requested lobby settings for the actual observed roster.
    require(type(roles) is dict and type(roles.get("players")) is list,
            "actual observer roster unavailable")
    require(len(roles["players"]) == 2, "exact two active native players required")
    own = [x for x in roles["players"] if type(x) is dict and x.get("id") == 1003]
    foe = [x for x in roles["players"] if type(x) is dict and x.get("id") == 1001]
    require(len(own) == len(foe) == 1, "native OWN/opponent binding required")
    require(own[0].get("race") == "soviet" and own[0].get("is_human") is True and
            own[0].get("is_ai") is False and own[0].get("ai_enabled") is False and
            type(own[0].get("team")) is int and own[0]["team"] == 1,
            "OWN Soviet human AI-off binding required")
    require(foe[0].get("race") == "german" and foe[0].get("is_ai") is True and
            foe[0].get("ai_enabled") is True and type(foe[0].get("difficulty")) is int and
            foe[0]["difficulty"] == 0 and foe[0].get("is_human") is False and
            type(foe[0].get("team")) is int and foe[0]["team"] == 2,
            "native German Easy opponent required")


def run_cooperative_diagnostic(plan, *, bundle, expected_ready_sha256, backend,
                               monotonic=time.monotonic):
    """Call a future verified backend once; never retry or issue a production order.

    backend owns permanent one-shot admission, lease, session HANDLE and all
    durable writes. Cleanup is attempted only for the returned authenticated
    session. Partial-launch ownership must be closed by the backend that made
    it, never by a broad process search/kill from this controller.
    """
    require(type(plan) is dict and plan.get("schema") ==
            "finite_owned_production_cost_backend_plan_candidate_v2", "V2 finite private plan required")
    require(type(bundle) is dict and bundle.get("paths") == plan.get("instance") and
            bundle.get("diagnostic_id") == plan.get("diagnostic_id"), "exact source bundle identity")
    digest(expected_ready_sha256)
    lifetime = plan.get("lifetime")
    require(type(lifetime) is dict and lifetime.get("total_seconds") == TOTAL_SECONDS and
            lifetime.get("bootstrap_attempts") == 1 and
            lifetime.get("bootstrap_restart_allowed") is False and
            lifetime.get("production_orders_allowed") is False and
            type(lifetime.get("max_callback_queries")) is int and
            lifetime["max_callback_queries"] == MAX_CALLBACKS,
            "unchanged one-shot finite diagnostic limits required")
    require(plan.get("training_eligible") is False and plan.get("availability_proven") is False,
            "diagnostic cannot enter training")
    start = clock_value(monotonic())
    deadline, work_deadline = start + TOTAL_SECONDS, start + TOTAL_SECONDS - CLEANUP_RESERVE_SECONDS
    result = dict(schema="production_diagnostic_lifetime_candidate_result_v3",
                  stage="SOURCE_CONTROLLER_NOT_DEPLOYMENT_PROOF", diagnostic_only=True,
                  training_eligible=False, availability_proven=False, actual_speed="UNKNOWN",
                  native_launch_attempts=0, authenticated_native_lifetimes=0,
                  callbacks=[], failures=[], closure=None,
                  deadline_is_cooperative_not_OS_hard_bound=True)
    session, bound_identity, admission = None, None, None
    admission_started = False

    def work_time():
        require(clock_value(monotonic()) < work_deadline, "finite diagnostic work deadline")
        return work_deadline

    # No backend launch call occurs before all gates under the original lease.
    with backend.private_lease(plan["instance"]["lease"], deadline=deadline):
        try:
            gate = backend.verify_readiness(plan, bundle, expected_ready_sha256, deadline=work_time())
            require(type(gate) is dict and gate.get("ready_sha256") == expected_ready_sha256 and
                    gate.get("diagnostic_id") == plan["diagnostic_id"] and
                    all(gate.get(name) is True for name in READINESS_FACTS),
                    "actual independently reviewed source/READY/OS gates incomplete")
            # This admission persists even if launch fails before returning.
            admission_started = True
            admission = backend.admit_once(plan, gate, deadline=work_time())
            require(type(admission) is dict and admission.get("no_retry") is True and
                    admission.get("diagnostic_id") == plan["diagnostic_id"], "durable one-shot admission required")
            result["admission"] = admission
            result["native_launch_attempts"] = 1
            session = backend.launch_once(plan, admission, deadline=work_time())
            identity = backend.authenticate_native(session, plan, deadline=work_time())
            bound_identity = identity_key(identity, plan)
            result["authenticated_native_lifetimes"] = 1
            result["native_identity"] = identity
            boot = backend.bootstrap_once(session, plan, deadline=min(work_time(), clock_value(monotonic()) + 180))
            require(type(boot) is dict and boot.get("script_loaded") is True and
                    boot.get("start_called") is True, "owned bootstrap not verified")
            result["bootstrap"] = boot
            token = backend.registered_episode_token(session, deadline=work_time())
            require(type(token) is str and token and len(token) <= 256 and
                    not any(x in token for x in ";|\r\n"), "actual registered episode token required")
            previous_sequence = 0
            for _ in range(MAX_CALLBACKS):
                require(identity_key(backend.authenticate_native(session, plan, deadline=work_time()), plan)
                        == bound_identity, "native lifetime/argv changed")
                roles = backend.observe_roles(session, deadline=work_time())
                verify_roles(roles)
                record = backend.query_OWN_cost_callback(session, plan, owner=1003, token=token,
                                                         deadline=work_time())
                require(type(record) is dict and record.get("native_identity_key") == bound_identity and
                        canonical(record.get("ack_path")) == canonical(plan["instance"]["ack"]) and
                        record.get("original_ack_same_FD_SHARE7_stable") is True,
                        "original callback path/lifetime binding")
                require(identity_key(backend.authenticate_native(session, plan, deadline=work_time()), plan)
                        == bound_identity, "native lifetime changed during callback read")
                sequence = record.get("request_sequence")
                require(type(sequence) is int and sequence > previous_sequence,
                        "unique increasing original callback request sequence")
                receipt = decode_original_ack_file(record.get("original_ack_bytes"),
                    original_ack_file_sha256=record.get("original_ack_sha256"),
                    source_sha256=plan["source_callback_binding_sha256"], owner=1003, token=token,
                    request_sequence=sequence, query_started_tick=record.get("query_started_tick"),
                    query_completed_tick=record.get("query_completed_tick"),
                    blueprints=bundle["blueprints"], native_pid=bound_identity[0], native_create_time=bound_identity[1],
                    query_started_game_time=record.get("query_started_game_time"),
                    query_completed_game_time=record.get("query_completed_game_time"))
                # No decoded message reconstruction and no fabricated next action.
                receipt["actual_roster"] = roles
                result["callbacks"].append(receipt)
                previous_sequence = sequence
                work_time()
        except Exception as error:
            result["failures"].append(dict(stage="work", type=type(error).__name__, message=str(error)))
        finally:
            if admission is not None:
                try:
                    closure = (backend.shutdown_exact_owned(session, admission, deadline=deadline)
                               if session is not None else
                               backend.verify_partial_launch_closed(admission, deadline=deadline))
                    require(type(closure) is dict and
                            closure.get("diagnostic_id") == plan["diagnostic_id"] and
                            closure.get("native_and_children_gone") is True and
                            closure.get("all_handles_closed") is True and
                            closure.get("owned_cleanup_verified") is True,
                            "exact owned lifetime cleanup incomplete")
                    require(clock_value(monotonic()) <= deadline, "total diagnostic deadline exceeded")
                    result["closure"] = closure
                except Exception as error:
                    result["failures"].append(dict(stage="cleanup", type=type(error).__name__, message=str(error)))
            # FAILED must be durably written first and overrides any visible
            # callbacks or RESULT. An admitted identity remains no-retry forever.
            result["status"] = ("FAILED_ADMISSION_UNKNOWN_NO_RETRY" if admission_started and admission is None else
                                "FAILED_CLOSED_NO_RETRY" if result["failures"] and result["closure"] else
                                "FAILED_UNKNOWN_OWNERSHIP_NO_RETRY" if result["failures"] and admission else
                                "BLOCKED_NO_NATIVE_LAUNCH" if result["failures"] else
                                "DIAGNOSTIC_CALLBACKS_CLOSED_NOT_AVAILABLE_FOR_TRAINING")
            require(clock_value(monotonic()) <= deadline, 'deadline before durable persistence')
            backend.persist_failed_first_and_result(result, deadline=deadline)
            require(clock_value(monotonic()) <= deadline, 'deadline after durable persistence')
    # The backend lease exit must close/release the original OS object. This
    # verification is mandatory before accepting a durable success readback.
    require(clock_value(monotonic()) <= deadline, 'deadline after original lease exit')
    result["lease_closed"] = backend.verify_original_lease_closed(plan["instance"]["lease"], deadline=deadline)
    require(clock_value(monotonic()) <= deadline, 'deadline after original lease verification')
    require(result["lease_closed"] is True, "original private OS lease closure unknown")
    final = backend.finalize_and_readback(result, deadline=deadline)
    require(clock_value(monotonic()) <= deadline, 'deadline after final durable readback')
    return final
