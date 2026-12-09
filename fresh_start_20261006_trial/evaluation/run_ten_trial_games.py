"""Run ten once-only model games through the root-owned official match CLI.

Default is inert. --execute-ten-games is required; --help never imports the
matcher, model, sampler or native backend. No service or automation is resumed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

CODE = Path(__file__).resolve().parents[1]
ENTRY = CODE / "evaluation/run_trial_match.py"
DATA = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial")
REPORT_SCHEMA = "finite_soviet_model_trial_match_entry_v1"
REPORT_LIMIT = 5 * 1024 * 1024
STDOUT_TAIL_LIMIT = 512 * 1024


def save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with temporary.open("wb") as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def nonnegative_integer(value):
    return type(value) is int and value >= 0


def classify(report, returncode, match_id, lane, checkpoint, expected_checkpoint_sha=None):
    """Classify one completed REPORT; natural losses remain in the denominator.

    These are the matcher's recorded outcome/role proofs, not a new native query.
    ACK and observed change are separate from independent causal effect proof.
    """
    result = dict(natural_game=False, model_win=False, model_loss=False,
                  unattributed_native_win=False, startup_failure=False,
                  acknowledgements=0, native_changes_observed=0,
                  acknowledgements_known=False, native_changes_observed_known=False,
                  native_model_effects_all_verified=False, cleanup_complete=False,
                  result_errors=[])
    errors = result["result_errors"]
    if (report.get("schema") != REPORT_SCHEMA or report.get("match_id") != match_id
            or report.get("lane") != lane or Path(report.get("checkpoint", "")).resolve() != checkpoint.resolve()):
        errors.append("REPORT identity/schema/checkpoint mismatch")
        return result
    bootstrap = report.get("bootstrap") or {}
    booted = (bootstrap.get("script_loaded") is True and bootstrap.get("start_called") is True
              and not bootstrap.get("failure"))
    result["startup_failure"] = report.get("stage") == "failed" and not booted
    shutdown = report.get("shutdown") or {}
    result["cleanup_complete"] = (
        shutdown.get("process_exited") is True and shutdown.get("ports_released") is True
        and shutdown.get("loose_files_restored") is True and not shutdown.get("residual_pids")
        and not shutdown.get("residual_ports") and not report.get("shutdown_failure")
        and not report.get("physical_restore_failure")
        and (not (report.get("source") or {}).get("restore_files")
             or report.get("previous_physical_backend_restored") is True))
    model = report.get("model_result") or {}
    counts, terminal, roles = model.get("counts") or {}, model.get("terminal") or {}, model.get("roles") or {}
    counts_available = isinstance(model.get("counts"), dict)
    ack, observed = counts.get("acknowledged", 0), counts.get("native_changes_observed", 0)
    if nonnegative_integer(ack):
        result["acknowledgements"] = ack
        result["acknowledgements_known"] = counts_available
    else:
        errors.append("invalid ACK count")
    if nonnegative_integer(observed):
        result["native_changes_observed"] = observed
        result["native_changes_observed_known"] = counts_available
    else:
        errors.append("invalid observed-change count")
    result["native_model_effects_all_verified"] = terminal.get("native_model_effects_all_verified") is True
    if report.get("stage") != "natural_terminal" or returncode != 0 or report.get("failure"):
        return result
    if (model.get("schema") != "finite_model_native_match_v1" or model.get("no_native_own_AI") is not True
            or roles != report.get("roles") or roles.get("model_team") not in (1, 2)
            or roles.get("enemy_team") not in (1, 2) or roles["model_team"] == roles["enemy_team"]):
        errors.append("model-controlled role receipt missing/inconsistent")
    if (terminal.get("natural_model_game_qualified") is not True
            or terminal.get("terminal_reason") != "natural"
            or terminal.get("winner_source") not in ("scar_ccm_winning_team", "scar_vp_tickers")
            or terminal.get("winner_team") not in (1, 2)
            or not nonnegative_integer(counts.get("sampled_frames")) or counts.get("sampled_frames", 0) <= 0
            or terminal.get("model_command_acknowledgements") != ack):
        errors.append("natural result/frame/ACK receipt missing/inconsistent")
    if expected_checkpoint_sha is not None and report.get("checkpoint_sha256") != expected_checkpoint_sha:
        errors.append("actual loaded checkpoint SHA differs from requested binding")
    if errors:
        return result
    winner = terminal["winner_team"]
    win = winner == roles["model_team"] and ack > 0
    loss = winner == roles["enemy_team"]
    unattributed = winner == roles["model_team"] and ack == 0
    if (terminal.get("model_win") is not win or terminal.get("model_loss") is not loss
            or terminal.get("unattributed_native_win") is not unattributed):
        errors.append("winner classification disagrees with recorded roles/ACK")
        return result
    result.update(natural_game=True, model_win=win, model_loss=loss, unattributed_native_win=unattributed)
    return result


def read_result(job, checkpoint, expected_checkpoint_sha):
    """Only the new attempt named by this wrapper's final stdout is eligible."""
    path = Path(job["stdout_path"])
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        start = max(0, size - STDOUT_TAIL_LIMIT)
        stream.seek(start)
        tail = stream.read(STDOUT_TAIL_LIMIT)
    if start:
        tail = tail.partition(b"\n")[2]  # Do not parse a truncated first line.
    references = []
    for line in tail.decode("utf-8", errors="replace").splitlines():
        try:
            value = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and isinstance(value.get("report"), str) and "stage" in value:
            references.append(value)
    if len(references) != 1:
        raise ValueError("unique final matcher stdout REPORT reference missing")
    report_path = Path(references[0]["report"]).resolve()
    match_root = (DATA / "evaluation" / f"match_{job['match_id']:02d}").resolve()
    if (report_path.name != "REPORT.json" or report_path.parent.parent != match_root
            or not report_path.parent.name.startswith("attempt_")
            or report_path.parent.name in job["preexisting_attempt_names"]):
        raise ValueError("REPORT is not this newly launched match attempt")
    with report_path.open("rb") as stream:
        raw = stream.read(REPORT_LIMIT + 1)
    if len(raw) > REPORT_LIMIT:
        raise ValueError("REPORT exceeds finite metadata cap")
    report = json.loads(raw)
    if references[0].get("stage") != report.get("stage"):
        raise ValueError("stdout and final REPORT stage disagree")
    job.update(report_path=str(report_path), report_sha256=hashlib.sha256(raw).hexdigest(),
               matcher_stage=report.get("stage"), matcher_failure=report.get("failure"),
               checkpoint_sha256=report.get("checkpoint_sha256"), shutdown=report.get("shutdown"),
               shutdown_failure=report.get("shutdown_failure"), physical_restore_failure=report.get("physical_restore_failure"))
    return classify(report, job["returncode"], job["match_id"], job["lane"], checkpoint, expected_checkpoint_sha)


def aggregate(jobs, pending, active, *, started, status, reason=None):
    completed = [job for job in jobs if job.get("state") == "completed"]
    qualifications = [job.get("qualification") or {} for job in completed]
    natural = sum(q.get("natural_game") is True for q in qualifications)
    wins = sum(q.get("model_win") is True for q in qualifications)
    return dict(schema="finite_ten_model_games_batch_v1", status=status, reason=reason,
                started_at=started, recorded_at=time.time(), planned_match_ids=list(range(1, 11)),
                launched_match_ids=[j["match_id"] for j in jobs], unlaunched_match_ids=list(pending),
                active_wrapper_pids=[item["process"].pid for item in active.values()],
                attempts=len(jobs), completed_wrappers=len(completed), naturalgames=natural,
                wins=wins, losses=sum(q.get("model_loss") is True for q in qualifications),
                unattributed_native_wins=sum(q.get("unattributed_native_win") is True for q in qualifications),
                win_rate=wins / natural if natural else None,
                startupfailures=sum(q.get("startup_failure") is True for q in qualifications),
                wrapper_launch_failures=sum(j.get("state") == "launch_failed" for j in jobs),
                unqualified_completed_wrappers=sum(q.get("natural_game") is not True for q in qualifications),
                acknowledgements=sum(q.get("acknowledgements", 0) for q in qualifications
                                     if q.get("acknowledgements_known") is True),
                acknowledgements_unknown_match_ids=[j["match_id"] for j in completed
                    if (j.get("qualification") or {}).get("acknowledgements_known") is not True],
                native_changes_observed=sum(q.get("native_changes_observed", 0) for q in qualifications
                                            if q.get("native_changes_observed_known") is True),
                native_changes_unknown_match_ids=[j["match_id"] for j in completed
                    if (j.get("qualification") or {}).get("native_changes_observed_known") is not True],
                native_effect_flags=[dict(match_id=j["match_id"],
                    all_effects_verified=(j.get("qualification") or {}).get("native_model_effects_all_verified", False))
                    for j in completed],
                cleanup_incomplete_match_ids=[j["match_id"] for j in completed
                    if (j.get("qualification") or {}).get("cleanup_complete") is not True],
                matches=jobs, actual_native_16x_proved=False,
                effect_scope="ACK != independently verified native effect; native changes are separately recorded",
                retry_policy="one official CLI invocation per match ID; no batch retries",
                cleanup_policy="each matcher owns game shutdown; batch never kills or terminates wrappers/native processes")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--execute-ten-games", action="store_true", help="explicit root authorization to launch this finite batch")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--checkpoint-sha256", help="optional accepted checkpoint SHA, checked against final loaded-state REPORT")
    result.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    result.add_argument("--lanes", type=int, choices=range(1, 9), default=8)
    result.add_argument("--wall-seconds", type=float, default=1800.0, help="original per-match gameplay budget, at most 3600 seconds")
    result.add_argument("--frontend-settle-seconds", type=float, default=30.0)
    result.add_argument("--batch-wall-seconds", type=float, default=None,
                        help="finite outer observation budget; expiry stops launching and reports live wrappers without killing them")
    result.add_argument("--reuse-private-profile", action="store_true")
    result.add_argument("--legacy-hidden-window", action="store_true")
    result.add_argument("--reuse-previous-instance", action="store_true")
    result.add_argument("--native-network-candidate", type=Path)
    result.add_argument("--native-network-candidate-sha256")
    result.add_argument("--headless-runtime", action="store_true",
                        help="pass the root-owned headless option only when present in the official matcher source")
    result.add_argument("--output", type=Path, help="new exclusive batch metadata directory; default is a unique trial/evaluation directory")
    return result


def main():
    arguments = parser(); args = arguments.parse_args()
    if not args.execute_ten_games:
        arguments.error("SOURCE-only default: --execute-ten-games must be explicitly authorized by root")
    if os.name != "nt":
        arguments.error("Windows CREATE_NO_WINDOW is required")
    if not math.isfinite(args.wall_seconds) or not 0 < args.wall_seconds <= 3600:
        arguments.error("--wall-seconds must be finite and in (0,3600]")
    if not math.isfinite(args.frontend_settle_seconds) or not 0 <= args.frontend_settle_seconds <= 60:
        arguments.error("--frontend-settle-seconds must be in [0,60]")
    if args.checkpoint_sha256 is not None and (len(args.checkpoint_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.checkpoint_sha256)):
        arguments.error("--checkpoint-sha256 must be lowercase 64-hex")
    if (args.native_network_candidate is None) != (args.native_network_candidate_sha256 is None):
        arguments.error("native network candidate path and SHA must be supplied together")
    if args.native_network_candidate_sha256 is not None and (
            len(args.native_network_candidate_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.native_network_candidate_sha256)):
        arguments.error("native network candidate SHA must be lowercase 64-hex")
    waves = math.ceil(10 / args.lanes)
    budget = args.batch_wall_seconds if args.batch_wall_seconds is not None else waves * (args.wall_seconds + 750) + 120
    if not math.isfinite(budget) or budget <= 0:
        arguments.error("--batch-wall-seconds must be positive and finite")
    checkpoint = args.checkpoint.resolve(strict=True)
    entry_source = ENTRY.read_bytes()
    entry_source_sha = hashlib.sha256(entry_source).hexdigest()
    cli_flags = {arg.value for node in ast.walk(ast.parse(entry_source))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "add_argument"
                 for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
    if args.headless_runtime and "--headless-runtime" not in cli_flags:
        arguments.error("official matcher does not yet implement --headless-runtime; no match was launched")
    if args.native_network_candidate is not None and not {
            "--native-network-candidate", "--native-network-candidate-sha256"}.issubset(cli_flags):
        arguments.error("official matcher does not implement both native-network candidate options")
    output = args.output or (DATA / "evaluation" / ("batch_ten_" + uuid.uuid4().hex))
    output.mkdir(parents=True, exist_ok=False)
    pending, jobs, active = list(range(1, 11)), [], {}
    available = list(range(args.lanes))
    started, monotonic_start = time.time(), time.monotonic()
    status, reason, returncode = "RUNNING", None, 3
    summary_path = output / "BATCH_SUMMARY.json"
    def persist():
        value = aggregate(jobs, pending, active, started=started, status=status, reason=reason)
        value.update(entry_path=str(ENTRY), entry_sha256=entry_source_sha,
                     batch_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     checkpoint=str(checkpoint), expected_checkpoint_sha256=args.checkpoint_sha256,
                     native_network_candidate=str(args.native_network_candidate) if args.native_network_candidate is not None else None,
                     native_network_candidate_sha256=args.native_network_candidate_sha256,
                     native_network_change_success_proved=False, headless_runtime_requested=args.headless_runtime,
                     maximum_concurrent_wrappers=args.lanes, batch_wall_seconds=budget,
                     per_match_gameplay_wall_seconds=args.wall_seconds)
        save(summary_path, value)
    try:
        persist()
        while pending or active:
            if time.monotonic() - monotonic_start >= budget:
                status, reason = "PARTIAL_OUTER_BUDGET", "finite outer observation budget reached; live matchers retain responsibility for owned shutdown"
                break
            while pending and available:
                if time.monotonic() - monotonic_start >= budget:
                    break
                if hashlib.sha256(ENTRY.read_bytes()).hexdigest() != entry_source_sha:
                    raise ValueError("official match entry changed during batch; remaining games were not launched")
                lane, match_id = available.pop(0), pending.pop(0)
                match_root = DATA / "evaluation" / f"match_{match_id:02d}"
                old_attempts = sorted(p.name for p in match_root.glob("attempt_*") if p.is_dir())
                command = [sys.executable, "-B", str(ENTRY), "--lane", str(lane), "--match-id", str(match_id),
                           "--checkpoint", str(checkpoint), "--device", args.device,
                           "--wall-seconds", str(args.wall_seconds), "--frontend-settle-seconds", str(args.frontend_settle_seconds)]
                for name in ("reuse_private_profile", "legacy_hidden_window", "reuse_previous_instance", "headless_runtime"):
                    if getattr(args, name):
                        command.append("--" + name.replace("_", "-"))
                if args.native_network_candidate is not None:
                    command.extend(("--native-network-candidate", str(args.native_network_candidate.resolve()),
                                    "--native-network-candidate-sha256", args.native_network_candidate_sha256))
                job = dict(match_id=match_id, lane=lane, argv=command, started_at=time.time(),
                           state="launching", preexisting_attempt_names=old_attempts,
                           stdout_path=str(output / f"match_{match_id:02d}.stdout.log"),
                           stderr_path=str(output / f"match_{match_id:02d}.stderr.log"))
                jobs.append(job); persist()  # Invocation identity recorded before creating a child.
                stdout = stderr = None
                try:
                    stdout = Path(job["stdout_path"]).open("xb")
                    stderr = Path(job["stderr_path"]).open("xb")
                    process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                                               creationflags=subprocess.CREATE_NO_WINDOW)
                except OSError as exc:
                    if stdout is not None: stdout.close()
                    if stderr is not None: stderr.close()
                    job.update(state="launch_failed", failure=f"{type(exc).__name__}: {exc}")
                    available.append(lane)  # Popen did not return an owned wrapper handle.
                    persist()
                    continue
                job.update(state="running", wrapper_pid=process.pid)
                active[lane] = dict(process=process, stdout=stdout, stderr=stderr, job=job)
                persist()
            if pending and not active and not available:
                status, reason = "PARTIAL_NO_CLEAN_LANE", "no lane has complete matcher-owned cleanup evidence; remaining games were not launched"
                break
            for lane, item in list(active.items()):
                code = item["process"].poll()
                if code is None:
                    continue
                item["process"].wait()  # Retained Popen handle proves this wrapper's return.
                item["stdout"].close(); item["stderr"].close()
                job = item["job"]
                job.update(state="completed", returncode=code, observed_return_at=time.time())
                try:
                    job["qualification"] = read_result(job, checkpoint, args.checkpoint_sha256)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    job.update(result_read_failure=f"{type(exc).__name__}: {exc}",
                               qualification={"natural_game": False, "cleanup_complete": False})
                del active[lane]
                if job["qualification"].get("cleanup_complete") is True:
                    available.append(lane)
                persist()
            if pending or active:
                time.sleep(0.25)
        else:
            incomplete = [j for j in jobs if j.get("state") == "completed"
                          and (j.get("qualification") or {}).get("cleanup_complete") is not True]
            if incomplete:
                status, reason = "PARTIAL_CLEANUP", "all planned attempts returned, but one or more owned native cleanups are unproved"
            else:
                status = "COMPLETE_TEN_ATTEMPTS"
                returncode = 0  # Attempts closed, not necessarily ten natural games or a win.
    except KeyboardInterrupt:
        status, reason, returncode = "PARTIAL_INTERRUPTED", "batch interrupted; no child/native kill was issued; matchers retain owned shutdown", 130
    except Exception as exc:
        status, reason = "PARTIAL_ERROR", f"{type(exc).__name__}: {exc}"
    finally:
        # Do not terminate a wrapper and strand its native game. A live wrapper
        # keeps its inherited log handles and executes its own finally/shutdown.
        for item in active.values():
            item["job"]["cleanup_pending_root_attention"] = True
        try:
            persist()
        finally:
            for item in active.values():
                item["stdout"].close(); item["stderr"].close()
    print(json.dumps({"summary": str(summary_path), "status": status, "reason": reason,
                      "active_wrapper_pids": [item["process"].pid for item in active.values()]}, ensure_ascii=False), flush=True)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
