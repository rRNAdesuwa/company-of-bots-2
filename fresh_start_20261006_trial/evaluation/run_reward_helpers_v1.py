"""Private reward cohort helpers; copied pure/result functions, no launch entry."""
from pathlib import Path
import hashlib
import json
import time
DATA = Path("F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial")
REPORT_SCHEMA = "finite_soviet_reward_v1_model_trial_match_entry"
REPORT_LIMIT = 5 * 1024 * 1024
STDOUT_TAIL_LIMIT = 512 * 1024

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
    if (model.get("schema") != "finite_model_native_reward_match_v1" or model.get("no_native_own_AI") is not True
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

def read_result(job, checkpoint, expected_checkpoint_sha, cohort_output):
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
    match_root = (Path(cohort_output) / f"match_{job['match_id']:02d}").resolve()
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
    model = report.get("model_result") or {}
    # Reported references only; no trajectory payload read or training acceptance.
    refs = {key: model[key] for key in model if "trajectory" in key.casefold()}
    refs.update({"report." + key: report[key] for key in report if "trajectory" in key.casefold()})
    job.update(trajectory_metadata_references=refs, trajectory_references_reported=bool(refs),
               trajectory_scope="final REPORT paths/metadata only; payload unverified here")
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
