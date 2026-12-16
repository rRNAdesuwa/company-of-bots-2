"""Multi-worker direct-on-engine Online PPO Trainer & Parallel Evaluator for CoH2 Native Gym.

Runs N parallel pruned Coh2Battle.exe workers (zero-copy .sga pool on F:, ~1.1 GB RAM/worker,
~318-450 full 500-VP real CoH2 matches/hour), collects atomic binary `.traj` rollouts,
executes exact-gradient C11 PPO+GAE+SwitchMoE updates (`native_ppo_update.exe --delete`),
and deletes consumed trajectories immediately after each update (zero disk growth).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import time

REPO = Path(r"E:\work\Programming\Promoter_Game_training")
WORKER_SCRIPT = REPO / "coh2_native_gym" / "worker_loop.py"
PPO_EXE = REPO / "coh2_native_gym" / "native_ppo_update.exe"

DEFAULT_MAPS = [
    "across_the_rhine_2v2",
    "arnhem_checkpoint",
    "crossing_in_the_woods",
    "angoville",
    "crossroads",
    "caen",
    "bayeux",
    "novgorod_outskirts",
]

_STOP = False


def _on_signal(signum, frame):
    global _STOP
    _STOP = True


def spawn_worker(
    wid: int,
    worker_tag: str,
    faction: str,
    diff: int,
    map_id: str,
    map_idx: int,
    model_path: Path,
    traj_dir: Path,
    run_dir: Path,
    stop_file: Path,
    max_episodes: int,
    tickets: int,
    burst: int,
    explore: int,
    temp_mac: float,
    temp_mic: float,
    temp_pt: float,
    temp_gate: float,
    summary_out: Path | None = None,
    german_1v1: bool = False,
    selfplay_german: Path | None = None,
    archive_replays: bool = False,
    export_playback: bool = False,
    tactical: list[str] | None = None,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        str(WORKER_SCRIPT),
        "--worker-id", str(wid),
        "--worker-tag", worker_tag,
        "--faction", faction,
        "--diff", str(diff),
        "--map", map_id,
        "--map-idx", str(map_idx),
        "--model", str(model_path),
        "--traj-dir", str(traj_dir),
        "--run-dir", str(run_dir),
        "--stop-file", str(stop_file),
        "--max-episodes", str(max_episodes),
        "--tickets", str(tickets),
        "--burst", str(burst),
        "--explore", str(explore),
        "--temp-mac", str(temp_mac),
        "--temp-mic", str(temp_mic),
        "--temp-pt", str(temp_pt),
        "--temp-gate", str(temp_gate),
    ]
    if selfplay_german:
        cmd += ["--selfplay-german", str(selfplay_german)]
    if tactical:
        cmd += tactical
    if german_1v1:
        cmd.append("--german-1v1")
    if summary_out is not None:
        cmd += ["--summary-out", str(summary_out)]
    if archive_replays:
        cmd.append("--archive-replays")
    if export_playback:
        cmd.append("--export-playback")
    log_path = run_dir / f"worker_w{wid:02d}.stdout.log"
    with log_path.open("a", encoding="utf-8") as lf:
        return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)


def parse_ppo_line(line: str) -> dict | None:
    # [NATIVE-PPO gen=1551 fac=SOV eps=32] WR= 62.5% (20W/12L/0D) dVP=+112.3 sec=840 K/L=8.1/4.2 VK=1.5 B=3.1 U=18.2 T3=88% T4=50% MT=1.25 cmd=41200/80 rew=+0.842 | ep=3 KL(m=0.0041,i=0.0032,p=0.0004)
    m = re.search(
        r"gen=(\d+)\s+fac=(\w+)\s+eps=(\d+)\]\s+WR=\s*([\d.]+)%\s+\((\d+)W/(\d+)L/(\d+)D\)\s+"
        r"dVP=\s*([+-]?\d+(?:\.\d+)?)\s+sec=([\d.]+)\s+K/L=([\d.]+)/([\d.]+)\s+VK=([\d.]+)\s+"
        r"B=([\d.]+)\s+U=([\d.]+)\s+T3=([\d.]+)%\s+T4=([\d.]+)%\s+MT=([\d.]+)\s+"
        r"cmd=(\d+)/(\d+)\s+rew=([+\-\d.]+)\s+\|\s+ep=(\d+)\s+KL\(m=([\d.]+),i=([\d.]+),p=([\d.]+)(?:,g=([\d.]+))?\)",
        line,
    )
    if not m:
        return None
    return {
        "gen": int(m.group(1)), "fac": m.group(2), "eps": int(m.group(3)),
        "wr": float(m.group(4)), "wins": int(m.group(5)), "losses": int(m.group(6)), "draws": int(m.group(7)),
        "dvp": float(m.group(8)), "sec": float(m.group(9)),
        "k": float(m.group(10)), "l": float(m.group(11)), "vk": float(m.group(12)),
        "bldg": float(m.group(13)), "units": float(m.group(14)),
        "t3_pct": float(m.group(15)), "t4_pct": float(m.group(16)), "mt": float(m.group(17)),
        "cmd_ok": int(m.group(18)), "cmd_fail": int(m.group(19)),
        "rew": float(m.group(20)), "epochs": int(m.group(21)),
        "kl_m": float(m.group(22)), "kl_i": float(m.group(23)), "kl_p": float(m.group(24)), "kl_g": float(m.group(25)) if m.group(25) else None,
    }


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval", "selfplay"], default="train")
    ap.add_argument("--archive-replays", action="store_true", help="Eval only: archive each native replay under --out-dir")
    ap.add_argument("--export-playback", action="store_true", help="Also copy eval replays to Documents")
    ap.add_argument("--faction", choices=["soviet", "german"])
    ap.add_argument("--diff", type=int, choices=range(4), default=2, help="0=Easy, 1=Standard, 2=Hard, 3=Expert")
    ap.add_argument("--german-1v1", action="store_true",
                    help="Two slots, local German player vs Soviet AI. Requires --reuse-archives")
    ap.add_argument("--legacy-german-eval", action="store_true",
                    help="Reproduce the historical symmetric AI-slot resource rates for frozen comparisons only")
    ap.add_argument("--init-model", type=Path)
    ap.add_argument("--init-soviet", type=Path)
    ap.add_argument("--init-german", type=Path)
    ap.add_argument("--freeze", action="store_true", help="Deterministic selfplay, no PPO")
    ap.add_argument("--history-prob", type=float, default=.25, help="PFSP fraction of workers after the first batch")
    ap.add_argument("--history-size", type=int, default=8)
    ap.add_argument("--history-seed", type=int, default=42)
    ap.add_argument("--update-schedule", choices=("both","alternate"), default="both")
    ap.add_argument("--expert-mix-workers", type=int, default=0,
                    help="Even number of selfplay training workers split equally between both expert AI matchups")
    ap.add_argument("--anchor-every", type=int, default=0, help="Every N updates evaluate each policy vs expert AI")
    ap.add_argument("--anchor-eps-per-worker", type=int, default=1)
    ap.add_argument("--anchor-min-wins", type=int, default=0, help="Minimum expert wins per faction")
    ap.add_argument("--anchor-min-wins-soviet", type=int, help="Override the Soviet expert win floor")
    ap.add_argument("--anchor-min-wins-german", type=int, help="Override the German expert win floor")
    ap.add_argument("--anchor-rollback", action="store_true",
                    help="Restore failing sides to their best accepted weights and Adam, or their initial weights")
    ap.add_argument("--duplex-mode", choices=["shadow"])
    ap.add_argument("--duplex-mja", type=Path)
    ap.add_argument("--duplex-input", type=Path, help="Local UTF-8 append-only inbox, one utterance per line")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--worker-offset", type=int, default=0)
    ap.add_argument("--worker-tag", type=str, default="train")
    ap.add_argument("--maps", type=str)
    ap.add_argument("--tickets", type=int, default=500)
    ap.add_argument("--burst", type=int, choices=[8], default=8)
    ap.add_argument("--batch-eps", type=int)
    ap.add_argument("--sync-batches", action="store_true", help="Equal completed games per worker and no generation lag")
    ap.add_argument("--min-batch-wins", type=int, default=0,
                    help="Stop before PPO if the complete synchronous batch has fewer wins (0 disables)")
    ap.add_argument("--reuse-archives", "--isolated-stage", dest="isolated_stage", action="store_true",
                    help="Private gym workers sharing the existing F: SGA files via directory junctions")
    ap.add_argument("--anneal-iters", type=int, default=0, help="Linearly decay temperatures over this many updates")
    ap.add_argument("--temp-end-ratio", type=float, default=0.70)
    ap.add_argument("--iters", type=int, default=25, help="PPO iterations in train mode (0 = unlimited)")
    ap.add_argument("--eval-eps-per-worker", type=int, default=2)
    ap.add_argument("--sample-eval", action="store_true", help="Sample a frozen policy for temperature comparisons only")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.00025)
    ap.add_argument("--lr-mac-mult", type=float, default=0.50)
    ap.add_argument("--lr-mic-mult", type=float, default=1.5)
    ap.add_argument("--lr-pt-mult", type=float, default=5.0)
    ap.add_argument("--lr-gate-mult", type=float, default=0.5)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--target-kl", type=float, default=0.,
                    help="Stop each actor block independently at this KL below 0.025 (0 disables)")
    ap.add_argument("--entropy-temp", type=float, default=0.,
                    help="Minimum temperature for macro, micro and point entropy gradients only")
    ap.add_argument("--temp-mac", type=float, default=0.65)
    ap.add_argument("--temp-mic", type=float, default=0.50)
    ap.add_argument("--temp-pt", type=float, default=0.60)
    ap.add_argument("--temp-gate", type=float, default=0.35)
    ap.add_argument("--stagger-s", type=float, default=2.5)
    ap.add_argument("--tactical-branch", action="store_true")
    ap.add_argument("--tactical-r3", action="store_true",
                    help="P4: balanced mask families and symmetric 20 s own-squad loss credit")
    ap.add_argument("--tactical-soviet", type=Path)
    ap.add_argument("--tactical-german", type=Path)
    ap.add_argument("--tactical-seed", type=int, default=42)
    ap.add_argument("--tactical-temp", type=float, default=3.)
    ap.add_argument("--tactical-lr", type=float, default=.003)
    ap.add_argument("--tactical-clip", type=float, default=.2)
    ap.add_argument("--tactical-ent", type=float, default=.003)
    ap.add_argument("--tactical-kl", type=float, default=.012)
    args = ap.parse_args()
    args.archive_replays |= args.export_playback
    if args.archive_replays and args.mode != "eval":
        ap.error("Replay export is for evaluation only")
    for key in ("SELFPLAY", "SHADOW_QUEUE", "DUPLEX_SINGLE", "DUPLEX_MJA", "DUPLEX_INPUT", "LEGACY_EVAL"):
        os.environ.pop("COH2_GYM_" + key, None)
    pair = args.mode == "selfplay"
    if args.tactical_branch:
        import tactical_branch
        tactical_branch.configure(args, ap)
    elif args.tactical_soviet or args.tactical_german or args.tactical_r3:
        ap.error("sidecars require --tactical-branch")
    if args.maps is None:
        args.maps = ",".join(DEFAULT_MAPS) if pair else DEFAULT_MAPS[0]
    if args.batch_eps is None:
        args.batch_eps = args.workers * 2 if pair else 32
    thresholds = [args.anchor_min_wins, args.anchor_min_wins_soviet, args.anchor_min_wins_german]
    if (args.expert_mix_workers < 0 or args.expert_mix_workers % 2 or
            (args.expert_mix_workers and (not pair or args.freeze or args.expert_mix_workers >= args.workers))):
        ap.error("expert-mix-workers needs an even split and at least one selfplay training worker")
    if (args.anchor_eps_per_worker < 1 or
            any(n is not None and not 0 <= n <= args.workers * args.anchor_eps_per_worker for n in thresholds)
            or ((args.anchor_rollback or args.anchor_eps_per_worker != 1 or any(thresholds))
                and not args.anchor_every)
            or (args.anchor_every and (not pair or args.freeze))):
        ap.error("anchors require selfplay training, a positive interval and feasible win floors")
    if pair:
        if (not args.init_soviet or not args.init_german or args.init_model or args.faction
                or (args.sample_eval and not (args.tactical_branch and args.freeze))
                or args.german_1v1 or args.legacy_german_eval or args.tickets != 500
                or not args.isolated_stage):
            ap.error("selfplay needs --init-soviet, --init-german, --reuse-archives and two standard 500-ticket slots")
        if (not 0 <= args.history_prob <= 1 or args.history_size < 1 or args.anchor_every < 0
                or args.iters < 0 or args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0
                or not math.isfinite(args.ent) or args.ent < 0 or args.worker_offset < 0):
            ap.error("invalid selfplay, anchor or optimizer settings")
        args.faction, args.diff, args.sync_batches = "soviet", 3, not args.freeze
    elif (not args.init_model or not args.faction or args.init_german or args.init_soviet
          or args.freeze or args.anchor_every or args.anchor_min_wins):
        ap.error("train/eval require --init-model and --faction without selfplay options")
    if args.duplex_mode or args.duplex_mja or args.duplex_input:
        if (not args.duplex_mode or not args.duplex_mja or args.faction != "soviet"
                or not args.duplex_mja.is_file()):
            ap.error("Phase 3 requires --duplex-mja FILE --duplex-mode shadow on the Soviet policy")
        os.environ["COH2_GYM_DUPLEX_MJA"] = str(args.duplex_mja.resolve())
        if args.workers == 1:
            os.environ["COH2_GYM_DUPLEX_SINGLE"] = "1"
        if args.duplex_input:
            os.environ["COH2_GYM_DUPLEX_INPUT"] = str(args.duplex_input.resolve())
    if args.german_1v1 and (args.faction != "german" or not args.isolated_stage or args.legacy_german_eval):
        ap.error("--german-1v1 requires isolated German workers without legacy resource rates")
    if args.legacy_german_eval:
        if args.mode != "eval" or args.faction != "german" or args.sample_eval:
            ap.error("legacy slots require a deterministic German evaluation")
        os.environ["COH2_GYM_LEGACY_EVAL"] = "1"
    if args.workers < 1 or args.batch_eps < 1 or args.eval_eps_per_worker < 1:
        ap.error("workers, batch-eps and eval-eps-per-worker must be positive")
    if args.sync_batches and (args.batch_eps % args.workers or args.batch_eps > 3 * args.workers):
        ap.error("sync-batches requires 1 to 3 episodes per worker and an equal split")
    if args.expert_mix_workers and args.min_batch_wins > (
            args.workers - args.expert_mix_workers // 2) * (args.batch_eps // args.workers):
        ap.error("min-batch-wins exceeds the maximum trainable episodes per faction")
    if not 0 <= args.min_batch_wins <= args.batch_eps or (
        args.min_batch_wins and (args.mode not in ("train", "selfplay") or not args.sync_batches)
    ):
        ap.error("min-batch-wins must be 0 or a valid synchronous training batch threshold")
    if not all(math.isfinite(t) and t >= 0 for t in (
        args.lr_mac_mult, args.lr_mic_mult, args.lr_pt_mult, args.lr_gate_mult
    )):
        ap.error("actor learning-rate multipliers must be finite and nonnegative")
    if not (0 <= args.target_kl < 0.025 and math.isfinite(args.entropy_temp) and args.entropy_temp >= 0):
        ap.error("target-kl must be in [0,0.025) and entropy-temp must be finite and nonnegative")
    if args.anneal_iters < 0 or not (0 < args.temp_end_ratio <= 1) or not all(
        math.isfinite(t) and t >= 0.05 for t in (args.temp_mac, args.temp_mic, args.temp_pt, args.temp_gate)
    ):
        ap.error("invalid temperature schedule")

    if not any(m.strip() for m in args.maps.split(",")):
        ap.error("at least one map is required")
    if args.isolated_stage:
        from isolated_stage import private_archive_pool
        options = {"preserve_on_error": True} if args.archive_replays else {}
        with private_archive_pool(human=args.faction == "soviet" or args.german_1v1, **options):
            if pair:
                import selfplay
                return selfplay.run(args, sys.modules[__name__])
            if args.tactical_branch:
                return tactical_branch.run(args, sys.modules[__name__])
            return run(args)
    return run(args)


def batch_wins(paths: list[Path], faction: str, diff: int) -> int:
    """Read fixed V4 identity fields before any model or optimizer write."""
    count = 0
    for path in paths:
        with path.open("rb") as f:
            header = f.read(16)
        if len(header) != 16:
            raise ValueError(f"Truncated trajectory header in {path}")
        magic, team, level, result = struct.unpack("<Iiii", header)
        if (magic, team, level) != (0x47594D34, int(faction == "german"), diff) or result not in (-1, 0, 1):
            raise ValueError(f"Invalid V4 identity or result in {path}")
        count += result == 1
    return count


def run(args: argparse.Namespace) -> int:
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / ("eval_runs" if args.mode == "eval" else "train_runs")
    run_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = out_dir / "trajs"
    traj_dir.mkdir(parents=True, exist_ok=True)
    stop_file = out_dir / "STOP_TRAIN"
    if stop_file.exists():
        stop_file.unlink()

    model_name = "soviet_lnn_moe.bin" if args.faction == "soviet" else "ostheer_lnn_moe.bin"
    live_model = out_dir / model_name
    best_model = out_dir / f"best_{model_name}"
    opt_path = out_dir / f"{model_name}.opt"

    if args.mode == "train":
        if not live_model.exists():
            shutil.copy2(args.init_model, live_model)
            shutil.copy2(args.init_model, best_model)
        # Clean any stale trajectories from interrupted runs
        for p in traj_dir.glob("*.traj*"):
            try:
                p.unlink()
            except OSError:
                pass
    else:
        live_model = args.init_model.resolve()

    map_list = [m.strip() for m in args.maps.split(",") if m.strip()]
    sync = args.mode == "train" and args.sync_batches
    explore = int(args.mode == "train" or args.sample_eval)
    max_eps = 0 if args.mode == "train" else args.eval_eps_per_worker
    if sync:
        max_eps = args.batch_eps // args.workers
    os.environ.pop("COH2_GYM_ANNEAL", None)
    if args.mode == "train" and args.anneal_iters:
        with live_model.open("rb") as f:
            start_gen = struct.unpack("<16sii", f.read(24))[2]
        os.environ["COH2_GYM_ANNEAL"] = f"{start_gen},{args.anneal_iters},{args.temp_end_ratio}"

    procs: dict[int, tuple[subprocess.Popen, str, int]] = {}
    summary_paths: dict[int, Path] = {}

    t_start = time.perf_counter()
    print(
        f"[NATIVE-{args.mode.upper()}] fac={args.faction} diff={args.diff} workers={args.workers} "
        f"maps={map_list} tickets={args.tickets} model={live_model}",
        flush=True,
    )

    csv_f = None
    try:
        for i in range(args.workers):
            wid = args.worker_offset + i
            mid = map_list[i % len(map_list)]
            midx = i % len(map_list)
            s_out = (run_dir / f"eval_summary_w{wid:02d}.json") if args.mode == "eval" else None
            if s_out is not None:
                s_out.unlink(missing_ok=True)
                summary_paths[wid] = s_out
            p = spawn_worker(
                wid=wid, worker_tag=args.worker_tag, faction=args.faction, diff=args.diff,
                map_id=mid, map_idx=midx, model_path=live_model, traj_dir=traj_dir,
                run_dir=run_dir, stop_file=stop_file, max_episodes=max_eps,
                tickets=args.tickets, burst=args.burst, explore=explore,
                temp_mac=args.temp_mac, temp_mic=args.temp_mic,
                temp_pt=args.temp_pt, temp_gate=args.temp_gate,
                summary_out=s_out, german_1v1=args.german_1v1,
                **({"archive_replays": True, "export_playback": args.export_playback}
                   if args.archive_replays else {}),
            )
            procs[wid] = (p, mid, midx)
            if i + 1 < args.workers:
                time.sleep(args.stagger_s)

        if args.mode == "eval":
            while any(p.poll() is None for p, _, _ in procs.values()):
                if _STOP or stop_file.exists():
                    break
                time.sleep(1.0)
            all_eps = []
            all_gym = []
            codes = {wid: p.poll() for wid, (p, _, _) in procs.items()}
            for wid, sp in sorted(summary_paths.items()):
                if sp.exists():
                    data = json.loads(sp.read_text(encoding="utf-8"))
                    all_eps.extend(data.get("episodes", []))
                    all_gym.extend(data.get("gym_ep_ends", []))
            # Clean eval trajs immediately
            for p in traj_dir.glob("*.traj*"):
                try:
                    p.unlink()
                except OSError:
                    pass
            wins = sum(1 for e in all_eps if e.get("won"))
            tot = len(all_eps)
            wr = (100.0 * wins / tot) if tot else 0.0
            summary = {
                "faction": args.faction, "diff": args.diff, "model": str(live_model),
                "explore": explore, "returncodes": codes, "rc3": sum(rc == 3 for rc in codes.values()),
                "maps": map_list, "total": tot, "wins": wins, "wr_pct": round(wr, 2),
                "episodes": all_eps, "gym_ep_ends": all_gym,
            }
            (out_dir / f"eval_{args.faction}_d{args.diff}.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            if any(rc != 0 for rc in codes.values()) or tot != args.workers * max_eps or len(all_gym) != tot:
                raise RuntimeError(f"Incomplete evaluation: workers={codes} episodes={tot} ends={len(all_gym)}")
            print(f"\n[EVAL DONE] fac={args.faction} diff={args.diff} WR={wr:.1f}% ({wins}/{tot}) rc3=0", flush=True)
            for ln in all_gym:
                print(" ", ln, flush=True)
            return 0

        # Online PPO Training Loop!
        csv_path = out_dir / "metrics.csv"
        csv_exists = csv_path.exists() and csv_path.stat().st_size > 0
        # Preserve the column count when resuming a pre-gate metrics file.
        gate_columns = ["kl_g"]
        if csv_exists:
            with csv_path.open(newline="", encoding="utf-8-sig") as previous:
                if "kl_g" not in next(csv.reader(previous)):
                    gate_columns = []
        csv_f = csv_path.open("a", newline="", encoding="utf-8")
        writer = csv.DictWriter(
            csv_f,
            fieldnames=[
                "ts", "iter", "gen", "fac", "diff", "eps", "wr", "wins", "losses", "draws",
                "dvp", "sec", "k", "l", "vk", "bldg", "units", "t3_pct", "t4_pct", "mt",
                "cmd_ok", "cmd_fail", "rew", "epochs", "kl_m", "kl_i", "kl_p", "m_per_hr", *gate_columns,
            ],
        )
        if not csv_exists:
            writer.writeheader()
            csv_f.flush()

        it = 0
        best_score = float("-inf")
        if csv_exists and best_model.exists():
            with csv_path.open(newline="", encoding="utf-8") as previous:
                for row in csv.DictReader(previous):
                    if int(row["diff"]) == args.diff and row["fac"] == ("SOV" if args.faction == "soviet" else "GER"):
                        best_score = max(best_score, float(row["wr"]) + 0.05 * float(row["dvp"]))
        t_batch_start = t_start
        last_heartbeat = time.perf_counter()
        rc3 = 0

        while not _STOP and not stop_file.exists():
            if args.iters > 0 and it >= args.iters:
                break

            # In sync mode workers exit at a fixed quota. Only recycle into
            # the next batch after publishing its new generation.
            trajs = sorted(traj_dir.glob("*.traj"))
            all_done = True
            for wid, (p, mid, midx) in list(procs.items()):
                rc = p.poll()
                if rc is None:
                    all_done = False
                    continue
                if rc is not None and not _STOP and not stop_file.exists():
                    quota = 0
                    if sync:
                        completed = len(list(traj_dir.glob(f"traj_w{wid:02d}_*.traj")))
                        quota = max_eps - completed
                        if quota < 0:
                            raise RuntimeError(f"worker {wid} exceeded episode quota")
                        if not quota:
                            if rc != 0:
                                raise RuntimeError(f"worker {wid} failed after commit (rc={rc})")
                            continue
                    rc3 += int(rc == 3)
                    all_done = False
                    print(f"[TRAIN] respawning worker W{wid:02d} (rc={rc}, map={mid})", flush=True)
                    np = spawn_worker(
                        wid=wid, worker_tag=args.worker_tag, faction=args.faction, diff=args.diff,
                        map_id=mid, map_idx=midx, model_path=live_model, traj_dir=traj_dir,
                        run_dir=run_dir, stop_file=stop_file, max_episodes=quota,
                        tickets=args.tickets, burst=args.burst, explore=1,
                        temp_mac=args.temp_mac, temp_mic=args.temp_mic,
                        temp_pt=args.temp_pt, temp_gate=args.temp_gate, german_1v1=args.german_1v1,
                    )
                    procs[wid] = (np, mid, midx)
                    if sync and args.stagger_s > 0 and wid != max(procs):
                        time.sleep(args.stagger_s)

            trajs = sorted(traj_dir.glob("*.traj"))
            if len(trajs) >= args.batch_eps and (not sync or all_done):
                if args.min_batch_wins:
                    if len(trajs) != args.batch_eps:
                        raise RuntimeError("Incomplete or oversized synchronous batch")
                    wins = batch_wins(trajs, args.faction, args.diff)
                    if wins < args.min_batch_wins:
                        print(f"[PPO_SKIPPED] wins={wins}/{len(trajs)} min={args.min_batch_wins} "
                              f"updates={it} rc3={rc3} model and optimizer unchanged", flush=True)
                        break
                it += 1
                behavior = live_model.read_bytes()
                cmd = [
                    str(PPO_EXE),
                    "--model", str(live_model),
                    "--opt", str(opt_path),
                    "--traj-dir", str(traj_dir),
                    "--epochs", str(args.epochs),
                    "--lr", str(args.lr),
                    "--lr-mac-mult", str(args.lr_mac_mult),
                    "--lr-mic-mult", str(args.lr_mic_mult),
                    "--lr-pt-mult", str(args.lr_pt_mult),
                    "--lr-gate-mult", str(args.lr_gate_mult),
                    "--ent", str(args.ent),
                    "--target-kl", str(args.target_kl),
                    "--entropy-temp", str(args.entropy_temp),
                    "--delete",
                ]
                if sync:
                    cmd.append("--strict-gen")
                res = subprocess.run(cmd, capture_output=True, text=True)
                out_txt = (res.stdout or "") + (res.stderr or "")
                if res.returncode:
                    raise RuntimeError(f"PPO failed (rc={res.returncode}) {out_txt}")
                dt_batch = max(1.0, time.perf_counter() - t_batch_start)
                parsed = None
                for ln in out_txt.splitlines():
                    print(ln, flush=True)
                    metrics = parse_ppo_line(ln)
                    if metrics is not None:
                        parsed = metrics
                        mph = parsed["eps"] * 3600.0 / dt_batch
                        row = dict(parsed)
                        row["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
                        row["iter"] = it
                        row["diff"] = args.diff
                        row["m_per_hr"] = round(mph, 1)
                        if not gate_columns:
                            row.pop("kl_g", None)
                        writer.writerow(row)
                        csv_f.flush()
                        score = parsed["wr"] + 0.05 * parsed["dvp"]
                        if score > best_score:
                            best_score = score
                            # WR belongs to rollout weights, never the freshly updated weights.
                            best_model.write_bytes(behavior)
                            print(f"  -> NEW BEST saved ({best_model.name}, behavior_gen={parsed['gen']-1}, "
                                  f"WR={parsed['wr']:.1f}%, dVP={parsed['dvp']:+.1f})", flush=True)
                        if it % 5 == 0:
                            shutil.copy2(live_model, out_dir / f"gen_{parsed['gen']:04d}_{model_name}")
                        print(f"  [THROUGHPUT] iter={it} {parsed['eps']} real {args.tickets}-VP matches in {dt_batch:.1f}s ({mph:.1f} matches/hr) rc3={rc3}", flush=True)
                if parsed is None:
                    raise RuntimeError("PPO produced no parseable metrics")
                t_batch_start = time.perf_counter()
            else:
                if time.perf_counter() - last_heartbeat > 60.0:
                    alive = sum(1 for p, _, _ in procs.values() if p.poll() is None)
                    print(f"[HEARTBEAT] iter={it} queued_trajs={len(trajs)}/{args.batch_eps} alive_workers={alive}/{args.workers}", flush=True)
                    last_heartbeat = time.perf_counter()
                time.sleep(2.0)

    finally:
        if csv_f is not None:
            csv_f.close()
        print("[SHUTDOWN] Signaling all workers to stop cleanly...", flush=True)
        stop_file.write_text("stop\n", encoding="utf-8")
        # A stop can arrive during a cold launch/reload. Let the worker reach
        # its finally block and shut down its own game before forcing an exit.
        deadline = time.time() + 330.0
        for wid, (p, _, _) in procs.items():
            rem = max(0.5, deadline - time.time())
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                p.terminate()
        for wid, (p, _, _) in procs.items():
            if p.poll() is None:
                p.kill()
                p.wait()
        if args.mode == "train" and sys.exc_info()[0] is None:
            for leftover in traj_dir.glob("*.traj*"):
                leftover.unlink(missing_ok=True)
        print("[SHUTDOWN] All workers stopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
