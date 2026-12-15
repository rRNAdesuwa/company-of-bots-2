"""Parallel multi-worker scaling benchmark for pruned RelicCoH2.exe (N workers x M episodes)."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
import psutil

from bench_lean import run_worker


def _worker_entry(args_tuple):
    wid, batch_root, count, tickets, burst, engine_threads, stagger_s = args_tuple
    if stagger_s > 0:
        time.sleep(stagger_s)
    try:
        return run_worker(
            worker_id=wid,
            batch_root=Path(batch_root) / f"w{wid:02d}",
            count=count,
            tickets=tickets,
            burst=burst,
            engine_threads=engine_threads,
            poll_interval=1.0,
            status_interval=10.0,
        )
    except Exception as exc:
        import traceback
        return {"worker_id": wid, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--tickets", type=int, default=500)
    p.add_argument("--burst", type=int, default=128)
    p.add_argument("--engine-threads", type=int, default=2)
    p.add_argument("--stagger", type=float, default=2.5)
    p.add_argument("--batch-root", type=Path, required=True)
    args = p.parse_args()

    args.batch_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ram_before = psutil.virtual_memory().used / (1024**3)
    jobs = [
        (wid, str(args.batch_root), args.count, args.tickets, args.burst, args.engine_threads, wid * args.stagger)
        for wid in range(args.workers)
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_worker_entry, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            wid = r.get("worker_id")
            if "error" in r:
                print(f"[PARALLEL w{wid:02d}] ERROR: {r['error']}", flush=True)
            else:
                eps = r.get("episodes", [])
                print(f"[PARALLEL w{wid:02d}] DONE {len(eps)} eps in {r['total_wall_s']}s | eps={[(e['winner'], e['match_s']) for e in eps]}", flush=True)

    wall = time.perf_counter() - t0
    ok_eps = [e for r in results if "error" not in r for e in r.get("episodes", []) if e.get("winner") is not None]
    ep2_times = [e["total_ep_s"] for r in results if "error" not in r for e in r.get("episodes", []) if e.get("ep", 0) >= 2 and e.get("winner") is not None]
    steady_s_per_match = (sum(ep2_times) / len(ep2_times) / max(1, args.workers)) if ep2_times else 0.0
    summary = {
        "workers": args.workers,
        "requested_matches": args.workers * args.count,
        "completed_matches": len(ok_eps),
        "total_wall_s": round(wall, 2),
        "overall_sec_per_match": round(wall / max(1, len(ok_eps)), 2),
        "steady_state_sec_per_match": round(steady_s_per_match, 2),
        "steady_state_matches_per_hour": round(3600.0 / steady_s_per_match, 1) if steady_s_per_match > 0 else 0.0,
        "ram_before_gb": round(ram_before, 2),
        "results": sorted(results, key=lambda x: x.get("worker_id", -1)),
    }
    (args.batch_root / "parallel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PARALLEL SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
