"""Synchronous, paired 1v1 collection. V4 diff=4 denotes model vs model."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import time

SIDES = ("soviet", "german")
FILES = ("soviet_lnn_moe.bin", "ostheer_lnn_moe.bin")
HEADER = struct.Struct("<Iiii3f13i3f4i5f")
MAC, MIC, PT = 660, 444, 1556


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def generation(p, side):
    raw = p.read_bytes()
    magic, fac, gen, _, n = struct.unpack_from("<16s4i", raw)
    if (not magic.startswith(b"COH2LNNMOE_V1") or fac != side or n != 97961
            or len(raw) != 48 + 4*n or not all(map(math.isfinite, struct.unpack_from("<97961f", raw, 48)))):
        raise ValueError(f"invalid {SIDES[side]} weights: {p}")
    return gen


def read_v4(path, side, gen):
    raw = path.read_bytes()
    h = HEADER.unpack_from(raw)
    m, i, p = h[7:10]
    if (h[:3] != (0x47594D34, side, 4) or h[3] not in (-1, 1) or h[26] != gen
            or m <= 0 or i <= 0 or p < 0 or h[18] <= 0 or h[19] < 0 or h[6] <= 0
            or not all(map(math.isfinite, h)) or len(raw) != HEADER.size + m*MAC + i*MIC + p*PT):
        raise ValueError(f"invalid selfplay V4: {path}")
    rewards = [struct.unpack_from("<f", raw, HEADER.size + MAC*j - 4)[0] for j in range(1, m+1)]
    total = math.fsum(rewards)
    if (not math.isfinite(total) or h[3]*total <= 0 or h[3]*h[-1] <= 0
            or abs(total-h[-1]) > .001 or abs(total - (2.5*h[3]+1.4*(h[4]-h[5])/500)) > .001):
        raise ValueError(f"invalid return: {path}")
    row = dict(faction=SIDES[side], gen=gen, sign=h[3], vp=h[4:6], seconds=h[6],
               mac=m, mic=i, pt=p, buildings=h[13], units=h[14], t3=h[15], t4=h[16], mt=h[17],
               cmd_ok=h[18], cmd_fail=h[19], t3_sec=h[20], t4_sec=h[21], map_idx=h[23],
               worker=h[24], ep=h[25], reward=total, sha256=hashlib.sha256(raw).hexdigest())
    return row, rewards


def validate_pair(paths, gens, episode, map_idx):
    (a, ra), (b, rb) = [read_v4(paths[j], j, gens[j]) for j in range(2)]
    if (a["vp"] != b["vp"][::-1] or a["sign"] != -b["sign"] or a["seconds"] != b["seconds"]
            or any(x != -y for x, y in zip(ra, rb, strict=True))
            or a["sign"] != (1 if episode["winner_team"] == 1 else -1)
            or episode["winner_team"] not in (1, 2)
            or any((row["map_idx"], row["worker"], row["ep"]) !=
                   (map_idx, episode["worker"], episode["ep"]) for row in (a, b))):
        raise ValueError(f"mismatched selfplay pair: {paths}")
    return a, b


def schedule(index, mode):
    return (0, 1) if mode == "both" else ((index-1) % 2,)


def choose_matches(current, pool, args, rng, active):
    """PFSP samples harder historical opponents by squared smoothed loss rate.
    Keep at least one current-current worker for simultaneous on-policy updates.
    """
    matches = []
    reserved = rng.randrange(args.workers) if pool and len(active)==2 else None
    for k in range(args.workers):
        paths, frozen = list(current), None
        if pool and k != reserved and rng.random() < args.history_prob:
            frozen = 1 - rng.choice(active)
            def weight(s):
                wins, games = s["score"][frozen]  # wins by the current learner
                return ((games-wins+1)/(games+2))**2
            snapshot = rng.choices(pool, weights=[weight(s) for s in pool])[0]
            paths[frozen] = snapshot["paths"][frozen]
        matches.append((paths, frozen))
    return matches


def stats(side, rows):
    n = len(rows)
    wins = sum(r["sign"] > 0 for r in rows)
    dvp = sum(r["vp"][0]-r["vp"][1] for r in rows) / n
    totals = {key: sum(r[key] for r in rows) for key in ("t3", "t4", "mt", "cmd_ok", "cmd_fail")}
    print(f"[SELFPLAY {SIDES[side]}] WR={wins/n:.2%} ({wins}/{n}) dVP={dvp:+.3f} "
          f"T3={totals['t3']}/{n} T4={totals['t4']}/{n} MT={totals['mt']} "
          f"cmd={totals['cmd_ok']}/{totals['cmd_fail']}", flush=True)
    return dict(games=n, wins=wins, dvp=dvp, **totals)


def collect(args, trainer, directory, matches, pool, active, stop):
    maps = [x.strip() for x in args.maps.split(",") if x.strip()]
    quota = args.eval_eps_per_worker if args.freeze else args.batch_eps // args.workers
    traj = directory / "trajs"
    procs, expected = {}, {}
    for side in SIDES:
        (traj / side).mkdir(parents=True)
    try:
        for k, (paths, frozen) in enumerate(matches):
            wid = k + args.worker_offset
            mid = k % len(maps)
            expected[wid] = [generation(path,j) for j,path in enumerate(paths)]
            if trainer._STOP or stop.exists():
                raise InterruptedError("selfplay stopped")
            procs[wid] = trainer.spawn_worker(
                wid, args.worker_tag, "soviet", 3, maps[mid], mid, paths[0], traj, directory, stop,
                quota, args.tickets, args.burst, int(not args.freeze), args.temp_mac, args.temp_mic,
                args.temp_pt, args.temp_gate, directory/f"worker_{wid}.json", selfplay_german=paths[1])
            if k+1 < args.workers:
                time.sleep(args.stagger_s)
        while any(p.poll() is None for p in procs.values()):
            if trainer._STOP or stop.exists() or any(p.poll() not in (None, 0) for p in procs.values()):
                stop.touch()
                break
            time.sleep(.5)
    finally:
        if any(p.poll() is None for p in procs.values()):
            stop.touch()
            for proc in procs.values():
                proc.wait(timeout=360)
        codes = {w:p.returncode for w,p in procs.items()}
        print(f"[SELFPLAY] workers={codes} rc3={sum(v==3 for v in codes.values())}", flush=True)
    if any(codes.values()) or stop.exists():
        raise RuntimeError(f"incomplete workers: {codes}")

    games = []
    for k,(paths, frozen) in enumerate(matches):
        wid = k + args.worker_offset
        mid = k % len(maps)
        records = json.loads((directory/f"worker_{wid}.json").read_text(encoding="utf8"))["episodes"]
        if [r["ep"] for r in records] != list(range(1,quota+1)):
            raise RuntimeError(f"incomplete episodes w{wid}")
        for rec in records:
            files = []
            for name in SIDES:
                pattern = f"traj_w{wid:02d}_p{rec['pid']}_e{rec['ep']:04d}_*.traj"
                path, = (traj/name).glob(pattern)
                files.append(path)
            pair = validate_pair(files, expected[wid], rec, mid)
            if frozen is not None:
                snap, = (s for s in pool if s["paths"][frozen] == paths[frozen])
                snap["score"][frozen][0] += pair[1-frozen]["sign"] > 0
                snap["score"][frozen][1] += 1
            for side, file in enumerate(files):
                pair[side]["train"] = side in active and side != frozen and not args.freeze
                if not pair[side]["train"]:
                    file.unlink()
            games.append(dict(map=maps[mid],pid=rec["pid"],match_s=rec["match_s"],
                              frozen_side=frozen, soviet=pair[0],german=pair[1]))
    summary = {name:stats(side,[g[name] for g in games]) for side,name in enumerate(SIDES)}
    (directory/"pairs.json").write_text(json.dumps(dict(episodes=games, stats=summary, rc3=0), indent=2))
    for side,name in enumerate(SIDES):
        if len(list((traj/name).glob("*.traj*"))) != sum(g[name]["train"] for g in games):
            raise RuntimeError("unmatched trajectory")
    return games


def run(args, trainer):
    out = args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("selfplay requires a new or empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    stop = out/"STOP_TRAIN"
    initial = [args.init_soviet.resolve(),args.init_german.resolve()]
    gens = [generation(path,j) for j,path in enumerate(initial)]
    print(f"[SELFPLAY] gen={gens} explore={int(not args.freeze)} tickets=500 burst=8 workers={args.workers}", flush=True)
    os.environ.pop("COH2_GYM_ANNEAL",None)
    pool, current = [], initial
    rng = random.Random(args.history_seed)
    index = 0
    while not trainer._STOP and not stop.exists() and (not args.iters or index < args.iters):
        index += 1
        directory = out/f"batch_{index:05d}"
        directory.mkdir()
        active = schedule(index,args.update_schedule)
        matches = choose_matches(current,pool,args,rng,active)
        rollout = args
        if not args.freeze and args.anneal_iters:
            from copy import copy
            rollout = copy(args)
            scale = 1 - (1-args.temp_end_ratio)*min(1.,(index-1)/args.anneal_iters)
            for key in ("temp_mac","temp_mic","temp_pt","temp_gate"):
                setattr(rollout,key,max(.05,getattr(args,key)*scale))
        try:
            games = collect(rollout, trainer, directory, matches, pool, active, stop)
            if args.freeze:
                return 0
            if any(sum(g[SIDES[j]]["sign"] > 0 and g[SIDES[j]]["train"] for g in games)
                   < args.min_batch_wins for j in active):
                print(f"[PPO_SKIPPED] min-batch-wins={args.min_batch_wins}, no changes")
                break
            candidate = update(args, trainer, directory, current, active, games)
            if args.anchor_every and index % args.anchor_every == 0:
                if not anchor(args, trainer, directory, candidate):
                    print("[ANCHOR] stopped before publication", flush=True)
                    break
            if stop.exists() or trainer._STOP:
                break
            # A directory rename publishes both factions and both optimizers together.
            published = out/f"round_{index:05d}"
            candidate[0].parent.rename(published)
            pool.append(dict(paths=current, score=[[0,0],[0,0]]))
            if len(pool)>args.history_size:
                old = pool.pop(0)
                if old["paths"] != initial:
                    for path in old["paths"]:
                        path.unlink()
                        path.with_suffix(".bin.opt").unlink(missing_ok=True)
                    old["paths"][0].parent.rmdir()
            current = [published/f for f in FILES]
        finally:
            # A rejected or partial candidate is never a valid checkpoint.
            pending = directory/"pending"
            if pending.exists():
                for filename in FILES:
                    for suffix in ("", ".opt"):
                        (pending/(filename+suffix)).unlink(missing_ok=True)
                pending.rmdir()
            for path in (directory/"trajs").glob("*/*.traj*"):
                path.unlink()
    return 0


def optimizer_info(path):
    raw = path.read_bytes()
    # NOP3 stores five Adam clocks, two moment arrays and the train-only critic.
    magic, *clocks = struct.unpack_from("<I5i", raw)
    if (magic != 0x4E4F5033 or len(raw) != 928508 or min(clocks) < 0
            or not all(math.isfinite(x) for x, in struct.iter_unpack("<f", raw[24:-4]))):
        raise ValueError(f"invalid Adam or critic state in {path}")
    return clocks


def update(args, trainer, directory, current, active, games):
    candidate = directory/"pending"
    candidate.mkdir()
    paths = [candidate/f for f in FILES]
    result = {}
    for j,name in enumerate(SIDES):
        src, model = current[j], paths[j]
        old_opt, opt = src.with_suffix(".bin.opt"), model.with_suffix(".bin.opt")
        shutil.copyfile(src, model)
        # A champion's optimizer is never imported. Only this run's published pair owns Adam.
        if src.parent.parent == directory.parent and src.parent.name.startswith("round_") and old_opt.exists():
            shutil.copyfile(old_opt,opt)
        if j not in active:
            continue
        before = generation(src,j)
        traj = directory/"trajs"/name
        cmd = [str(trainer.PPO_EXE), "--model",str(model),"--opt",str(opt),
               "--traj-dir",str(traj),"--strict-gen","--delete"]
        for key in ("epochs","lr","lr_mac_mult","lr_mic_mult","lr_pt_mult","lr_gate_mult",
                    "ent","target_kl","entropy_temp"):
            cmd += ["--"+key.replace("_","-"),str(getattr(args,key))]
        run = subprocess.run(cmd,capture_output=True,text=True)
        lines = run.stdout+run.stderr
        print(lines,flush=True)
        (directory/f"ppo_{name}.log").write_text(lines,encoding="utf8")
        if run.returncode or list(traj.iterdir()):
            raise RuntimeError(f"{name} PPO rc={run.returncode} or unconsumed trajectories")
        metrics, = (r for line in lines.splitlines() if (r := trainer.parse_ppo_line(line)))
        if (metrics["eps"] != sum(g[name]["train"] for g in games)
                or generation(model,j) != before+1 or metrics["gen"] != before+1
                or any(metrics["kl_"+key] is None or not 0 <= metrics["kl_"+key] <= .025 for key in "mipg")):
            raise RuntimeError(f"{name} invalid update")
        result[name] = dict(metrics, before=before, clocks=optimizer_info(opt), finite=True,
                            model_hash=digest(model), opt_hash=digest(opt), deleted=True)
    (directory/"updates.json").write_text(json.dumps(result,indent=2))
    return paths


def anchor(args, trainer, directory, models):
    """Frozen regression on both sides, using the same private archive junction."""
    import argparse
    ok = True
    flags = {key:os.environ.pop(key) for key in list(os.environ)
             if key in ("COH2_GYM_DUPLEX_MJA","COH2_GYM_DUPLEX_INPUT","COH2_GYM_TRACE_DIR")}
    try:
        for j, name in enumerate(SIDES):
            run = argparse.Namespace(**vars(args))
            run.mode, run.faction, run.german_1v1 = "eval", name, j==1
            run.init_model, run.out_dir = models[j], directory/f"anchor_{name}"
            run.eval_eps_per_worker, run.sync_batches = 1, False
            if trainer.run(run):
                raise RuntimeError("expert anchor failed")
            data = json.loads((run.out_dir/f"eval_{name}_d3.json").read_text())
            for ep in data["episodes"]:
                logs = run.out_dir/f"eval_runs/job_w{ep['worker']:02d}/native_logs"
                text = (logs/f"coh2_frame_bridge_{ep['pid']}.log").read_text(errors="replace")
                if ("isAI=true aiEnabled=true reqDiff=3 actualDiff=3" not in text
                        or "ownDiff=0 ownFuel=4.00" not in text or "FATAL_" in text):
                    raise RuntimeError(f"unverified {name} anchor")
            ok &= data["wins"] >= args.anchor_min_wins
    finally:
        os.environ.update(flags)
    return ok
