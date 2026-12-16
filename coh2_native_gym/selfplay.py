"""Synchronous 1v1 league. V4 diff=4 denotes model vs model, 3 denotes expert AI."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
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


def read_v4(path, side, gen, diff=4):
    raw = path.read_bytes()
    h = HEADER.unpack_from(raw)
    m, i, p = h[7:10]
    if (diff not in (3,4) or h[:3] != (0x47594D34, side, diff) or h[3] not in (-1, 1) or h[26] != gen
            or m <= 0 or i <= 0 or p < 0 or h[18] <= 0 or h[19] < 0 or h[6] <= 0
            or not all(map(math.isfinite, h)) or len(raw) != HEADER.size + m*MAC + i*MIC + p*PT):
        raise ValueError(f"invalid league V4: {path}")
    rewards = [struct.unpack_from("<f", raw, HEADER.size + MAC*j - 4)[0] for j in range(1, m+1)]
    total = math.fsum(rewards)
    if (not math.isfinite(total) or h[3]*total <= 0 or h[3]*h[-1] <= 0
            or abs(total-h[-1]) > .001
            or (diff==4 and abs(total - (2.5*h[3]+1.4*(h[4]-h[5])/500)) > .001)):
        raise ValueError(f"invalid return: {path}")
    row = dict(faction=SIDES[side], gen=gen, diff=diff, sign=h[3], vp=h[4:6], seconds=h[6], l=h[11],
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
    count = args.workers - getattr(args, "expert_mix_workers", 0)
    reserved = rng.randrange(count) if pool and len(active)==2 else None
    for k in range(count):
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


def stats(side, rows, source="SELFPLAY"):
    n = len(rows)
    wins = sum(r["sign"] > 0 for r in rows)
    dvp = sum(r["vp"][0]-r["vp"][1] for r in rows) / n
    totals = {key: sum(r[key] for r in rows) for key in ("t3", "t4", "mt", "cmd_ok", "cmd_fail")}
    avg_l = sum(r["l"] for r in rows) / n
    print(f"[{source} {SIDES[side]}] WR={wins/n:.2%} ({wins}/{n}) dVP={dvp:+.3f} L={avg_l:.3f} "
          f"T3={totals['t3']}/{n} T4={totals['t4']}/{n} MT={totals['mt']} "
          f"cmd={totals['cmd_ok']}/{totals['cmd_fail']}", flush=True)
    return dict(games=n, wins=wins, dvp=dvp, l=avg_l, **totals)


def league_jobs(matches, current, mix_workers):
    """(paths, PFSP opponent, expert learner). AI games always use current weights."""
    jobs = [(paths, frozen, None) for paths, frozen in matches]
    jobs.extend((current, None, j % 2) for j in range(mix_workers))
    return jobs


def verify_expert_log(directory, records, side, gen, explore):
    """Check one independent startup and trajectory commit per episode, including restarts."""
    first = records[0]
    log = (directory/f"job_w{first['worker']:02d}"/"native_logs"/f"coh2_frame_bridge_{first['pid']}.log")
    content = log.read_text(encoding="utf8", errors="replace")
    if any(tok in content for tok in ("FATAL_", " ERR:", "GYM_TRAJ_ERROR", "fallback fresh init", "SELFPLAY")):
        raise ValueError(f"invalid expert worker: {log}")
    parts = content.split("GYM_TRAJ_COMMIT ")
    if len(parts) != len(records)+1:
        raise ValueError(f"incomplete expert commits: {log}")
    for n, ep in enumerate(records):
        text = parts[n]
        rates = re.search(r"SLOT_RATES ownDiff=0 ownFuel=4\.00 oppFuel=([0-9.]+) oppTeam=1", text)
        markers = ("DUEL_ROSTER players=2 ownHuman=true oppHuman=false oppIsAI=true",
                   "isAI=true aiEnabled=true reqDiff=3 actualDiff=3",
                   f"team=0 race={SIDES[side]} aiEnabled=false oppRace={SIDES[1-side]}",
                   "SLOT_RATES ownDiff=0 ownFuel=4.00", f"GYM_POLICY explore={int(explore)}",
                   f"GYM_EP_END ep={ep['ep']} fac={side} win={1 if ep['won'] else -1} ")
        if (ep["ep"] != n+1 or ep["pid"] != first["pid"] or ep["worker"] != first["worker"]
                or ep["faction"] != SIDES[side] or ep["diff"] != 3 or ep["own_team"] != 1
                or ep["winner_team"] not in (1,2) or ep["won"] != (ep["winner_team"] == 1)
                or text.count("OPP_AI_VERIFIED") != 1 or any(text.count(tok) != 1 for tok in markers)
                or not rates or float(rates[1]) <= 4
                or parts[n+1].splitlines()[0].strip() != f"ep={ep['ep']} gen={gen}"):
            raise ValueError(f"unverified expert episode {ep['ep']}: {log}")


def collect(args, trainer, directory, jobs, pool, active, stop, rotation=0, tactical=None):
    maps = [x.strip() for x in args.maps.split(",") if x.strip()]
    quota = args.eval_eps_per_worker if args.freeze else args.batch_eps // args.workers
    traj = directory / "trajs"
    procs, expected = {}, {}
    for side in SIDES:
        (traj / side).mkdir(parents=True)
    try:
        for k, (paths, frozen, expert) in enumerate(jobs):
            wid = k + args.worker_offset
            mid = (k + rotation) % len(maps)
            paired = expert is None
            learner = 0 if paired else expert
            bases = paths if tactical is None else tactical.bases
            extra = {} if tactical is None else {"tactical":tactical.flags(paths,wid)}
            expected[wid] = [generation(path,j) if path else None for j,path in enumerate(bases)]
            if trainer._STOP or stop.exists():
                raise InterruptedError("selfplay stopped")
            procs[wid] = trainer.spawn_worker(
                wid, args.worker_tag, SIDES[learner], 3, maps[mid], mid, bases[learner],
                traj if paired else traj/SIDES[learner], directory, stop,
                quota, args.tickets, args.burst, int(not args.freeze and tactical is None), args.temp_mac, args.temp_mic,
                args.temp_pt, args.temp_gate, directory/f"worker_{wid}.json",
                german_1v1=expert == 1, selfplay_german=bases[1] if paired else None, **extra)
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

    games, experts = [], []
    for k,(paths, frozen, expert) in enumerate(jobs):
        wid = k + args.worker_offset
        mid = (k + rotation) % len(maps)
        records = json.loads((directory/f"worker_{wid}.json").read_text(encoding="utf8"))["episodes"]
        if ([r["ep"] for r in records] != list(range(1,quota+1))
                or any(r["worker"] != wid or r["map"] != maps[mid] for r in records)):
            raise RuntimeError(f"incomplete episodes w{wid}")
        if expert is not None:
            verify_expert_log(directory, records, expert, expected[wid][expert], tactical is None)
        if tactical is not None:
            tactical.verify(directory, records, expert)
        for rec in records:
            pattern = f"traj_w{wid:02d}_p{rec['pid']}_e{rec['ep']:04d}_*.traj"
            meta = dict(map=maps[mid], pid=rec["pid"], match_s=rec["match_s"])
            if expert is not None:
                name = SIDES[expert]
                file, = (traj/name).glob(pattern)
                row, _ = read_v4(file, expert, expected[wid][expert], diff=3)
                if ((row["map_idx"], row["worker"], row["ep"]) != (mid, wid, rec["ep"])
                        or (row["sign"] == 1) != rec["won"]):
                    raise ValueError(f"mismatched expert V4: {file}")
                row["train"] = expert in active and not args.freeze
                if tactical is not None:
                    tactical.consume(file,paths[expert],expert,row,rec)
                elif not row["train"]:
                    file.unlink()
                experts.append(dict(meta, **{name: row}))
                continue
            files = []
            for name in SIDES:
                path, = (traj/name).glob(pattern)
                files.append(path)
            pair = validate_pair(files, expected[wid], rec, mid)
            if frozen is not None:
                snap, = (s for s in pool if s["paths"][frozen] == paths[frozen])
                snap["score"][frozen][0] += pair[1-frozen]["sign"] > 0
                snap["score"][frozen][1] += 1
            for side, file in enumerate(files):
                pair[side]["train"] = side in active and side != frozen and not args.freeze
                if tactical is not None:
                    tactical.consume(file,paths[side],side,pair[side],rec)
                elif not pair[side]["train"]:
                    file.unlink()
            games.append(dict(meta, frozen_side=frozen, soviet=pair[0], german=pair[1]))
    if games:
        summary = {name:stats(side,[g[name] for g in games]) for side,name in enumerate(SIDES)}
        (directory/"pairs.json").write_text(json.dumps(dict(episodes=games, stats=summary, rc3=0), indent=2))
    if experts:
        summary = {name:stats(side,[g[name] for g in experts if name in g], "EXPERT")
                   for side,name in enumerate(SIDES) if any(name in g for g in experts)}
        (directory/"experts.json").write_text(json.dumps(dict(episodes=experts, stats=summary, rc3=0), indent=2))
    batch = games + experts
    if tactical is not None:
        if any(p.is_file() for p in traj.rglob("*")):
            raise RuntimeError("unmatched tactical trajectory")
        return batch
    for name in SIDES:
        if len(list((traj/name).glob("*.traj*"))) != len(training_rows(batch, name)):
            raise RuntimeError("unmatched trajectory")
    return batch


def training_rows(games, name):
    return [g[name] for g in games if name in g and g[name]["train"]]


def run(args, trainer):
    if getattr(args,"tactical_branch",False):
        import tactical_branch
        return tactical_branch.run(args,trainer)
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
    mix = getattr(args, "expert_mix_workers", 0)
    if mix:
        print(f"[LEAGUE] workers selfplay={args.workers-mix} expert_soviet={mix//2} "
              f"expert_german={mix//2} expert_diff=3 batch_games={args.batch_eps}", flush=True)
    rng = random.Random(args.history_seed)
    index = 0
    while not trainer._STOP and not stop.exists() and (not args.iters or index < args.iters):
        index += 1
        directory = out/f"batch_{index:05d}"
        directory.mkdir()
        active = schedule(index,args.update_schedule)
        jobs = league_jobs(choose_matches(current,pool,args,rng,active), current, mix)
        rollout = args
        if not args.freeze and args.anneal_iters:
            from copy import copy
            rollout = copy(args)
            scale = 1 - (1-args.temp_end_ratio)*min(1.,(index-1)/args.anneal_iters)
            for key in ("temp_mac","temp_mic","temp_pt","temp_gate"):
                setattr(rollout,key,max(.05,getattr(args,key)*scale))
        try:
            games = collect(rollout, trainer, directory, jobs, pool, active, stop, index-1 if mix else 0)
            if args.freeze:
                return 0
            if any(sum(row["sign"] > 0 for row in training_rows(games, SIDES[j]))
                   < args.min_batch_wins for j in active):
                print(f"[PPO_SKIPPED] min-batch-wins={args.min_batch_wins}, no changes")
                break
            candidate = update(args, trainer, directory, current, active, games)
            decisions = None
            if args.anchor_every and index % args.anchor_every == 0:
                decisions = anchor(args, trainer, directory, candidate)
                if not decisions:
                    print("[ANCHOR] stopped before publication", flush=True)
                    break
            if stop.exists() or trainer._STOP:
                break
            # A directory rename publishes both factions and both optimizers together.
            published = out/f"round_{index:05d}"
            candidate[0].parent.rename(published)
            if decisions:
                save_bests(out, published, decisions)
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
            for path in directory.glob("anchor_*/trajs/*.traj*"):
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
        rows = training_rows(games, name)
        expert = sum(r.get("diff") == 3 for r in rows)
        if getattr(args, "expert_mix_workers", 0):
            if not 0 < expert < len(rows):
                raise ValueError(f"{name} missing mixed source")
            cmd += ["--mixed-expert-eps", str(expert)]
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
        if (metrics["eps"] != len(rows) or metrics["fac"] != ("SOV","GER")[j]
                or generation(model,j) != before+1 or metrics["gen"] != before+1
                or any(metrics["kl_"+key] is None or not 0 <= metrics["kl_"+key] <= .025 for key in "mipg")):
            raise RuntimeError(f"{name} invalid update")
        result[name] = dict(metrics, before=before, clocks=optimizer_info(opt), finite=True,
                            selfplay_eps=len(rows)-expert, expert_eps=expert,
                            model_hash=digest(model), opt_hash=digest(opt), deleted=True)
    (directory/"updates.json").write_text(json.dumps(result,indent=2))
    return paths


def anchor(args, trainer, directory, models):
    """Evaluate frozen candidates outside the rollout. Never publish on incomplete evidence."""
    from copy import copy
    results = {}
    flags = {key:os.environ.pop(key) for key in list(os.environ)
             if key in ("COH2_GYM_DUPLEX_MJA","COH2_GYM_DUPLEX_INPUT","COH2_GYM_TRACE_DIR")}
    try:
        for j, name in enumerate(SIDES):
            run = copy(args)
            run.mode, run.faction, run.german_1v1 = "eval", name, j==1
            run.diff, run.sample_eval = 3, False
            run.init_model, run.out_dir = models[j], directory/f"anchor_{name}"
            run.eval_eps_per_worker, run.sync_batches = args.anchor_eps_per_worker, False
            gen = generation(models[j], j)
            sha = digest(models[j])
            if trainer.run(run):
                raise RuntimeError("expert anchor failed")
            data = json.loads((run.out_dir/f"eval_{name}_d3.json").read_text())
            records = data["episodes"]
            n = run.workers * run.eval_eps_per_worker
            wins = sum(e["won"] for e in records)
            if (len(records) != n or data["total"] != n or wins != data["wins"]
                    or data["explore"] or data["diff"] != 3 or data["faction"] != name
                    or any(data["returncodes"].values()) or digest(models[j]) != sha):
                raise RuntimeError(f"invalid {name} anchor")
            for wid in range(args.worker_offset, args.worker_offset + args.workers):
                group = [ep for ep in records if ep["worker"] == wid]
                if len(group) != run.eval_eps_per_worker:
                    raise RuntimeError(f"incomplete {name} anchor w{wid}")
                verify_expert_log(run.out_dir/"eval_runs", group, j, gen, False)
            results[name] = dict(gen=gen, sha256=sha, wins=wins, total=n)
    finally:
        os.environ.update(flags)
    return apply_anchor(args, directory, models, results)


def apply_anchor(args, directory, models, results):
    """Roll back a failing side inside pending, before the round's atomic rename."""
    out = directory.parent
    halt = False
    for j, name in enumerate(SIDES):
        row = results[name]
        floor = getattr(args, "anchor_min_wins_"+name)
        if floor is None:
            floor = args.anchor_min_wins
        best = out/("best_"+FILES[j])
        meta = best.with_suffix(".json")
        previous = json.loads(meta.read_text()) if meta.exists() else None
        if previous and (previous["total"] != row["total"] or digest(best) != previous["sha256"]):
            raise RuntimeError(f"inconsistent {name} best")
        passed = row["wins"] >= floor
        promote = passed and (not previous or row["wins"] > previous["wins"])
        row.update(floor=floor, passed=passed, promote=promote, published_gen=row["gen"])
        action = "eligible for best" if promote else "passed"
        if not passed:
            if not args.anchor_rollback:
                halt = True
                action = "halt"
            else:
                # The initial champion is read-only and never supplies optimizer state.
                src = best if previous else (args.init_soviet, args.init_german)[j]
                dst = models[j]
                shutil.copyfile(src, dst)
                opt = dst.with_suffix(".bin.opt")
                if previous and previous["opt_sha256"]:
                    old = best.with_suffix(".bin.opt")
                    if digest(old) != previous["opt_sha256"]:
                        raise RuntimeError(f"inconsistent {name} best optimizer")
                    optimizer_info(old)
                    shutil.copyfile(old, opt)
                else:
                    opt.unlink(missing_ok=True)
                source = "best" if previous else "initial"
                row.update(rollback=source, published_gen=generation(dst,j), restored_sha256=digest(dst))
                action = f"ROLLBACK to {source} gen={row['published_gen']} adam={'restored' if opt.exists() else 'reset'}"
        print(f"[ANCHOR {name}] gen={row['gen']} wins={row['wins']}/{row['total']} "
              f"min={floor} {action}", flush=True)
    if halt:
        for row in results.values():
            row.update(promote=False, published_gen=None)
    (directory/"anchor.json").write_text(json.dumps(results,indent=2))
    return None if halt else results


def save_bests(out, published, decisions):
    """Keep accepted weights and their matching Adam outside the pruned PFSP pool."""
    for j,name in enumerate(SIDES):
        row = decisions[name]
        if not row["promote"]:
            continue
        src = published/FILES[j]
        opt = src.with_suffix(".bin.opt")
        best = out/("best_"+FILES[j])
        if not row["passed"] or digest(src) != row["sha256"]:
            raise RuntimeError(f"refusing invalid {name} best")
        for f in (src, opt):
            dst = out/("best_"+f.name)
            if f.exists():
                tmp = dst.with_suffix(dst.suffix+".tmp")
                shutil.copyfile(f, tmp)
                tmp.replace(dst)
            else:
                dst.unlink(missing_ok=True)
        metadata = dict(row, round=published.name, opt_sha256=digest(opt) if opt.exists() else None)
        tmp = best.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(metadata,indent=2))
        tmp.replace(best.with_suffix(".json"))
        print(f"[BEST {name}] saved {best.name} gen={row['gen']}", flush=True)
