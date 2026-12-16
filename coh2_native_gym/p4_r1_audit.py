"""Reconcile the retained R1 logs, checkpoints and receipts without running a game."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

import numpy as np

from selfplay import SIDES, digest, verify_expert_log
from tactical_branch import BRIDGE
from tactical_ppo_update import NAME, adam, load

ROOT = Path(__file__).resolve().parent
R1 = ROOT / "checkpoints_p4_league_r1_20261216_204118_820"
OUT = ROOT / "realtime_tactics_audit/p4_r1"
FEATURES = """held ready_casting none armor armor_dist armor_dx armor_dz locked targeting
hit facing cover sand window urgent alarm support hp home_dist enemy_dist vehicle gun
escort segment move atk amove cap capturing attack_move munition front""".split()
ALT = {3: 1, 5: 2, 9: 3}
EVENT = re.compile(r"P4_(PICK|READ) side=(\w+) ")
FIELDS = re.compile(r"(\w+)=([^ ]+)")
POINTS = re.compile(r"GYM_STEP #(\d+) t=([\d.]+).*?fr=([\d.]+).*?pts=\d+\(own=(\d+) vp=(\d+)/\d+\).*? K/L=\d+/(\d+)")


def checkpoint(folder, name):
    return folder / name / NAME


def read(path):
    return json.loads(path.read_text("utf8"))


def require(ok, where):
    if not ok:
        raise ValueError(where)


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_events(lines, first_line, name, meta, path):
    picks = {}
    for line_nr, line in enumerate(lines, first_line):
        event = EVENT.search(line)
        if not event or event[2] != name:
            continue
        fields = dict(FIELDS.findall(line))
        key, act = int(fields["id"]), int(fields["act"])
        if event[1] == "PICK":
            mask = int(fields["mask"])
            require(key == len(picks)+1 and act in (0, ALT[mask]), (path, line_nr))
            lp = float(fields["logp"])
            # Logged with six decimal places. Reconstruct the binary distribution
            # of the sampling policy, never a deterministic execution frequency.
            require(lp <= 0 and math.isfinite(lp), (path, line_nr))
            p = math.exp(lp) if act else -math.expm1(lp)
            picks[key] = dict(line=line_nr, id=key, t=float(fields["t"]), sid=int(fields["sid"]),
                              bp=fields["bp"], base=fields["base"], mask=mask, target=int(fields["target"]),
                              at=fields["at"], cov=int(fields["cov"]), act=act, logp=lp, p_alt=p,
                              status=0, last_read=0)
        else:
            item = picks[key]
            require(act and item["act"] == act and item["sid"] == int(fields["sid"]), (path, line_nr))
            item.update(status=int(fields["status"]), last_read=line_nr)
    records = list(picks.values())
    require(len(records) == meta["decisions"] and meta["logp_verified"], path)
    for field, key, indices in (("mask", "masks", ALT), ("status", "statuses", range(6)),
                                ("act", "choices", range(4)), ("act", "effective", range(4))):
        counts = Counter(p[field] for p in records if key != "effective" or p["status"] == 2)
        require([counts[i] for i in indices] == meta[key], (path, key))
    require(all((p["act"] == 0) == (p["status"] == 0) for p in records), path)
    return records


def episode(folder, game, name, kind, batch, bridge):
    row, side = game[name], SIDES.index(name)
    worker, ep, pid = row["worker"], row["ep"], game["pid"]
    meta, pair = row["tactical"], row["diff"] == 4
    job = folder / f"job_w{worker:02d}"
    log = job / "native_logs" / f"coh2_frame_bridge_{pid}.log"
    records = read(folder / f"worker_{worker}.json")["episodes"]
    if not pair:
        verify_expert_log(folder, records, side, row["gen"], False)
    obs = records[ep-1]
    vp = row["vp"][::-1] if pair and side else row["vp"]
    require((obs["ep"], obs["pid"], obs["map"], obs["tickers"], obs["won"]) ==
            (ep, pid, game["map"], vp, (row["sign"] > 0) ^ bool(pair and side)), log)
    request = next(s for s in (job/"promoter_session.lua").read_text("utf8").splitlines()
                   if s.startswith("PROMOTER_REQUEST_JSON = "))
    config = json.loads(json.loads(request.split(" = ", 1)[1]))
    lobby, rt = config["lobby"], config["runtime"]
    require(lobby["map_id"] == game["map"] and lobby["ticket_count"] == 500
            and lobby["fog_of_war"] == lobby["starting_resources"] == "standard"
            and lobby["starting_positions"] == "fixed" and not rt["save_replays"]
            and not rt["export_replays_to_playback"], job)
    receipt = (folder / f"worker_w{worker:02d}.stdout.log").read_text("utf8")
    require(f"pid={pid} private=True exited=1 rec=0 bridge={bridge}" in receipt, folder)
    lines = log.read_text("utf8", errors="replace").splitlines()
    starts = [i for i,l in enumerate(lines) if "Game_StartSkirmish invoked scenario=" in l]
    require(len(starts) == len(records), log)
    first = starts[ep-1]
    lines = lines[first:(starts + [len(lines)])[ep]]
    content = "\n".join(lines)
    gen, sample = meta["gen"], int(meta["sample"])
    markers = [f"scenario={lobby['scenario']} ", "GYM_POLICY explore=0 ",
               f"TACTICAL_LOAD ep={ep} fac={side} base={row['gen']} gen={gen} sample={sample} temp={meta['temperature']:.6f}",
               f"TACTICAL_COMMIT ep={ep} fac={side} gen={gen} decisions={meta['decisions']}\n",
               f"GYM_EP_END ep={ep} fac={side} win={row['sign']} ", f"GYM_TRAJ_COMMIT ep={ep} gen={row['gen']}",
               f"vp={row['vp'][0]:.0f}/{row['vp'][1]:.0f} sec={row['seconds']:.1f}"]
    if pair:
        markers += ["SELFPLAY_VERIFIED native", "SELFPLAY_COMMIT", "ai=false,false resources=1.0,1.0"]
    else:
        markers += [f"Gym_Init OK fac={name} diff=3 ownTeam=0", f"fac={side} gen={row['gen']}\n"]
    require(all(k in content for k in markers) and not any(k in content for k in
            ("FATAL_", " ERR:", "fallback fresh init", "GYM_TRAJ_ERROR")), (log, [k for k in markers if k not in content]))
    require(sample == (kind == "train") and (sample or meta["temperature"] == 1.), log)
    event_rows = parse_events(lines, first+1, name, meta, log)
    key = dict(kind=kind, batch=batch, side=name, worker=worker, pid=pid, ep=ep)
    decisions = [{**key, **p} for p in event_rows]
    game_row = dict(**key, map=game["map"], map_idx=row["map_idx"], scenario=lobby["scenario"],
                    diff=row["diff"], trained=int(row["train"]), base_gen=row["gen"], gen=gen,
                    temp=meta["temperature"], own=int(row["vp"][0]), opp=int(row["vp"][1]),
                    dvp=int(row["vp"][0]-row["vp"][1]), win=int(row["sign"] > 0), hold=meta["hold"],
                    **{k: row[k] for k in ("seconds","l","t3","t4","mt","t3_sec","t4_sec","cmd_ok","cmd_fail")},
                    decisions=meta["decisions"], **{f"{k}{i}": value for k in ("masks","choices","effective","statuses")
                    for i,value in enumerate(meta[k], int(k == "masks"))},
                    log=log.relative_to(ROOT).as_posix(), log_sha256=digest(log), v4_sha256=row["sha256"],
                    tactical_traj_sha256=meta["sha256"])
    snapshots = []
    if not pair:
        first_mt, = re.findall(r"GYM_FIRST_MT .*? order=([\d.-]+) seen=([\d.-]+)", content)
        game_row.update(mt_order=float(first_mt[0]), mt_seen=float(first_mt[1]))
        for frame,t,fuel,owned,points,losses in POINTS.findall(content):
            snapshots.append(dict(**key, frame=int(frame), t=float(t), fuel=float(fuel),
                                  owned=int(owned), points=int(points), losses=int(losses)))
    else:
        game_row.update(mt_order="", mt_seen="")
    return game_row, decisions, snapshots


def parameters(path, name, group):
    gen, weights = load(path, SIDES.index(name))
    features = ([f"macro_{i}" for i in range(64)] + [f"micro_{i}" for i in range(44)]
                + FEATURES + ["bias"])
    require(len(features) == weights.shape[1], path)
    for i, feature in enumerate(features):
        w = weights[:,i]
        yield dict(group=group, side=name, gen=gen, index=i, feature=feature, keep=w[0],
                   reverse=w[1], evade=w[2], cover=w[3], value=w[4], keep_delta=w[0]-(8 if i==140 else 0),
                   reverse_gap=w[1]-w[0], evade_gap=w[2]-w[0], cover_gap=w[3]-w[0])


def bounds(path, name, group):
    """Independent feature ranges. A positive upper bound does not imply reachability."""
    gen, weights = load(path, SIDES.index(name))
    lo, hi = np.zeros(32), np.ones(32)
    lo[[5,6,10,11,31]] = -1
    hi[11] = 2
    for i in (1, 2, 3):
        d = weights[i] - weights[0]
        hidden = np.abs(d[:108]).sum()
        field = np.maximum(d[108:-1]*lo, d[108:-1]*hi).sum()
        yield dict(group=group, side=name, gen=gen, action=i, gap_bias=d[-1],
                   hidden_upper=hidden, field_upper=field, gap_upper=d[-1]+hidden+field)


def cover_counts(picks):
    # A new decision after a KEEP can be just one policy tick later. This
    # diagnostic filters observed records only, without simulating new states.
    prev, kept = {}, {}
    repeated = accepted = 0
    for p in picks:
        if p["mask"] != 9:
            continue
        k = p["worker"], p["pid"], p["ep"], p["sid"]
        repeated += p["t"] - prev.get(k, -100) == 1.5
        prev[k] = p["t"]
        if p["base"] != "CAP" and p["t"] >= 180 and p["t"] - kept.get(k, -100) >= 15:
            kept[k] = p["t"]
            accepted += 1
    return repeated, accepted


def summarize(batch, folder, name, seats, events, src, published):
    side = SIDES.index(name)
    before, _ = load(src, side)
    gen, w = load(published, side)
    clock, _, _ = adam(published, gen)
    update = read(folder/"updates.json")[name]
    rows = [r for r in seats if r["side"] == name and r["trained"]]
    workers = {r["worker"] for r in rows}
    picks = [p for p in events if p["side"] == name and p["worker"] in workers]
    require(before == update["before"] and all(r["gen"] == before for r in rows)
            and sum(r["diff"] == 3 for r in rows) == update["expert_eps"]
            and sum(r["diff"] == 4 for r in rows) == update["selfplay_eps"]
            and len(rows) == update["eps"] and len(picks) == update["decisions"], folder)
    temp, = {r["temp"] for r in rows}
    sha = digest(published)
    anchor = read(folder/"anchor.json")[name] if (folder/"anchor.json").exists() else {}
    if anchor:
        require(anchor["sha256"] == update["sha256"], folder)
    rollback = sha != update["sha256"]
    require(rollback == (bool(anchor) and not anchor["passed"]), folder)
    if not rollback:
        require(gen == update["gen"] and clock == update["clock"], folder)
    h = update["epochs"]
    result = dict(batch=batch, side=name, before=before, candidate=update["gen"], published=gen, clock=clock,
                  sha256=sha, candidate_sha256=update["sha256"], rollback=int(rollback),
                  anchor=anchor.get("wins",""), promote=anchor.get("promote",""),
                  expert=update["expert_eps"], pairs=update["selfplay_eps"], temp=temp,
                  seconds=sum(r["seconds"] for r in rows), decisions=len(picks), entropy_before=h[0]["entropy"],
                  backtracks=sum(item["backtracks"] for item in h), epochs=len(h),
                  **{k: update[k] for k in ("kl","kl_limit","lr","clip","clip_fraction",
                                           "entropy","entropy_coeff","actor_delta","value")},
                  keep_bias=w[0,-1], actor_l2_no_bias=np.linalg.norm(w[:4,:-1]),
                  **{f"b{i}": w[i,-1] for i in range(1,4)})
    result["repeat9"], result["filtered9"] = cover_counts(picks)
    result["winner_decisions"] = sum(r["decisions"] for r in rows if r["win"])
    result["expected_nonkeep"] = sum(p["p_alt"] for p in picks)
    result["greedy_nonkeep_est"] = sum(p["p_alt"] > .5 for p in picks)
    result["expected_temp6"] = 0.
    for mask, i in ALT.items():
        alt = [p for p in picks if p["mask"] == mask]
        result[f"legal{i}"] = len(alt)
        result[f"take{i}"] = sum(p["act"] == i for p in alt)
        result[f"effect{i}"] = sum(p["status"] == 2 for p in alt)
        result[f"mean_p{i}"] = np.mean([p["p_alt"] for p in alt]) if alt else ""
        prob = np.array([p["p_alt"] for p in alt])
        require(np.all((prob > 0) & (prob < 1)), folder)
        gaps = temp*np.log(prob/(1-prob))
        result[f"median_gap{i}"] = np.median(gaps) if alt else ""
        result[f"max_gap{i}"] = max(gaps) if alt else ""
        result["expected_temp6"] += np.sum(1/(1+np.exp(-gaps/6)))
    return result


def main():
    bridge = digest(BRIDGE)
    seats, events, snapshots, rounds, params, limits = [], [], [], [], [], []
    frozen = read(R1/"frozen.json")

    def collect(folder, kind, batch):
        games = read(folder/"experts.json")["episodes"]
        if kind == "train":
            games += read(folder/"pairs.json")["episodes"]
        start, first = len(seats), len(events)
        for game in games:
            for name in SIDES:
                if name in game:
                    row, picks, samples = episode(folder, game, name, kind, batch, bridge)
                    require(row["base_gen"] == frozen[name]["gen"], folder)
                    seats.append(row)
                    events.extend(picks)
                    snapshots.extend(samples)
        return seats[start:], events[first:]

    for name in SIDES:
        evaluation = ROOT / f"eval_p4_r1_best_{name[:3]}_16_20261216_221232"
        profile = read(evaluation/"frozen.json")[name]
        best = checkpoint(R1/"best", name)
        require(digest(best) == digest(checkpoint(evaluation/"initial",name)) == profile["initial_sidecar"]
                and profile["sha256"] == digest(Path(profile["path"])) == frozen[name]["sha256"], name)
        params.extend(parameters(best, name, "best"))
        limits.extend(bounds(best, name, "best"))
        gen, _ = load(best, SIDES.index(name))
        adam(best, gen)
        initial = checkpoint(R1/"initial", name)
        version, w = load(initial, SIDES.index(name))
        require(digest(initial) == frozen[name]["initial_sidecar"] and version == 0
                and np.count_nonzero(w) == 1 and w[0,-1] == 8, initial)
        rows, _ = collect(evaluation/"batch_00001", "eval", 1)
        require(len(rows) == 16 and all(r["gen"] == gen and not r["trained"] for r in rows), name)
    params.extend(parameters(checkpoint(R1/"round_00024", "german"), "german", "round_00024"))
    limits.extend(bounds(checkpoint(R1/"round_00024", "german"), "german", "round_00024"))
    previous = R1/"initial"
    promoted = dict.fromkeys(SIDES, previous)
    for i in range(1,25):
        batch, current = R1/f"batch_{i:05d}", R1/f"round_{i:05d}"
        rows, picks = collect(batch, "train", i)
        for name in SIDES:
            summary = summarize(i, batch, name, rows, picks, checkpoint(previous,name), checkpoint(current,name))
            if summary["rollback"]:
                require(digest(checkpoint(promoted[name], name)) == summary["sha256"], batch)
            if summary["promote"]:
                promoted[name] = current
            if summary["anchor"] != "":
                games, _ = collect(batch/f"anchor_{name}", "anchor", i)
                require(len(games) == 8 and sum(g["win"] for g in games) == summary["anchor"] and
                        all(g["gen"] == summary["candidate"] and not g["trained"] for g in games), batch)
            rounds.append(summary)
        previous = current
    for name in SIDES:
        require(digest(checkpoint(promoted[name], name)) == digest(checkpoint(R1/"best", name)), name)
    OUT.mkdir(exist_ok=True)
    write("seats.csv", seats)
    write("decisions.csv", [p for p in events if p["kind"] == "eval"])
    write("checkpoints.csv", rounds)
    write("weights.csv", params)
    write("bounds.csv", limits)
    write("snapshots.csv", [p for p in snapshots if p["kind"] == "eval"])
    print("seats", Counter(r["kind"] for r in seats), "decisions", Counter(r["kind"] for r in events))
    return seats, events, snapshots, rounds


if __name__ == "__main__":
    main()
