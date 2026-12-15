"""Zero-intrusion, chronological GYM2 adapter. No bridge, send, or game process."""
import argparse
from collections import defaultdict, Counter
import json
import os
from pathlib import Path
from time import perf_counter_ns

import cpu4
import numpy as np

from barge import utterance, clone
from duplex import YIELD_BARGE_IN, PIVOT_ACK
from fit_duplex import DEST, WORK
from native_duplex import Native, build, durations
from replay import OUT, groups, manifest, sha
from trajectory import load, join


def replay_events(path):
    # Align archival point sets with outgoing squad memory offline. They are
    # considered only after choosing the order and never reused on order change.
    header, ma, mi, pt = load(path)
    if header["faction"] != 0:
        raise ValueError("只支持苏军轨迹")
    _, pairs = join(ma, mi, pt)
    at = defaultdict(list)
    for j, row in enumerate(mi):
        at[row["t_sec"]].append(j)
    for i, m in enumerate(ma):
        items = []
        for j in at.pop(m["t_sec"], [None]):
            # First 12 ticks in episode 12 have no controllable squad. Keep
            # those real macro observations, with all micro candidates masked.
            x = np.zeros(635, dtype=np.float32)
            x[:52], x[100:164], x[208] = m["x"], m["h_in"], m["dt"]
            a = m["cand_idx"][:m["n_cands"]]
            x[209+a] = m["cand_bias"][:len(a)]
            x[240+a] = 1
            x[271:274] = (m["gate_mask"] >> np.arange(3)) & 1
            x[-1] = -1
            squad = -1
            if j is not None:
                row = mi[j]
                squad = int(row["sq_id"])
                assert m["dt"] == row["dt"]
                x[52:100], x[164:208] = row["x"], row["h_in"]
                x[228:240] = row["ord_bias"]
                x[259:271] = (row["ord_mask"] >> np.arange(12)) & 1
                if j in pairs:
                    p = pt[pairs[j]]
                    count = p["n_cands"]
                    x[274:274+16*count] = p["pf"][:count].flatten()
                    x[594:594+count] = p["base_sc"][:count]
                    x[614:614+count] = 1
                    x[-1] = row["chosen_ord"]
            items.append((squad, x))
        yield i, round(float(m["t_sec"]), 3), items
    if at:
        raise ValueError("小队观测缺少同时间宏观帧")


def shadow(lib, episode=12, output=None):
    entry = manifest()[episode]
    path = OUT/entry["path"]
    header, *_ = load(path)
    prompts = groups("反馈留出.txt")
    schedule = ((2,1), (3,2), (6,0), (7,4), (8,0), (9,10))
    frames, interrupts, sessions = [], [], {}
    counts = Counter()
    times = defaultdict(list)
    peaks = defaultdict(float)
    def sample(s):
        v = s.values()
        if not np.isfinite(v).all():
            raise ArithmeticError("流式状态非有限")
        for key, a, b in (("h",247,375), ("z",375,439), ("intent",439,503),
                          ("preview_h",617,745), ("control",809,814)):
            peaks[key] = max(peaks[key], float(np.abs(v[a:b]).max()))
        counts["finite_checks"] += 1
    def step(s, live):
        start = perf_counter_ns()
        choice = s.step()
        times["read"].append(perf_counter_ns()-start)
        if live:
            counts["requested"] += 1
            counts["immediate"] += int(choice[1] >= 0)
        return choice
    def speak(s, live, chars):
        out = ""
        for _ in range(chars):
            y = s.poll()
            if not y:
                break
            out += y.decode("utf8", "strict")
            counts["characters"] += 1
            step(s, live)
        return out

    next_interrupt = 24
    for tick, sec, items in replay_events(path):
        actions = []
        for sq, x in items:
            live = sq >= 0
            counts["micro" if live else "macro_only"] += 1
            if sq not in sessions:
                sessions[sq] = Native(lib)
            s = sessions[sq]
            busy = s.status()[4]
            start = perf_counter_ns()
            s.observe(x)
            choice = step(s, live)
            times["active_obs" if busy else "idle_obs"].append(perf_counter_ns()-start)
            sample(s)
            state = s.status()
            row = dict(squad=sq, action=choice, epoch=state[1], cursor=state[3])
            # Each channel gets four poll opportunities per frame. Always keep
            # a per-squad memory, including on frames crossing sentence boundaries.
            row["text"] = speak(s, live, 4) if live else ""
            if live and tick >= next_interrupt and s.status()[4] and row["text"]:
                progress = s.status()[3]
                remaining = utterance(clone(s))
                group, target = schedule[len(interrupts)%len(schedule)]
                if .2 <= progress/(progress+len(remaining)) <= .7 and x[259+target]:
                    line = prompts[group][(len(interrupts)//len(schedule))%6]
                    raw = line.encode()
                    event = dict(tick=tick, seconds=sec, squad=sq, before=choice, user=line,
                                 target_micro=target, old_epoch=state[1], old_cursor=progress,
                                 prefix_chunk=row["text"], discarded_suffix=remaining, chunks=[])
                    for j, (chunk, dt) in enumerate(((raw[:1],.002), (raw[1:8],.021), (raw[8:],.043))):
                        start = perf_counter_ns()
                        s.push(chunk, dt, j==2)
                        a = step(s, live)
                        times["final" if j==2 else "partial"].append(perf_counter_ns()-start)
                        sample(s)
                        status = s.status()
                        event["chunks"].append(dict(dt=dt, hex=chunk.hex(), mode=status[0],
                                                    action=a, epoch=status[1]))
                        if j == 0:
                            counts["yielded"] += int(status[0]==YIELD_BARGE_IN and not status[4])
                        if j < 2 and (s.poll() or a != choice):
                            raise AssertionError("旧句泄漏或未完成输入产生抖动")
                    counts["pivoted"] += int(status[0]==PIVOT_ACK and status[1]>state[1])
                    event.update(after=a, hit=a[1]==target, switched=a[1]!=choice[1],
                                 new_text=speak(s, live, 4))
                    interrupts.append(event)
                    row["interrupt"] = len(interrupts)-1
                    next_interrupt = tick+29
            actions.append(row)
        frames.append(dict(tick=tick, seconds=sec, events=actions))
    counts["macro"] = len(frames)
    counts["squads"] = len(sessions)-int(-1 in sessions)
    assert len(frames) == int(header["n_mac"]) and counts["micro"] == int(header["n_mic"])
    counts["interrupts"] = len(interrupts)
    counts["hit"] = sum(e["hit"] for e in interrupts)
    counts["changed_to_target"] = sum(e["switched"] and e["hit"] for e in interrupts)
    counts["conflicts"] = sum(e["target_micro"] != e["before"][1] for e in interrupts)
    stats = dict(episode=episode, trajectory=entry, counts=dict(counts), max_abs=dict(peaks),
                 elapsed_game_seconds=frames[-1]["seconds"]-frames[0]["seconds"],
                 latency={k:durations(v) for k,v in times.items()}, nonblocking=counts["immediate"]/counts["requested"])
    if output is not None:
        if not any(output.resolve().is_relative_to(d.resolve()) for d in (DEST, WORK)):
            raise ValueError("演示日志必须保存在第三阶段目录中")
        output.write_text(json.dumps(dict(summary=stats, interrupts=interrupts, frames=frames),
                                     ensure_ascii=False, allow_nan=False, separators=(",",":")), encoding="utf8")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, choices=range(12,17), default=12)
    ap.add_argument("-o", type=Path, default=DEST/"duplex_trace_demo.json")
    args = ap.parse_args()
    lib = build()
    assert lib.d_load(os.fsencode(DEST/"unified_duplex.mja"))
    print(shadow(lib, args.episode, args.o))
