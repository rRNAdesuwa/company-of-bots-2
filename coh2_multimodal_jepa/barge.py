"""Paired interventions in an actual active C decoder. No targets in the runtime."""
import ctypes as ct
import math
import os
from collections import Counter
from time import perf_counter_ns

import cpu4
import numpy as np
import torch

from duplex import YIELD_BARGE_IN, PIVOT_ACK, read_duplex
from fit_duplex import DEST
from native_duplex import Native, inputs, build, durations
from replay import groups, targets, consecutive, dataset
from score_stream import LABELS


def clone(s):
    twin = Native(s.lib)
    ct.memmove(twin.handle, s.handle, s.lib.sizes[1])
    return twin


def utterance(s):
    data = bytearray()
    for _ in range(21):
        b = s.poll()
        if not b:
            break
        data.extend(b)
    return data.decode("utf8", "strict")


def trials(d, cap=256):
    # Identical starts, direction and phrase assignment to score_stream.obedience.
    w = consecutive(d, 4)
    phrases = groups("反馈留出.txt")
    for k, (axis, ok, lo, hi) in enumerate(targets(d)):
        valid = w[ok[w].all(1)]
        draw = torch.randperm(len(valid), generator=torch.Generator().manual_seed(8911+k))
        take = valid[draw[:cap]]
        for j, label in enumerate((lo, hi)):
            for i, pair in enumerate(take):
                yield LABELS[k], axis, pair.tolist(), label[pair].tolist(), phrases[2*k+j][i%6]


def barge(lib, pool, cap=256):
    x = inputs(pool)
    rng = np.random.default_rng(4021)
    totals = Counter()
    axes = {k:Counter() for k in LABELS}
    seen = set()
    examples = []
    timing = {kind:[] for kind in ("read", "initial_obs", "active_obs", "partial", "final", "poll")}
    progress = []
    max_error = peak = 0.
    def step(s):
        start = perf_counter_ns()
        value = s.step()
        timing["read"].append(perf_counter_ns()-start)
        totals["reads"] += 1
        totals["immediate"] += int(value[1] >= 0)
        return value
    def observe(s, row, kind):
        start = perf_counter_ns()
        s.observe(x[row])
        result = step(s)
        timing[kind].append(perf_counter_ns()-start)
        return result
    def check(s):
        nonlocal peak
        a = s.values()
        assert np.isfinite(a).all()
        peak = max(peak, float(np.abs(a[247:375]).max()), float(np.abs(a[617:745]).max()))
        return a
    for name, axis, ids, y, line in trials(pool, cap):
        record = Counter(attempts=1)
        s = Native(lib, pool["previous"][ids[0]])
        before = observe(s, ids[0], "initial_obs")
        # The detached twin establishes length for scoring only. No decoder lookahead
        # is available to either test branch or the action stream.
        old = utterance(clone(s))
        if len(old) < 2:
            totals["no_speech"] += 1
            continue
        n = int(rng.integers(math.ceil(.2*len(old)), math.floor(.7*len(old))+1))
        prefix = ""
        for _ in range(n):
            start = perf_counter_ns()
            part = s.poll()
            timing["poll"].append(perf_counter_ns()-start)
            prefix += part.decode("utf8", "strict")
            assert step(s) == before
        assert prefix == old[:n] and s.status()[4]
        progress.append(n/len(old))
        old_epoch = s.status()[1]
        whole = clone(s)
        raw = line.encode()
        seen.add(line)
        cuts = (1, 5, len(raw)-1, len(raw))
        left = 0
        partial_actions = []
        yielded = False
        for j, right in enumerate(cuts):
            dt = (.001, .017, .103, .005)[j]
            final = right == len(raw)
            a = perf_counter_ns()
            s.push(raw[left:right], dt, final)
            choice = step(s)
            timing["final" if final else "partial"].append(perf_counter_ns()-a)
            check(s)
            if not j:
                state = s.status()
                yielded = state[0] == YIELD_BARGE_IN and not state[4] and state[2] == 1
            if not final:
                partial_actions.append(choice)
                yielded &= not s.poll() and s.status()[1] == old_epoch
            left = right
        whole.push(raw, .126, True)
        record["yield"] = int(yielded)
        record["utf8"] = int(prefix.encode().decode("utf8", "strict") == prefix)
        record["no_jitter"] = int(all(a == before for a in partial_actions))
        record["pivot"] = int(s.status()[0] == PIVOT_ACK and s.status()[1] == old_epoch+1)
        record["same_frame"] = int(choice[axis] == y[0])
        pivot_text = s.poll().decode("utf8", "strict")
        record["new_text"] = int(bool(pivot_text) and s.status()[1] > old_epoch)
        record["conflict"] = int(before[axis] != y[0])
        record["conflict_hit"] = record["conflict"]*record["same_frame"]
        same = choice == whole.step()
        # Measure the next *real* game frame, including point availability.
        for j, idx in enumerate(ids):
            if j:
                choice = observe(s, idx, "active_obs")
                whole.observe(x[idx])
                same &= choice == whole.step()
            cur = check(s)
            max_error = max(max_error, float(np.max(np.abs(cur[:617]-whole.values()[:617]))))
            if j == 1:
                next_choice = choice
                record["next"] = int(choice[axis] == y[j])
                record["conflict_next"] = record["conflict"]*record["next"]
                record["whole_next"] = int(whole.step()[axis] == y[j])
                record["available"] = int(choice[axis] >= 0)
                conditional = choice[axis]
                if axis == 2:
                    mask = pool["pmask"][idx].numpy()
                    conditional = np.where(mask, cur[226:246], -np.inf).argmax()
                record["conditional_next"] = int(conditional == y[j])
            if j:
                pivot_text += s.poll().decode("utf8", "strict")
        record["split_equal"] = int(same)
        totals.update(record)
        axes[name].update(record)
        if len(examples) < 12 and not record["next"]:
            examples.append(dict(group=name, text=line, episode=int(pool["episode"][ids[0]]),
                                 tick=int(pool["tick"][ids[0]]), prefix=prefix, old=before,
                                 target=y[:2], next=next_choice, new_prefix=pivot_text))
    def rates(c):
        d = dict(c)
        for key in ("yield", "utf8", "no_jitter", "pivot", "new_text", "same_frame", "next",
                    "whole_next", "conditional_next", "available", "split_equal"):
            d[key+"_rate"] = c[key]/max(1,c["attempts"])
        for key in ("conflict_hit", "conflict_next"):
            d[key+"_rate"] = c[key]/max(1,c["conflict"])
        return d
    return dict(total=rates(totals), axes={k:rates(v) for k,v in axes.items()}, phrases=len(seen),
                progress=[min(progress), max(progress)], max_abs_split=max_error, hidden_peak=peak,
                nonblocking=totals["immediate"]/totals["reads"], failures=examples,
                latency={k:durations(v) for k,v in timing.items()})


if __name__ == "__main__":
    from native_duplex import export_duplex, WORK
    from replay import write
    lib = build()
    for seed in (42,73):
        net = read_duplex(DEST/("inference.pt" if seed==42 else "inference_73.pt"))
        if seed==42:
            pool,_ = dataset(net,"confirm")
        path = export_duplex(net, WORK/f"test_{seed}.mja")
        assert lib.d_load(os.fsencode(path))
        out = barge(lib, pool)
        print(seed, out["total"], out["latency"], flush=True)
        print({k: (v["next_rate"],v["conditional_next_rate"]) for k,v in out["axes"].items()}, flush=True)
        write(WORK/f"barge_{seed}.json",out)
