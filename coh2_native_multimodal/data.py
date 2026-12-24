"""GYM2 replay and Chinese-only numerical fixtures for the old ABI tests."""
import numpy as np
import torch

import trajectory
from model import pack, ACT


def instruction(code, variant=0):
    return (
        ("造工兵，占近油点。","造工兵，占远油点。","造工兵，占近地块。","造工兵，占远地块。",
         "造步兵，占近油点。","造步兵，占远油点。","造步兵，占近地块。","造步兵，占远地块。"),
        ("工兵拿近油。","工兵拿远油。","工兵拿近地。","工兵拿远地。",
         "步兵拿近油。","步兵拿远油。","步兵拿近地。","步兵拿远地。"),
        ("近处的油给工兵。","远处的油给工兵。","近地让工兵去。","远地让工兵去。",
         "步兵去近油。","步兵去远油。","近地交给步兵。","远地交给步兵。")
    )[variant][code]


def confirmation(code):
    return ("工兵去近油点。","工兵去远油点。","工兵去近地块。","工兵去远地块。",
            "步兵去近油点。","步兵去远油点。","步兵去近地块。","步兵去远地块。")[code]


def dialogue(x, vp, alternate=False):
    if vp:
        return ("谁领先？" if alternate else "比分？"), ("平分。" if x[9] == 0 else
            ("我方领先。" if x[9] > 0 else "我方落后。"))
    return ("油够吗？" if alternate else "油量？"), ("燃油充足。" if x[1] > .5 else "燃油不足。")


def chinese_fixture(d, instructions, vp):
    dialogs = [dialogue(x, score, i%2) for i, (x, score) in enumerate(zip(d["mx"][:, 0], vp))]
    ack = (np.arange(len(dialogs)) % 3 == 0) & (d["has_command"] > 0)
    d["ack"] = ack
    for i in np.flatnonzero(ack):
        dialogs[i] = ("", confirmation(d["code"][i]))
    batch = {key: torch.from_numpy(np.ascontiguousarray(x)) for key, x in d.items()}
    batch["command"] = pack(instructions)
    batch["question"] = pack([q for q, _ in dialogs])
    batch["reply"] = pack([a for _, a in dialogs])
    return batch


def arrays(n, p=20):
    def zeros(*dims, dtype=np.float32):
        return np.zeros((n, *dims), dtype=dtype)
    return dict(mx=zeros(3, 52), sx=zeros(3, 48), hm=zeros(64), hs=zeros(44),
                dt=zeros(3, 1)+1.5, pf=zeros(p, 16), pmask=zeros(p, dtype=bool),
                pbias=zeros(p), mbias=zeros(19), mmask=zeros(19, dtype=bool),
                sbias=zeros(12), smask=zeros(12, dtype=bool), temp=zeros(4)+1,
                choice=zeros(3, dtype=np.int64)-1, gates=zeros(3), gmask=zeros(3),
                previous=zeros(ACT), old_logp=zeros(4), value_target=zeros(),
                has_command=zeros(), code=zeros(dtype=np.int64)-1)


def synthetic(n, seed, *, fixed_code=None, variant=None):
    """A two-step controlled counterfactual exercise, not a game simulator.
    Initial field and candidate permutations are sampled independently of all orders.
    """
    rng = np.random.default_rng(seed)
    d = arrays(n, 4)
    rand = lambda lo, hi: rng.uniform(lo, hi, n)
    x, s, pf = d["mx"][:, 0], d["sx"][:, 0], d["pf"]
    x[:, 0] = rand(.65, 1.4)
    x[:, 1] = rand(.02, .98)
    x[:, 2] = rand(.15, .8)
    x[:, 3:6] = rng.uniform(.3, 1., (n, 3))
    x[:, 6] = rand(.06, .50)
    x[:, 7:9] = rng.uniform(.15, 1., (n, 2))
    x[:, 9] = x[:, 7]-x[:, 8]
    x[:, 10] = rand(.06, .55)
    x[:, 11] = rng.integers(0, 3, n) / 3
    x[:, 12] = 1 - x[:, 11]
    x[:, 13] = rand(.05, .8)
    x[:, 14:16] = rng.integers(0, 2, (n, 2)) / 2
    x[:, 21] = .25
    x[:, 22] = rng.integers(1, 5, n) / 4
    x[:, 33] = rand(-.6, .6)
    x[:, 43] = x[:, 11]-x[:, 12]
    x[:, 44:46] = x[:, :2] > [.76, .5]
    s[:, 0] = .125
    s[:, 1:3] = 1
    s[:, 6] = x[:, 2] >= .2
    s[:, 9] = rand(-.8, .4)
    s[:, 10] = rand(-.5, .5)
    s[:, 11] = rand(.1, .5)
    s[:, 13] = x[:, 43]
    s[:, 22] = rand(.1, .6)
    s[:, 24] = s[:, 22]/(s[:, 22]+.1)
    s[:, 25], s[:, 26], s[:, 30] = 2, rand(.1, .7), 1.5
    s[:, 36], s[:, 38], s[:, 39] = x[:, 4]*4/3, x[:, 11], 1.5
    s[:, 41:43], s[:, 43:46], s[:, 47] = 2, 1, x[:, 10]
    # Two non-VP point types, near and far. Shuffle every row. No sampled order in pf.
    slots = rng.random((n, 4)).argsort(1)
    pf[:, :, 1] = slots < 2
    pf[:, :, 4] = .14 + .64*(slots % 2) + rng.uniform(-.045, .045, (n, 4))
    pf[:, :, 5] = rng.uniform(.2, 1, (n, 4))
    pf[:, :, 6] = 1.2-pf[:, :, 5]
    pf[:, :, 7] = 1
    pf[:, :, 12] = x[:, 9, None]
    pf[:, :, 13] = x[:, 43, None]
    s[:, 27] = np.where(slots == 0, pf[:, :, 4], 2).min(1)
    s[:, 28] = pf[:, :, 4].min(1)
    codes = rng.integers(0, 8, n) if fixed_code is None else np.full(n, fixed_code)
    infantry, land, far = codes >> 2, (codes >> 1) & 1, codes & 1
    d["code"][:] = codes
    d["choice"][:, 0] = 4+infantry
    d["choice"][:, 1] = 1+land
    d["choice"][:, 2] = (slots == (2*land+far)[:, None]).argmax(1)
    d["pmask"][:] = True
    d["mmask"][:, 4:6] = True
    d["smask"][:, 1:3] = True
    d["has_command"][:] = 1
    d["value_target"][:] = x[:, 9]
    d["dt"][:] = 4.5
    for t in (1, 2):
        m, u = d["mx"][:, t], d["sx"][:, t]
        m[:] = x
        u[:] = s
        m[:, 10] += t*4.5/1200
        m[:, 0] += x[:, 3]*t*.045 - np.where(infantry, .48, .34)
        m[:, 44] = m[:, 0] > .76
        m[:, 32] = .25
        # Short-horizon progress towards the selected point, no instant capture.
        u[:, 9] += t * .08 * (1-2*land.astype(float))
        u[:, 10] += t * .095 * (1-2*far.astype(float))
        u[:, 29] -= (1-land)/3
        u[:, 27] -= .025*t*(1-land)*(1-far)
        u[:, 47] = m[:, 10]
    variants = rng.integers(2, size=n) if variant is None else np.full(n, variant)
    cmds = [instruction(int(c), v) for c, v in zip(codes, variants)]
    return chinese_fixture(d, cmds, rng.integers(2, size=n))


def real(path, seed, limit=None, *, raw=False):
    hdr, ma, mi, pt = trajectory.load(path)
    windows, matched = trajectory.join(ma, mi, pt)
    if not windows:
        raise ValueError("no contiguous three-frame squad windows")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(windows))[:limit]
    d = arrays(len(order))
    steps = np.arange(3)
    returns = np.empty(len(ma), np.float32)
    tail = 0.
    for i in reversed(range(len(ma))):
        tail = float(ma[i]["reward"]) + .99*tail
        returns[i] = tail
    for i, index in enumerate(order):
        mid, sid, previous = windows[index]
        m, s = ma[mid[0]], mi[sid[0]]
        d["mx"][i], d["sx"][i] = ma[mid]["x"], mi[sid]["x"]
        d["dt"][i, :, 0] = ma[mid]["dt"]
        trajectory.check(ma[mid]["dt"] == mi[sid]["dt"], "tick mismatch")
        d["hm"][i], d["hs"][i] = m["h_in"], s["h_in"]
        ids = m["cand_idx"][:m["n_cands"]]
        trajectory.check(len(ids) == len(set(ids)), "duplicate macro candidates")
        d["mmask"][i, ids] = True
        d["mbias"][i, ids] = m["cand_bias"][:len(ids)]
        if len(ids):
            d["choice"][i, 0] = ids[m["chosen_ci"]]
        d["smask"][i] = s["ord_mask"] >> np.arange(12) & 1
        d["sbias"][i] = s["ord_bias"]
        d["choice"][i, 1] = s["chosen_ord"]
        d["gmask"][i] = m["gate_mask"] >> steps & 1
        d["gates"][i] = m["gate_taken"] >> steps & 1
        d["old_logp"][i] = [m["logp_cand"], s["logp_ord"], 0, m["logp_gates"]]
        d["value_target"][i] = returns[mid[0]]
        d["temp"][i] = [v if v > .05 else default for v, default in zip(
            [hdr["temp_mac"], hdr["temp_mic"], hdr["temp_pt"], hdr["temp_gate"]],
            [.5, .25, .3, .25])]
        if sid[0] in matched:
            p = pt[matched[sid[0]]]
            count = p["n_cands"]
            d["pf"][i, :count] = p["pf"][:count]
            d["pmask"][i, :count] = True
            d["pbias"][i, :count] = p["base_sc"][:count]
            d["choice"][i, 2] = p["chosen_ci"]
            d["old_logp"][i, 2] = p["logp_pt"]
        if mid[0]:
            last = ma[mid[0]-1]
            if last["chosen_ci"] >= 0:
                d["previous"][i, last["cand_idx"][last["chosen_ci"]]] = 1
            d["previous"][i, -3:] = ((last["gate_taken"] >> steps & 1)*2-1) * (
                last["gate_mask"] >> steps & 1)
        if previous != -1:
            d["previous"][i, 19+mi[previous]["chosen_ord"]] = 1
            if previous in matched:
                last = pt[matched[previous]]
                d["previous"][i, 31:47] = last["pf"][last["chosen_ci"]]
    info = {key: int(hdr[key]) for key in ("faction", "diff", "map_idx", "worker_id",
            "episode_id", "model_gen", "n_mac", "n_mic", "n_pt")}
    info.update(windows=len(windows), matched=len(matched), sampled=len(order))
    if raw:
        d["tick"] = np.asarray([windows[j][0][0] for j in order], dtype=np.int64)
        d["squad"] = np.asarray([mi[windows[j][1][0]]["sq_id"] for j in order], dtype=np.int64)
        d["time"] = ma["t_sec"][d["tick"]]
        for key in ("code", "has_command", "old_logp"):
            del d[key]
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in d.items()}, info
    # No user commands are stored by GYM2. Only observational QA targets are generated.
    return chinese_fixture(d, [""]*len(order),
                        rng.integers(2, size=len(order))), info


def select(d, index):
    return {key: value[index] for key, value in d.items()}


def combine(*batches):
    result = {}
    for key in batches[0]:
        parts = [d[key] for d in batches]
        width = max(x.size(1) for x in parts) if parts[0].ndim > 1 else 0
        if width:
            pad = -1 if key in ("command", "question", "reply") else 0
            parts = [torch.nn.functional.pad(x, (0, 0)*(x.ndim-2)+(0, width-x.size(1)), value=pad)
                     for x in parts]
        result[key] = torch.cat(parts)
    return result
