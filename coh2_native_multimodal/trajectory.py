"""Binary GYM2 records. One file is one episode. Never open a game file for writing."""
from collections import defaultdict
from pathlib import Path
import numpy as np

I, F = "<i4", "<f4"
HEADER = np.dtype([(key, F if key in {
    "own_vp", "opp_vp", "game_sec", "t3_sec", "t4_sec", "fuel_earned",
    "temp_mac", "temp_mic", "temp_pt", "temp_gate", "total_reward"} else I)
    for key in ("magic faction diff winner own_vp opp_vp game_sec n_mac n_mic n_pt "
                "k_sq l_sq k_veh bldg_done units_done t3_done t4_done mt_done cmds_ok cmds_fail "
                "t3_sec t4_sec fuel_earned map_idx worker_id episode_id model_gen temp_mac temp_mic "
                "temp_pt temp_gate total_reward").split()])
MAC = np.dtype([("x", F, 52), ("h_in", F, 64), ("dt", F), ("t_sec", F),
                ("n_cands", I), ("cand_idx", I, 20), ("cand_bias", F, 20),
                ("chosen_ci", I), ("logp_cand", F), ("gate_mask", I), ("gate_taken", I),
                ("logp_gates", F), ("reward", F)])
MIC = np.dtype([("sq_id", I), ("x", F, 48), ("h_in", F, 44), ("dt", F), ("t_sec", F),
                ("ord_mask", I), ("ord_bias", F, 12), ("chosen_ord", I),
                ("logp_ord", F), ("reward", F)])
PT = np.dtype([("sq_h", F, 44), ("t_sec", F), ("n_cands", I), ("pf", F, (20, 16)),
               ("base_sc", F, 20), ("chosen_ci", I), ("logp_pt", F), ("reward", F)])


def check(ok, reason):
    if not np.all(ok):
        raise ValueError("invalid GYM2 " + reason)


def finite(rec):
    for key in rec.dtype.names:
        if rec[key].dtype.kind == "f":
            check(np.isfinite(rec[key]), key)


def load(path):
    path = Path(path)
    if path.suffix.lower() != ".traj":
        raise ValueError("expected completed .traj")
    with path.open("rb") as fp:
        head = np.fromfile(fp, HEADER, 1)
        check(len(head) == 1, "header")
        hdr = head[0]
        finite(hdr)
        check(hdr["magic"] == 0x47594d32 and hdr["faction"] in (0, 1), "magic/faction")
        counts = [int(hdr[k]) for k in ("n_mac", "n_mic", "n_pt")]
        kinds = (MAC, MIC, PT)
        check([0 <= n <= cap for n, cap in zip(counts, (3200, 32000, 16000))], "count")
        expected = HEADER.itemsize + sum(n*d.itemsize for n, d in zip(counts, kinds))
        check(path.stat().st_size == expected, "file size")
        ma, mi, pt = [np.fromfile(fp, kind, n) for kind, n in zip(kinds, counts)]
        check(list(map(len, (ma, mi, pt))) == counts and not fp.read(1), "short read")
    for rec in (ma, mi, pt):
        finite(rec)
        check(np.diff(rec["t_sec"]) >= 0, "time order")
    check(np.diff(ma["t_sec"]) > 0, "duplicate macro tick")
    check(ma["dt"] > 0, "macro dt")
    check(mi["dt"] > 0, "micro dt")
    for rec, lo in ((ma, 0), (pt, 1)):
        n, c = rec["n_cands"], rec["chosen_ci"]
        check((n >= lo) & (n <= 20), "candidate count")
        check(np.where(n == 0, c == -1, (c >= 0) & (c < n)), "candidate choice")
    idx = ma["cand_idx"][np.arange(20) < ma["n_cands"][:, None]]
    check((idx >= 0) & (idx <= 18), "macro index")
    check((ma["gate_mask"] & ~7 == 0) &
          (ma["gate_taken"] & ~ma["gate_mask"] == 0), "gate bits")
    check((mi["chosen_ord"] >= 0) & (mi["chosen_ord"] < 12), "order")
    check((mi["ord_mask"] & ~4095 == 0) &
          (mi["ord_mask"] >> mi["chosen_ord"] & 1 == 1), "order mask")
    return hdr, ma, mi, pt


def join(ma, mi, pt):
    """Prove the point association by timestamp AND exact outgoing squad memory.
    The next record for this squad carries this memory as h_in. Last rows have
    no witness. Never join by row number, time alone, or a nearest neighbor.
    """
    by_squad = defaultdict(list)
    for j, seq in enumerate(mi["sq_id"]):
        by_squad[int(seq)].append(j)
    by_t = {t: i for i, t in enumerate(ma["t_sec"])}
    point_keys = defaultdict(list)
    for k, row in enumerate(pt):
        point_keys[(row["t_sec"], row["sq_h"].tobytes())].append(k)
    witnesses = defaultdict(list)
    windows = []
    for indices in by_squad.values():
        for j, nxt in zip(indices, indices[1:]):
            check(mi[j]["t_sec"] < mi[nxt]["t_sec"], "duplicate squad tick")
            if mi[j]["chosen_ord"] <= 3:
                witnesses[(mi[j]["t_sec"], mi[nxt]["h_in"].tobytes())].append(j)
        for offset in range(len(indices)-2):
            rows = indices[offset:offset+3]
            macro = [by_t.get(mi[j]["t_sec"], -1) for j in rows]
            if macro[0] < 0 or macro != list(range(macro[0], macro[0]+3)):
                continue
            prev = indices[offset-1] if offset else -1
            if prev != -1 and by_t.get(mi[prev]["t_sec"]) != macro[0]-1:
                prev = -1
            windows.append((macro, rows, prev))
    pairs = {}
    for key, js in witnesses.items():
        ks = point_keys.get(key, ())
        if len(js) == len(ks) == 1:
            j, k = js[0], ks[0]
            order = mi[j]["chosen_ord"]
            pf = pt[k]["pf"][:pt[k]["n_cands"]]
            check(pf[:, 14] == (1., -1., 0., 0.)[order], "point order feature")
            check(pf[:, 15] == (0., 0., .5, 1.)[order], "point order feature")
            pairs[j] = k
    return windows, pairs
