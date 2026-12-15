#!/usr/bin/env python3
"""Audit paired Round 4.1 blind evaluations for coh2_sim_lab (authored by GPT-6.3-Astra, reviewed by Lead Architect)."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict, namedtuple

Z = 1.96
FIELDS = (
    "match_idx,seed,faction,diff,home_fuel_bias,map_id,spawn,slot,ai_pers,mic_period,"
    "model_win,model_loss,draw,truncated,end_reason,sim_sec,vp_model,vp_ai,kills,losses,"
    "veh_kills,med_tanks,at_guns,phase_reached,bldg_reached,phase2_sec,phase3_sec,"
    "bldg1_sec,bldg2_sec,bldg3_sec,bldg4_sec,first_at_sec,first_mt_sec,fuel_earned,"
    "upg_heal,upg_snare,ai_double_hmg,moe_bal"
).split(",")
Key = namedtuple("Key", "seed map_id spawn slot ai_pers mic_period")
Game = namedtuple("Game", "key outcome vp")
FLAGS = {"0": 0, "1": 1, "false": 0, "true": 1, "0.0": 0, "1.0": 1}


def pair_spec(spec):
    label, eq, paths = spec.partition("=")
    base, sep, cand = paths.rpartition(":")
    if len(base) >= 2 and base[-2] == ":" and base[-1].isalpha():
        base, cand = base[:-2], base[-1] + ":" + cand
    if not (eq and sep and label.strip() and base and cand):
        raise argparse.ArgumentTypeError("expected LABEL=BASE_CSV:CAND_CSV")
    return label.strip(), base, cand


def load(path):
    rows, cells = {}, Counter()
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path}: unexpected CSV schema")
        for row in reader:
            loc = f"{path}:{reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{loc}: wrong field count")
            try:
                idx = int(row["match_idx"])
                key = Key(*(row[k] for k in Key._fields))
                w, l, d, t = (FLAGS[row[k].strip().lower()] for k in FIELDS[10:14])
                vp = float(row["vp_model"]) - float(row["vp_ai"])
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{loc}: invalid data ({exc})") from exc
            if idx in rows:
                raise ValueError(f"{loc}: duplicate match_idx {idx}")
            if not all(s.strip() for s in key) or not math.isfinite(vp):
                raise ValueError(f"{loc}: blank pairing key or nonfinite VP")
            if w + l + d > 1 or not (w or l or d or t):
                raise ValueError(f"{loc}: inconsistent outcome flags")
            outcome = "Trunc" if t else "W" if w else "L" if l else "D"
            rows[idx] = Game(key, outcome, vp)
            cells[key[1:]] += 1
    n_tot = len(rows)
    dims = tuple(len(set(col)) for col in zip(*cells)) if cells else ()
    cell_counts = sorted(set(cells.values()))
    if (n_tot == 0 or dims != (5, 2, 2, 4, 4) or len(cells) != 320
            or {k[1] for k in cells} != {"0", "1"} or len(cell_counts) != 1):
        raise ValueError(f"{path}: N={n_tot}, dimensions={dims}, cells={len(cells)}, "
                         f"cell counts={cell_counts}. Expected balanced 5x2x2x4x4 (320 equal cells)")
    if min(rows) not in (0, 1) or max(rows) - min(rows) != n_tot - 1:
        raise ValueError(f"{path}: expected contiguous match_idx 0..{n_tot-1} or 1..{n_tot}")
    return rows


def wilson(w, n):
    if n <= 0:
        return None, None
    wr = w / n
    mid = (w + Z**2 / 2) / (n + Z**2)
    h = Z * math.sqrt(n * wr * (1 - wr) + Z**2 / 4) / (n + Z**2)
    return wr, [max(0.0, mid - h), min(1.0, mid + h)]


def outcomes(path, games, n_tot):
    counts = Counter(g.outcome for g in games)
    w, l, d, t = (counts[k] for k in ("W", "L", "D", "Trunc"))
    wr_cons, ci_cons = wilson(w, n_tot)
    wr_comp, ci_comp = wilson(w, w + l + d)
    return dict(path=path, N=n_tot, W=w, L=l, D=d, Trunc=t,
                conservative_wr=wr_cons, wilson95_cons=ci_cons,
                completed_wr=wr_comp, wilson95_comp=ci_comp,
                wr_lower=w / n_tot, wr_upper=(w + t) / n_tot)


def rates(pairs):
    n = len(pairs)
    b = sum(g.outcome == "W" for g, _ in pairs)
    c = sum(g.outcome == "W" for _, g in pairs)
    return dict(N=n, base_wr=b / n, cand_wr=c / n, dwr_pp=100 * (c - b) / n)


def mcnemar(a, b):
    m = a + b
    if m <= 1000:
        s = sum(math.comb(m, i) for i in range(min(a, b) + 1))
        return min(1.0, 2 * s / (1 << m)), "exact"
    return math.erfc(max(0, abs(a - b) - 1) / math.sqrt(2 * m)), "normal-cc"


def audit(label, base_path, cand_path):
    base, cand = load(base_path), load(cand_path)
    if base.keys() != cand.keys():
        raise ValueError(f"{label}: match_idx sets differ")
    n_tot = len(base)
    pairs, spawns, maps = [], defaultdict(list), defaultdict(list)
    for idx in sorted(base):
        b, c = base[idx], cand[idx]
        if b.key != c.key:
            raise ValueError(f"{label}: match_idx {idx}: {b.key} != {c.key}")
        pairs.append((b, c))
        spawns["Spawn" + b.key.spawn].append((b, c))
        maps[b.key.map_id].append((b, c))
    map_rates = {k: rates(v) for k, v in maps.items()}

    def worst(field):
        m = min(map_rates, key=lambda k: (map_rates[k][field], k))
        return dict(map_id=m, wr=map_rates[m][field])

    flips = Counter((c.outcome == "W", b.outcome == "W") for b, c in pairs)
    n10, n01 = flips[True, False], flips[False, True]
    p, method = mcnemar(n10, n01)
    delta = (n10 - n01) / n_tot
    h = Z * math.sqrt(max(0.0, ((n10 + n01) / n_tot - delta**2) / n_tot))
    dv = [c.vp - b.vp for b, c in pairs]
    mean = math.fsum(dv) / n_tot
    margin = Z * math.sqrt(math.fsum((x - mean)**2 for x in dv) / (n_tot - 1) / n_tot)
    vp = sorted(g.vp for g in cand.values())
    tail = {}
    for pct in (50, 90, 95, 99):
        i, rem = divmod((n_tot - 1) * pct, 100)
        tail[f"P{pct}"] = vp[i] + (vp[min(n_tot - 1, i + 1)] - vp[i]) * rem / 100
    for t in (-100, -50):
        tail[f"P(VP > {t})"] = sum(x > t for x in vp) / n_tot
    return dict(label=label, **rates(pairs), base=outcomes(base_path, base.values(), n_tot),
                cand=outcomes(cand_path, cand.values(), n_tot), n10=n10, n01=n01,
                dwr_ci95_pp=[100 * (delta - h), 100 * (delta + h)], p=p, method=method,
                spawns={k: rates(v) for k, v in spawns.items()},
                base_worst=worst("base_wr"), cand_worst=worst("cand_wr"),
                dvp_mean=mean, dvp_ci95=[mean - margin, mean + margin], cand_vp=tail)


def table(header, rows):
    data = [header.split("|")] + [[str(x).replace("|", r"\|") for x in row] for row in rows]
    widths = [max(3, *map(len, col)) for col in zip(*data)]
    data.insert(1, ["-" * w for w in widths])
    return "\n".join("| " + " | ".join(x.ljust(w) for x, w in zip(row, widths)) + " |"
                     for row in data)


def render(results):
    def interval(x, ci, fmt="+.2f"):
        return "n/a" if x is None else f"{x:{fmt}} [{ci[0]:{fmt}}, {ci[1]:{fmt}}]"

    def change(s):
        return f"{s['base_wr']:.2%} -> {s['cand_wr']:.2%} ({s['dwr_pp']:+.2f})"

    def worst(s):
        return f"{s['map_id']} {s['wr']:.2%}"

    runs, tests, groups, tails = [], [], [], []
    for r in results:
        name = r["label"]
        for side in ("base", "cand"):
            o = r[side]
            runs.append((name, side, r["N"], o["W"], o["L"], o["D"], o["Trunc"],
                         interval(o["conservative_wr"], o["wilson95_cons"], ".2%"),
                         f"{o['wr_lower']:.2%} .. {o['wr_upper']:.2%}"))
        tests.append((name, r["n10"], r["n01"], interval(r["dwr_pp"], r["dwr_ci95_pp"]),
                      r["method"], f"{r['p']:.6g}", f"{r['p_holm']:.6g}",
                      interval(r["dvp_mean"], r["dvp_ci95"])))
        groups.append((name, change(r["spawns"]["Spawn0"]), change(r["spawns"]["Spawn1"]),
                       worst(r["base_worst"]) + " -> " + worst(r["cand_worst"])))
        v = r["cand_vp"]
        tails.append((name, *(f"{v[k]:.2f}" for k in ("P50", "P90", "P95", "P99")),
                      f"{v['P(VP > -100)']:.2%}", f"{v['P(VP > -50)']:.2%}"))
    return "\n\n".join([
        "# Round 4.1 paired audit",
        "All pairing and factorial checks passed. Conservative WR = W/N (truncations counted as non-wins).\n"
        "WR bounds = [W/N, (W+Trunc)/N]. Changes are candidate minus base.\n"
        "n10 = candidate-only wins, n01 = base-only wins. VP = vp_model - vp_ai.",
        table("Pair|Run|N|W|L|D|Trunc|Conservative WR [Wilson 95%]|WR bounds", runs),
        table("Pair|n10|n01|dWR pp [Wald 95%]|McNemar|p|Holm p|dVP [95%]", tests),
        table("Pair|Spawn0 (dWR pp)|Spawn1 (dWR pp)|Worst map WR (base -> cand)", groups),
        table("Candidate|VP P50|P90|P95|P99|P(VP > -100)|P(VP > -50)", tails),
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", required=True, type=pair_spec,
                        metavar="LABEL=BASE_CSV:CAND_CSV")
    parser.add_argument("--json-out")
    parser.add_argument("--md-out")
    args = parser.parse_args()
    try:
        results = [audit(*spec) for spec in args.pair]
        adjusted = 0.0
        for i, r in enumerate(sorted(results, key=lambda x: x["p"])):
            adjusted = max(adjusted, min(1.0, (len(results) - i) * r["p"]))
            r["p_holm"] = adjusted
        report = render(results)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as file:
                json.dump({"pairs": results}, file, indent=2, ensure_ascii=False, allow_nan=False)
                file.write("\n")
        if args.md_out:
            with open(args.md_out, "w", encoding="utf-8") as file:
                file.write(report)
        print(report, end="")
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
