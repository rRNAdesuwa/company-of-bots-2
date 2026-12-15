"""Re-score both warm starts and controls. No optimization and no live access."""
import json
import os
import sys
from statistics import mean

import cpu4
import torch

from barge import barge, utterance
from broadcast import MIN_MARGIN
from checks_duplex import audit, gradient_paths
from data import select
from duplex import read_duplex
from fit_duplex import WORK, DEST, SEEDS
from fit_stream import restore
from native_duplex import build, export_duplex, inputs, Native, parity
from package_phase2 import broadcast_scores
from polish import rich_class, references_all
from replay import ROOT, DIR, PUB, CORPUS, dataset, manifest, sha, write
from score_stream import score, aggregate, obedience, LABELS
from shadow_duplex import shadow


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@torch.no_grad()
def streaming_comments(lib, pool):
    # No prefix filtering in evaluation. Count pre-gate errors AND coverage.
    x = inputs(pool)
    hits = spoken = accepted = nonempty = 0
    refs = references_all()
    choices, prev, lines, margins = [], [], [], []
    for i, row in enumerate(x):
        s = Native(lib, pool["previous"][i])
        s.observe(row)
        choices.append(s.step())
        text = utterance(s)
        assert all(0x4e00 <= ord(ch) <= 0x9fff or 0x3000 <= ord(ch) <= 0x303f for ch in text)
        lines.append(text)
        debug = s.values()
        prev.append(debug[503:553].tolist())
        margins.append(float(debug[830]))
    labels = rich_class(pool, torch.tensor(choices), torch.tensor(prev))
    errors = []
    for i, (text, level, ix) in enumerate(zip(lines, margins, labels.tolist())):
        correct = text == refs[ix]
        ok = bool(text) and level >= MIN_MARGIN
        nonempty += int(bool(text))
        hits += int(correct)
        spoken += int(ok)
        accepted += int(ok and correct)
        if ok and not correct and len(errors)<10:
            errors.append(dict(row=i, text=text, reference=refs[ix]))
    n = len(lines)
    return dict(n=n, utf8=1., nonempty=nonempty, exact_n=hits, exact=hits/n, margin=MIN_MARGIN,
                spoken=spoken, coverage=spoken/n, accepted_correct=accepted,
                accepted_exact=accepted/max(1, spoken), errors=errors)


def core(s):
    return dict(joint=s["direct"]["joint"], nll=s["direct"]["nll"], mse=s["mse"], value_mse=s["value_mse"])


def gate_checks(r):
    a, b, c = [core(r["means"][name]) for name in ("action", "closed", "duplex")]
    g = dict(windows=r["windows"]==21456 and r["complete"]==21276,
             joint=c["joint"]>=max(.6316,b["joint"]) and c["joint"]>a["joint"],
             nll=c["nll"]<=min(1.11146,b["nll"]) and c["nll"]<a["nll"],
             latent=c["mse"]<=.08507 and c["mse"]<=b["mse"]+1.e-7,
             value=c["value_mse"]<=min(.02720,b["value_mse"]))
    for seed in SEEDS:
        k = str(seed)
        v = r["seeds"][k]
        before, after = core(v["scores"]["closed"]), core(v["scores"]["duplex"])
        g[k+"_paired"] = (after["joint"] >= before["joint"] and after["nll"] <= before["nll"]
                           and after["mse"] <= before["mse"]+1.e-7 and after["value_mse"] <= before["value_mse"])
        for axis in ("macro", "micro", "point"):
            p, q = (v["scores"][arm]["direct"] for arm in ("closed","duplex"))
            g[k+"_direct_"+axis] = q[axis]>=p[axis] and q[axis+"_nll"]<=p[axis+"_nll"]+1.e-7
        for name in LABELS:
            old = v["feedback"]["closed"][name]
            new = v["feedback"]["duplex"][name]
            g[k+"_"+name+"_persistent"] = (new["mean_later"]>=old["mean_later"] and
                new["all_steps"]>=old["all_steps"] and new["all_steps_usable"]>=old["all_steps_usable"])
        f = v["streaming"]
        g[k+"_broadcast"] = (f["utf8"]==1 and f["accepted_exact"]>=max(.99,r["phase2_broadcast"]["accepted_exact"])
                             and f["coverage"]>=r["phase2_broadcast"]["coverage"])
        g[k+"_no_embedding"] = v["audit"]["embedding_layers"]==0 and not v["audit"]["event_forbidden"]
        g[k+"_gradient"] = v["gradients"]["disconnected_without_straight_through"] and all(
            x>0 for row in v["gradients"]["norms"].values() for x in row.values())
        g[k+"_numerics"] = all(p["maximum"]<1.e-4 and p["obs"]>=300 for p in v["parity"].values())
        test = v["barge"]
        t = test["total"]
        g[k+"_yield"] = (test["phrases"]==60 and .2<=test["progress"][0]<=test["progress"][1]<=.7
                         and t["yield_rate"]>=.98 and t["utf8_rate"]==1 and t["pivot_rate"]>=.98)
        g[k+"_next"] = (t["next_rate"]>=.85 and t["conflict_next_rate"]>=.85 and t["same_frame_rate"]>=.85)
        g[k+"_nonblocking"] = test["nonblocking"]==1 and all(test["latency"][m]["median_ms"]<.5
                                      for m in ("active_obs","final","partial","read"))
        g[k+"_partial"] = (t["no_jitter_rate"]==t["split_equal_rate"]==1 and t["next"]>=t["whole_next"]
                           and test["max_abs_split"]<1.e-4 and test["hidden_peak"]<32)
    for label in LABELS:
        compare = r["feedback_means"][label]
        g[label+"_all_four_means"] = all(x>=y for x,y in zip(compare["duplex"],compare["closed"]))
    demo = r["shadow"]
    n = demo["counts"]
    g["episode"] = (n["macro"]==1007 and n["micro"]==5520 and n["changed_to_target"]>0 and
                    n["yielded"]==n["interrupts"] and n["finite_checks"]>=n["micro"] and
                    demo["nonblocking"]==1 and demo["latency"]["active_obs"]["median_ms"]<.5 and
                    demo["max_abs"]["h"]<32 and demo["max_abs"]["preview_h"]<32)
    return g


def verify():
    assert torch.get_num_threads()==4
    WORK.mkdir(parents=True, exist_ok=True)
    baseline = read(PUB/"metrics.json")
    assert manifest()==baseline["episodes"]
    for filename in ("反馈留出.txt", "反馈训练.txt", "解说.txt", "联动解说.txt"):
        assert sha(CORPUS/filename)==baseline["compliance"]["corpus"]["files"][filename]["sha256"]
    pool, info = dataset(read_duplex(DEST/"inference.pt"), "confirm")
    old = baseline["scores_broadcast"]["confirm"]
    result = dict(schema=4, fold="confirm", episodes=info, windows=len(pool["tick"]),
                  complete=int((pool["choice"]>=0).all(1).sum()), phase2_metrics=sha(PUB/"metrics.json"),
                  phase2_broadcast={k:v for k,v in old.items() if k not in ("examples","top")},
                  environment=dict(python=sys.version, torch=str(torch.__version__),
                                  omp=os.environ["OMP_NUM_THREADS"], mkl=os.environ["MKL_NUM_THREADS"],
                                  threads=torch.get_num_threads()), seeds={})
    libs = {"c11":build(), "cpp17":build(True)}
    for seed in SEEDS:
        key = str(seed)
        path = DEST/("inference.pt" if seed==42 else "inference_73.pt")
        net = read_duplex(path)
        fit = read(DEST/f"fit_{seed}.json")
        assert fit["weights"]==sha(path)
        assert all(sha(ROOT/k)==v for k,v in fit["sources"].items())
        mja = export_duplex(net, DEST/("unified_duplex.mja" if seed==42 else "unified_duplex_73.mja"))
        v = result["seeds"][key] = dict(fit=fit, binary=dict(sha256=sha(mja), bytes=mja.stat().st_size),
                                      scores={}, feedback={}, parity={})
        for arm in ("action","closed","duplex"):
            if arm != "duplex":
                ckpt = DIR/f"{arm}_{seed}.pt"
                assert sha(ckpt)==baseline["runs"][ckpt.stem]["weights"]
                model = restore(ckpt)
            else:
                model = net
            sc = v["scores"][arm] = score(model, pool)
            print(seed, arm, core(sc), flush=True)
            if arm != "duplex":
                ref = core(baseline["scores"]["confirm"][ckpt.stem])
                assert max(abs(x-ref[k]) for k,x in core(sc).items())<1.e-6
            if arm != "action":
                f = v["feedback"][arm] = obedience(model, pool)
                if arm == "closed":
                    gold = baseline["prompts"]["confirm_"+ckpt.stem]
                    for label in LABELS:
                        assert [e["top1"] for e in f[label]["steps"]]==[e["top1"] for e in gold[label]["steps"]]
        b = select(pool, slice(0,128))
        v["audit"] = audit(net,b)
        v["gradients"] = gradient_paths(net,b)
        v["broadcast"] = broadcast_scores(net,pool)
        for lang, lib in libs.items():
            assert lib.d_load(os.fsencode(mja))
            v["parity"][lang] = parity(lib,net,pool,60)
            print(seed, lang, v["parity"][lang]["maximum"], flush=True)
        c = libs["c11"]
        v["barge"] = barge(c, pool)
        print(seed,"barge", v["barge"]["total"],flush=True)
        if seed==42:
            result["shadow"] = shadow(c, 12, DEST/"duplex_trace_demo.json")
            result["trace_sha256"] = sha(DEST/"duplex_trace_demo.json")
            print("shadow",result["shadow"]["counts"],flush=True)
        v["streaming"] = streaming_comments(c,pool)
        print(seed,"stream",v["streaming"],flush=True)
        write(WORK/"progress.json",result)
    result["means"] = {arm:aggregate([v["scores"][arm] for v in result["seeds"].values()])
                       for arm in ("action","closed","duplex")}
    result["feedback_means"] = {
        label:{arm:[mean(s["feedback"][arm][label]["steps"][j]["top1"] for s in result["seeds"].values())
                    for j in range(4)] for arm in ("closed","duplex")} for label in LABELS}
    result["gates"] = gate_checks(result)
    result["all_passed"] = all(result["gates"].values())
    result["sources"] = {str(p.relative_to(ROOT)):sha(p) for p in
                         [*sorted(ROOT.glob("*.py")), *sorted((ROOT/"c_runtime").glob("*.h")),
                          *sorted((ROOT/"c_runtime").glob("*.c")),ROOT/"episodes.json"]}
    write(DEST/"metrics.json",result)
    print(result["gates"],flush=True)
    if not result["all_passed"]:
        raise SystemExit("未通过全部验收")


if __name__=="__main__":
    verify()
