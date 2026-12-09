"""Train multi-unit opening play from replay-disjoint, authenticated demonstrations."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..actions import OPS
from .corpus import digest, replace_when_ready, save_json
from .features import CANDIDATE_NAMES, GLOBAL_NAMES
from .policy import CATALOGUE_PATH, load_checkpoint
from .squad_data import load_game
from .squad_policy import CAP, SQUAD_SCHEMA, SquadLiquidPolicy
from .train import batch_pass, collate


PRODUCE = OPS.index(3)


def load_cohort(run, keys, split, templates):
    windows, stats = [], Counter()
    for key in keys:
        receipt = run/"features"/(key+".json")
        while not receipt.exists():
            preparation = json.loads((run/"PREPARATION.json").read_bytes())
            if preparation["phase"] in ("failed","finished"):
                raise RuntimeError(f"Missing committed replay {key} in {preparation['phase']} preparation")
            time.sleep(4)
        current, counts = load_game(receipt.parent,key,split,templates)
        windows.extend(current)
        stats.update(counts)
    return windows, stats


def batches(windows, size, seed=None):
    groups = defaultdict(list)
    for w in windows:
        groups[len(w.g)].append(w)
    rng = random.Random(seed)
    result = []
    for group in groups.values():
        if seed is not None:
            rng.shuffle(group)
        result.extend(group[i:i+size] for i in range(0,len(group),size))
    if seed is not None:
        rng.shuffle(result)
    return result


def objective_pass(model, windows, device, weights, positive_weight, factory_weight):
    data = collate(windows,device)
    base_loss, x, _ = batch_pass(model,data,weights)
    t = len(windows[0].g)
    goals = np.concatenate([w.objectives + np.array([i*t,0,0]) for i,w in enumerate(windows)])
    goals = torch.from_numpy(goals).to(device)
    active = torch.zeros_like(x["eligible"])
    frame,actor,op,_,target,_ = data[5].T
    active[frame,actor] = True
    production = torch.zeros_like(active)
    factories = op == PRODUCE
    production[frame[factories],actor[factories]] = True
    strategic = torch.zeros_like(active)
    f,a,k = goals.T
    strategic[f,a] = True
    eligible = x["eligible"]
    can_plan = active & x["capture_actor"]
    if eligible.any():
        signal = F.binary_cross_entropy_with_logits(x["issue"][eligible],active[eligible].float(),reduction="none")
        multiplier = 1. + (weights[PRODUCE]-1.)*production[eligible].float()
        issue_loss = (signal*multiplier).sum()/multiplier.sum()
    else:
        issue_loss = base_loss*0
    if can_plan.any():
        gate_loss = F.binary_cross_entropy_with_logits(x["objective"][can_plan], strategic[can_plan].float(),
                                                       pos_weight=weights.new_tensor(positive_weight))
    else:
        gate_loss = base_loss*0
    ptr_correct = 0
    ptr_loss = base_loss*0
    if len(f):
        if not (x["capture_actor"][f,a].all() and x["available_points"][f,k].all()):
            raise ValueError("Capture objective is outside its admitted player-view options")
        v = model.variant_logits(x,f,a,torch.full_like(f,CAP)).argmax(-1)
        goal = model.goal_features(x,f,a,v)
        pointer = model.target_logits(x,f,a,v,goal).masked_fill(~x["available_points"][f],-1e4)
        ptr_loss = F.cross_entropy(pointer,k)
        ptr_correct = (pointer.argmax(-1) == k).sum().item()
    loss = .65*base_loss + issue_loss + gate_loss + .5*ptr_loss
    if factory_weight:
        can_produce = x["opcode"][...,PRODUCE] > -1e4
        if can_produce.any():
            # Balance occasional production orders against idle factory observations.
            # The deployed probability is the unit's activation times its conditional opcode.
            issue = F.logsigmoid(x["issue"][can_produce])
            logp = issue + x["opcode"][can_produce].log_softmax(-1)[:,PRODUCE]
            build = production[can_produce]
            parts = []
            if build.any():
                parts.append(-logp[build].mean())
            if (~build).any():
                parts.append(-torch.log1p(-logp[~build].exp().clamp(max=1.-1e-6)).mean())
            loss = loss + factory_weight*torch.stack(parts).mean()
    observed = torch.zeros_like(active)
    good = (op == CAP) & (target >= 0) & x["available_points"][frame,target.clamp_min(0)]
    observed[frame[good],actor[good]] = True
    return loss,x,active,strategic,observed,production,ptr_correct,len(goals)


def matches(pred,truth):
    return dict(tp=int((pred & truth).sum()), predicted=int(pred.sum()), demonstrated=int(truth.sum()))


def rates(counts):
    tp, p, n = (counts.get(k,0) for k in ("tp","predicted","demonstrated"))
    return dict(counts, precision=tp/max(1,p), recall=tp/max(1,n), f1=2*tp/max(1,p+n))


@torch.no_grad()
def validate(model, windows, batch_size, device, weights, legacy=False, positive_weight=5.,factory_weight=0.):
    model.eval()
    totals, actor_counts, objective_counts, raw_counts, opening_counts, production_counts = (Counter() for _ in range(6))
    for batch in batches(windows,batch_size):
        loss,x,active,goals,observed,production,correct,n = objective_pass(
            model,batch,device,weights,positive_weight,factory_weight)
        if legacy:
            _,op,actor = model.choices(x)
            chosen = torch.zeros_like(active)
            chosen[torch.arange(len(actor), device=device),actor] = (x["event"] >= 0) & x["eligible"].any(-1)
            cap = chosen & (op == CAP)[:,None]
            build = chosen & (op == PRODUCE)[:,None]
        else:
            chosen = model.greedy_orders(x)
            cap = chosen & x["capture_actor"] & (x["objective"] >= 0)
            build = chosen & ~cap & (model.ordinary_opcodes(x["opcode"]).argmax(-1)==PRODUCE)
        opening = torch.as_tensor(np.concatenate([w.opening for w in batch]),device=device)
        count = len(opening)
        totals.update(dict(frames=count,opening_frames=int(opening.sum()), loss=loss.item()*count,
                           multi_unit_frames=int((chosen.sum(-1)>1).sum()), pointer_correct=correct, pointer_labels=n))
        actor_counts.update(matches(chosen,active))
        objective_counts.update(matches(cap,goals))
        raw_counts.update(matches(cap,observed))
        opening_counts.update(matches(cap[opening],observed[opening]))
        production_counts.update(matches(build,production))
    return dict(selection_loss=totals["loss"]/totals["frames"],frames=totals["frames"],
                opening_frames=totals["opening_frames"],multi_unit_frames=totals["multi_unit_frames"],
                acting_units=rates(actor_counts),capture_objective=rates(objective_counts),
                explicit_capture=rates(raw_counts),opening_explicit_capture=rates(opening_counts),
                explicit_production=rates(production_counts),
                pointer_given_objective=dict(correct=totals["pointer_correct"],labels=totals["pointer_labels"]))


def train(args):
    import msvcrt
    run, out, parent = args.run.resolve(), args.output.resolve(), args.parent.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/"writer.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (out/"RESULT.json").exists():
            raise FileExistsError("This training stage is already complete")
        settings = dict(parent=str(parent),parent_sha256=args.sha256,learning_rate=args.lr,batch_size=args.batch,
                        epochs=args.epochs,seed=args.seed,train_games=args.train_games,validation_games=args.validation_games,
                        device=args.device,chunk_games=args.chunk_games,manifest_sha256=digest(run/"MANIFEST.json"),
                        objective_positive_weight=args.objective_positive_weight,production_weight=args.production_weight,
                        train_offset=args.train_offset,factory_weight=args.factory_weight)
        if digest(parent) != args.sha256:
            raise ValueError("Parent weights differ from the requested checkpoint")
        config = out/"SETTINGS.json"
        if config.exists() and json.loads(config.read_bytes()) != settings:
            raise ValueError("Resume requires the same cohort, weights and optimization settings")
        save_json(config,settings)
        manifest = json.loads((run/"MANIFEST.json").read_bytes())
        train_keys = manifest["splits"]["train"][args.train_offset:args.train_offset+args.train_games]
        val_keys = manifest["splits"]["validation"][:args.validation_games]
        if (len(train_keys) != args.train_games or len(val_keys) != args.validation_games
                or len(set(train_keys+val_keys)) != len(train_keys)+len(val_keys)):
            raise ValueError("Cohort outside the frozen replay split")
        device = torch.device(args.device)
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(args.seed)
        base = load_checkpoint(parent)
        lineage = torch.load(parent,map_location="cpu",weights_only=True).get("on_policy_replays",[])
        legacy = not isinstance(base,SquadLiquidPolicy)
        model = SquadLiquidPolicy(base.templates,base.width)
        missing,unexpected = model.load_state_dict(base.state_dict(),strict=False)
        if unexpected or set(missing) != ({"issue.weight","issue.bias","objective.weight","objective.bias",
                                           "value.weight","value.bias"} if legacy else set()):
            raise ValueError("Unexpected parent network structure")
        weights = torch.ones(len(model.opcodes),device=device)
        weights[CAP] = 3.
        weights[PRODUCE] = args.production_weight
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
        original = base.liquid.capacitance.detach().clone()
        progress = dict(phase="loading_validation",started=time.time(),optimizer_steps=0,**settings)
        status = out/"PROGRESS.json"
        def report(**updates):
            progress.update(updates,updated=time.time())
            save_json(status,progress)
        report()
        try:
            valid,val_stats = load_cohort(run,val_keys,"validation",model.templates)
            before = validate(model,valid,args.batch,device,weights,legacy=legacy,
                              positive_weight=args.objective_positive_weight,factory_weight=args.factory_weight)
            history = dict(parent_decoder="single_unit" if legacy else "multi_unit",
                           parent_validation=before,validation_data=dict(val_stats),epochs=[])
            steps,best,best_epoch,resume_epoch,resume_group = 0,math.inf,0,1,0
            total,seen = 0.,Counter()
            best_file,latest = out/"best.pt",out/"latest.pt"
            if latest.exists():
                saved = torch.load(latest,map_location="cpu",weights_only=True)
                if saved["settings"] != settings:
                    raise ValueError("Resume checkpoint settings differ")
                model.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
                steps,best,best_epoch = saved["steps"],saved["best"],saved["best_epoch"]
                resume_epoch,resume_group = saved["epoch"],saved["next_group"]
                history,total,seen = saved["history"],saved["loss_sum"],Counter(saved["seen"])
            def snapshot(epoch, next_group):
                temp = latest.with_suffix(".tmp")
                torch.save(dict(settings=settings,model=model.state_dict(),optimizer=opt.state_dict(),steps=steps,
                                best=best,best_epoch=best_epoch,history=history,loss_sum=total,seen=dict(seen),
                                epoch=epoch,next_group=next_group),temp)
                replace_when_ready(temp,latest)
            save_json(out/"HISTORY.json",history)
            for epoch in range(resume_epoch,args.epochs+1):
                if epoch != resume_epoch or not resume_group:
                    total,seen = 0.,Counter()
                groups = [train_keys[i:i+args.chunk_games] for i in range(0,len(train_keys),args.chunk_games)]
                if epoch>1:
                    random.Random(args.seed+epoch).shuffle(groups)
                report(phase="training",epoch=epoch,epoch_games=seen["games"],optimizer_steps=steps,
                       device_name=torch.cuda.get_device_name(device)
                       if device.type=="cuda" else str(device))
                model.train()
                for j,keys in enumerate(groups):
                    if epoch == resume_epoch and j < resume_group:
                        continue
                    windows,stats = load_cohort(run,keys,"train",model.templates)
                    seen.update(stats)
                    for batch in batches(windows,args.batch,args.seed+epoch*10000+j):
                        opt.zero_grad(set_to_none=True)
                        loss,*_ = objective_pass(model,batch,device,weights,args.objective_positive_weight,args.factory_weight)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                        opt.step()
                        steps += 1
                        total += loss.item()*sum(len(w.g) for w in batch)
                        if steps == 1 or steps%32 == 0:
                            report(optimizer_steps=steps,minibatch_loss=loss.item(),
                                   liquid_capacitance_max_change=(model.liquid.capacitance.detach().cpu()-original).abs().max().item())
                    del windows,batch
                    snapshot(epoch,j+1)
                    report(epoch_games=seen["games"],optimizer_steps=steps)
                metrics = validate(model,valid,args.batch,device,weights,positive_weight=args.objective_positive_weight,
                                   factory_weight=args.factory_weight)
                if not math.isfinite(metrics["selection_loss"]):
                    raise ArithmeticError("Non-finite validation loss")
                history["epochs"].append(dict(epoch=epoch,optimizer_steps=steps,training_data=dict(seen),
                                              train_loss=total/seen["frames"],validation=metrics))
                if metrics["selection_loss"] < best:
                    best,best_epoch = metrics["selection_loss"],epoch
                    state = dict(schema=SQUAD_SCHEMA,templates=model.templates,width=model.width,
                                 model=model.state_dict(),global_features=GLOBAL_NAMES,candidate_features=CANDIDATE_NAMES,
                                 catalogue_sha256=digest(CATALOGUE_PATH),settings=settings,epoch=epoch,optimizer_steps=steps,
                                 on_policy_replays=lineage)
                    temp = out/"best.pt.tmp"
                    torch.save(state,temp)
                    replace_when_ready(temp,best_file)
                history["best_epoch"] = best_epoch
                save_json(out/"HISTORY.json",history)
                snapshot(epoch+1,0)
                report(validation=metrics,best_epoch=best_epoch)
            selected = load_checkpoint(best_file)
            delta = (selected.liquid.capacitance.detach()-original).abs().max().item()
            if not delta or not all(v.isfinite().all() for v in selected.parameters()):
                raise ArithmeticError("Invalid or unchanged selected weights")
            result = dict(settings=settings,optimizer_steps=steps,best_epoch=best_epoch,checkpoint=str(best_file),
                          checkpoint_sha256=digest(best_file),liquid_capacitance_max_change=delta,
                          training_data=dict(seen),validation_data=dict(val_stats),parent_validation=before,
                          validation=history["epochs"][best_epoch-1]["validation"])
            save_json(out/"RESULT.json",result)
            report(phase="finished",optimizer_steps=steps,checkpoint_sha256=result["checkpoint_sha256"])
        except BaseException as exc:
            report(phase="failed", error=repr(exc))
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run","output","parent"):
        p.add_argument("--"+name,type=Path,required=True)
    parent_proof = p.add_mutually_exclusive_group(required=True)
    parent_proof.add_argument("--sha256")
    parent_proof.add_argument("--parent-receipt",type=Path,help="Use the checkpoint and hash committed by the preceding stage")
    p.add_argument("--wait-for-parent",action="store_true")
    p.add_argument("--train-games",type=int,required=True)
    p.add_argument("--train-offset",type=int,default=0)
    p.add_argument("--validation-games",type=int,required=True)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch",type=int,default=10)
    p.add_argument("--chunk-games",type=int,default=32)
    p.add_argument("--lr",type=float,default=0.0004)
    p.add_argument("--objective-positive-weight",type=float,default=5.)
    p.add_argument("--production-weight",type=float,default=1.)
    p.add_argument("--factory-weight",type=float,default=0.)
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=20261120)
    args = p.parse_args()
    if (args.train_offset<0 or not math.isfinite(args.factory_weight) or args.factory_weight<0
            or not all(math.isfinite(v) and v>0 for v in (args.production_weight,args.objective_positive_weight))):
        p.error("Training offset and supervised weights are out of range")
    if args.wait_for_parent and not args.parent_receipt:
        p.error("--wait-for-parent requires a parent receipt")
    if args.parent_receipt:
        while args.wait_for_parent and not args.parent_receipt.is_file():
            time.sleep(3)
        proof = json.loads(args.parent_receipt.read_bytes())
        if Path(proof["checkpoint"]).resolve()!=args.parent.resolve():
            raise ValueError("The preceding stage committed a different checkpoint")
        args.sha256 = proof["checkpoint_sha256"]
    train(args)
