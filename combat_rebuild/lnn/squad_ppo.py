"""Update the unit-activation policy and its critic from verified natural matches."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .corpus import digest, replace_when_ready, save_json
from .policy import load_checkpoint
from .score import lines, score_game
from .squad_policy import SquadLiquidPolicy


def advantage_trace(z, score):
    ticks = z["tick"]
    tickets,points,point_count = z["tickets"],z["points"],z["point_count"]
    margin = (score["model_tickets"]-score["enemy_tickets"])/500
    end_tick = round(score["game_seconds"]*8)
    if not len(ticks) or np.any(np.diff(ticks)<=0) or ticks[-1]>end_tick:
        raise ValueError("Rollout order or natural boundary differs")
    delta_tickets = np.diff(tickets,append=margin)
    delta_points = np.diff(points,append=points[-1])
    delta_points[:-1][point_count[:-1] != point_count[1:]] = 0.
    rewards = .20*np.nan_to_num(delta_tickets) + .10*np.nan_to_num(delta_points)
    rewards[-1] += 1. if score["win"] else -1.
    periods = np.diff(ticks,append=end_tick)/40.
    discounts, trace = .997**periods,.98**periods
    values = z["value"]
    delta = rewards + discounts*np.append(values[1:],0.) - values
    advantages = np.empty(len(ticks),dtype=np.float32)
    carry = 0.
    for i in reversed(range(len(ticks))):
        carry = delta[i]+discounts[i]*trace[i]*carry
        advantages[i] = carry
    return advantages,(advantages+values).astype(np.float32),rewards


def prepare(paths, parent_sha, prior):
    batches, reports = [],[]
    seen = set(prior)
    for directory in paths:
        game = json.loads((directory/"RESULT.json").read_bytes())
        if not (game["phase"]=="finished" and game["checkpoint_sha256"]==parent_sha and
                game.get("public_point_view")=="verified_1v1_personal_or_team_ownership_v1" and
                game["temperature"]==1. and game["multi_unit"] and game["model_training_steps"]==0):
            raise ValueError("Episode is not a fixed, on-policy multi-unit rollout")
        score = score_game(directory,game)
        if score["replay_sha256"] in seen:
            raise ValueError("Reused model rollout")
        seen.add(score["replay_sha256"])
        r = game["rollout"]
        file = directory/"ROLLOUT.npz"
        if digest(file)!=r["sha256"]:
            raise ValueError("Changed on-policy samples")
        observed = {}
        for row in lines(directory/"MODEL_ACTIONS.jsonl"):
            if "decision_id" in row:
                observed[row["native_sequence"]] = row["completed_tick"]
        with np.load(file,allow_pickle=False) as z:
            if (list(observed.items()) != list(zip(z["seq"],z["tick"])) or
                    len(z["tick"]) != game["counts"]["policy_observations"] or
                    z["offsets"][0]!=0 or z["offsets"][-1]!=len(z["actors"]) or
                    len(z["actors"])!=len(z["selected"]) or np.any(np.diff(z["offsets"])<0)):
                raise ValueError("Policy samples do not match the recorded live decision sequence")
            adv,returns,rewards = advantage_trace(z,score)
            actors, selected, values, old, states = (z[k] for k in ("actors","selected","value","old_logp","state"))
            for i,(lo,hi) in enumerate(zip(z["offsets"][:-1],z["offsets"][1:])):
                batches.append((states[i],actors[lo:hi],selected[lo:hi],float(old[i]),values[i],adv[i],returns[i]))
        reports.append(dict(match=str(directory),replay_sha256=score["replay_sha256"],rollout_sha256=r["sha256"],
                        outcome="win" if score["win"] else "loss",tickets=[score["model_tickets"],score["enemy_tickets"]],
                        observations=len(rewards),ticket_frames=r["ticket_frames"],point_frames=r["point_frames"],
                        reward_sum=float(rewards.sum()),seconds=score["game_seconds"]))
    return batches,reports


def tensors(data):
    n = max(1,max(len(r[1]) for r in data))
    states,_,_,old,old_value,adv,returns = zip(*data)
    actors = np.zeros((len(data),n,len(states[0])),dtype=np.float32)
    selected,valid = np.zeros(actors.shape[:2],dtype=bool),np.zeros(actors.shape[:2],dtype=bool)
    for i,row in enumerate(data):
        size = len(row[1])
        actors[i,:size],selected[i,:size],valid[i,:size] = row[1],row[2],True
    return tuple(torch.as_tensor(np.asarray(a),dtype=torch.float32) for a in
                 (states,actors,selected,valid,old,old_value,adv,returns))


def likelihood(model, states, actors, selected, valid):
    logits = model.issue(actors).squeeze(-1)
    logp = -(F.binary_cross_entropy_with_logits(logits,selected,reduction="none")*valid).sum(-1)
    return logp, model.value(states).squeeze(-1)


def update(parent, parent_sha, matches, out, epochs=3, seed=20261120):
    import msvcrt
    parent,out = parent.resolve(),out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/"writer.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (out/"RESULT.json").exists() or digest(parent)!=parent_sha:
            raise ValueError("Existing update or changed parent")
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        model = load_checkpoint(parent)
        if not isinstance(model,SquadLiquidPolicy):
            raise ValueError("Expected multi-unit checkpoint")
        payload = torch.load(parent,map_location="cpu",weights_only=True)
        prior = payload.get("on_policy_replays",[])
        data,reports = prepare([p.resolve() for p in matches],parent_sha,prior)
        states,actors,selected,valid,old,old_value,adv,returns = tensors(data)
        with torch.no_grad():
            initial,values = likelihood(model,states,actors,selected,valid)
            error = (old-initial).abs().max().item()
            if error>2e-4 or (old_value-values).abs().max().item()>1e-5:
                raise ValueError("Cannot reproduce the behavior policy and critic")
        if len(data)<2 or adv.std(unbiased=False)<1e-6:
            raise ValueError("No usable on-policy advantage variation")
        adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
        model.requires_grad_(False)
        model.issue.requires_grad_(True)
        model.value.requires_grad_(True)
        opt = torch.optim.Adam([*model.issue.parameters(),*model.value.parameters()],lr=0.00025)
        steps,kl = 0,0.
        for _ in range(epochs):
            for idx in torch.randperm(len(data)).split(32):
                logp,value = likelihood(model,states[idx],actors[idx],selected[idx],valid[idx])
                ratio = (logp-old[idx]).exp()
                policy = -torch.minimum(ratio*adv[idx],ratio.clamp(.85,1.15)*adv[idx]).mean()
                loss = policy + .5*F.mse_loss(value,returns[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"],.5,error_if_nonfinite=True)
                opt.step()
                steps += 1
            with torch.no_grad():
                new,_ = likelihood(model,states,actors,selected,valid)
                log_ratio = new-old
                kl = (log_ratio.exp()-1-log_ratio).mean().item()
            if kl>.02:
                break
        delta = {k:(p.detach()-payload["model"][k]).abs().max().item() for k,p in model.named_parameters()}
        moved = {k:v for k,v in delta.items() if v}
        if (not math.isfinite(kl) or not all(math.isfinite(v) for v in delta.values()) or
                set(moved)!={"issue.weight","issue.bias","value.weight","value.bias"}):
            raise ArithmeticError("Unexpected policy update")
        visited = prior+[r["replay_sha256"] for r in reports]
        payload.update(model=model.state_dict(),on_policy_replays=visited,on_policy_parent_sha256=parent_sha,
                       on_policy_optimizer_steps=steps)
        file = out/"checkpoint.pt"
        temp = file.with_suffix(".tmp")
        torch.save(payload,temp)
        replace_when_ready(temp,file)
        reloaded = load_checkpoint(file)
        if any(not torch.equal(p,reloaded.state_dict()[k]) for k,p in model.state_dict().items()):
            raise ValueError("Reopened policy differs from the optimized parameters")
        result = dict(parent_sha256=parent_sha,checkpoint=str(file),checkpoint_sha256=digest(file),
                      optimizer_steps=steps,trainable_parameters=list(moved),max_changes=moved,
                      observations=len(data),reproduced_behavior_logp_max_error=error,approx_kl=kl,matches=reports,
                      reward=dict(natural_win=1.,natural_loss=-1.,public_ticket_margin_delta=.2,
                                  public_point_margin_delta=.1,acknowledgement=0.))
        save_json(out/"RESULT.json",result)
        return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--match",type=Path,action="append",required=True)
    p.add_argument("--wait-for-match",action="store_true",help="Wait for the specified running games to finish naturally")
    args = p.parse_args()
    if args.wait_for_match:
        for directory in args.match:
            if not (directory/"PROGRESS.json").is_file() and not (directory/"RESULT.json").is_file():
                p.error(f"No live match at {directory}")
            while not (directory/"RESULT.json").is_file():
                if (directory/"STOP").exists() or (directory.parent/"STOP").exists():
                    raise InterruptedError(f"Match stop requested at {directory}")
                time.sleep(3)
    print(json.dumps(update(args.parent,args.sha256,args.match,args.output)),flush=True)
