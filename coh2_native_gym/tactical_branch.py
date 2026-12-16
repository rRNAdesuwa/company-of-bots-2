"""Opt-in generation for an independent, per-seat tactical actor."""
from copy import copy
import json
import os
from pathlib import Path
import random
import shutil

import selfplay as sp
import tactical_ppo_update as ppo

HERE = Path(__file__).resolve().parent
BRIDGE = HERE/"hook/build/tactical/bin/Release/coh2_fastsim_bridge.dll"


def instrument(ext, *, r3=False):
    import fieldcraft_exec

    def replace(old, new):
        nonlocal ext
        if ext.count(old) != 1:
            raise ValueError(f"ambiguous tactical SCAR marker {old}")
        ext = ext.replace(old, new)

    # Give expert matches the same fog boundary as paired rollouts, including
    # the observations used to compute both recurrent states.
    replace("if GYM_SELFPLAY and seeOk and canSee then", "if seeOk and canSee then")
    replace("if esq ~= nil and (not GYM_SELFPLAY or (seeOk and canSee == true)) then",
            "if esq ~= nil and seeOk and canSee == true then")
    start = ext.index("            if not GYM_SELFPLAY then\n                curOppAlive")
    replace(ext[start:ext.index("            if seeOk and canSee and not Gym_IsAirObject", start)], "")
    replace("if not GYM_SELFPLAY or pt.kind == 3 or", "if pt.kind == 3 or")
    replace("GYM_STATE.opp_hq_pos = Gym_FindHqPos(opp_p)",
            "GYM_STATE.opp_hq_pos = {x=-GYM_STATE.own_hq_pos.x,z=-GYM_STATE.own_hq_pos.z}")
    marker = "local function Gym_ExecCommands("
    replace(marker, """local branch = Gym_TacticalBranch(GYM_OWN_FACTION,suffix,Gym_ShortBP,Gym_EmitLog,Gym_Split)
""" + marker)
    if r3:
        replace("Gym_EmitLog,Gym_Split)", "Gym_EmitLog,Gym_Split,true)")
        replace("        GYM_STATE.ended = true", "        GYM_STATE.ended = true\n        branch.finish()")
        # Separate evidence from the existing own-roster loss counter, not a reward source.
        marker = "if not curOwnAlive[sid] then GYM_STATE.l_sq = GYM_STATE.l_sq + 1 end"
        replace(marker, '''if not curOwnAlive[sid] then
            GYM_STATE.l_sq = GYM_STATE.l_sq + 1
            Gym_EmitLog(string.format("P4_EXIT side=%s t=%.3f sid=%d",GYM_OWN_FACTION,tSec,sid))
        end''')
    marker = '    local hLine = string.format('
    replace(marker, """    branch.context(own_p,ownSqMap,tSec,pLines,upgSnare,bDoneMask)
""" + marker)
    replace('if op == "BUILD" then', '''if op == "P4" then
                ok = branch.issue(tonumber(f[2]))
            elseif op == "BUILD" then''')
    upgrade = '                    ok = pcall(Cmd_Upgrade, eg, ubp, 1, false)'
    retry = '\n                    GYM_STATE.retry_upg[kind] ='
    replace(upgrade+retry, '''                    local ammo = Player_GetResource(own_p,RT_Munition)
''' + upgrade + '''
                    Gym_EmitLog(string.format("P4_BASE_UPGRADE t=%.3f eid=%d kind=%s call=%s mu=%.6f after=%.6f",
                        World_GetGameTime(),tonumber(f[2]),kind,tostring(ok),ammo,Player_GetResource(own_p,RT_Munition)))''' + retry)
    marker = '    branch.context(own_p,ownSqMap,tSec,pLines,upgSnare,bDoneMask)'
    replace(marker, '''    if upgHeal==1 and not GYM_STATE.p4Heal then
        GYM_STATE.p4Heal=true
        Gym_EmitLog(string.format("P4_HEAL_CONFIRMED t=%.3f bunker=%d",tSec,bunkerDoneEid))
    end
''' + marker)
    marker = '    if GYM_SELFPLAY then\n        -- Both immutable observations'
    replace(marker, """    local function plan(raw)
        return branch.plan(raw,own_p,ownSqMap,enSqMap,ptEntMap,GYM_STATE.own_hq_pos)
    end
""" + marker)
    replace("            Gym_ExecCommands(cmd, own_p, opp_p, ownSqMap, ownEntMap, enSqMap, ptEntMap)",
            """            local orders=plan(cmd)
            return function()
                Gym_ExecCommands(orders, own_p, opp_p, ownSqMap, ownEntMap, enSqMap, ptEntMap)
            end""")
    replace("        dispatchA(u)\n        dispatchB(v)", """        local sendA, sendB = dispatchA(u), dispatchB(v)
        sendA()
        sendB()""")
    replace("return {init=Init, tick=Tick, safe=TickSafe, finish=CheckEnd}",
            "return {init=Init, tick=Tick, safe=TickSafe, finish=CheckEnd, funds=branch.funds}")
    replace('    local single = Gym_NewSlot(GYM_OWN_FACTION, "")',
            '    local single = Gym_NewSlot(GYM_OWN_FACTION, "")\n    Gym_P4Funds = single.funds')
    replace("    local sov, ger, ready", """    local sov, ger, ready
    function Gym_P4Funds()
        if ready then a.funds(); b.funds() end
    end""")
    if ext.count("Rule_AddInterval(Gym_TickSafe,")!=2:
        raise ValueError("missing per-seat tick initialization")
    ext = ext.replace("Rule_AddInterval(Gym_TickSafe,", "Rule_AddInterval(Gym_P4Funds,0.125)\n    Rule_AddInterval(Gym_TickSafe,")
    replace('elseif cmdStr ~= nil and cmdStr ~= "" then', 'elseif cmdStr ~= nil then\n        cmdStr=plan(cmdStr)')
    common = [(HERE/f"{name}.scar").read_text("utf8")
              for name in ("anti_armor", "tactical_exec", "tactical_branch")]
    return "\n".join([fieldcraft_exec.source(True), *common, ext])


def configure(a, ap):
    if (a.archive_replays or a.export_playback or a.duplex_mode or a.legacy_german_eval or a.tickets!=500
            or (a.mode!="selfplay" and a.diff!=3)):
        ap.error("P4 requires offline expert or selfplay, 500 VP and no replay or shadow")
    if not (.05 <= a.tactical_temp <= 100 and 0<a.tactical_lr<=1 and 0<a.tactical_clip<1
            and 0<=a.tactical_ent<=1 and 0<a.tactical_kl<=.025 and a.epochs>0 and a.iters>=0
            and a.worker_offset>=0 and a.stagger_s>=0):
        ap.error("invalid tactical settings")
    if not BRIDGE.is_file():
        ap.error(f"build the independent bridge first: {BRIDGE}")
    a.isolated_stage = True
    a.sync_batches = a.mode=="train"
    a.german_1v1 |= a.faction=="german"
    if a.batch_eps is None:
        a.batch_eps = a.workers


def worker_config(a):
    if (a.archive_replays or not os.getenv("COH2_GYM_ARCHIVES") or a.explore or a.diff!=3 or a.tickets!=500
            or (a.faction=="german" and not a.german_1v1) or not .05<=a.tactical_temp<=100):
        raise ValueError("unsafe tactical worker or unfrozen base")
    for key in ("TRACE_DIR","VISIBLE_DUEL_STAGE","DUPLEX_MJA","ANNEAL","HF_BIAS","BRIDGE","LEGACY_EVAL"):
        os.environ.pop("COH2_GYM_"+key,None)
    for j,name in enumerate(sp.SIDES):
        key = "COH2_TACTICAL_"+name.upper()
        os.environ.pop(key,None)
        if name==a.faction or a.selfplay_german:
            model = a.model if name==a.faction else a.selfplay_german
            sp.generation(model,j)
            path = getattr(a,"tactical_"+name)
            if not path:
                raise ValueError(f"missing {name} tactical weights")
            ppo.load(path,j)
            os.environ[key] = str(path.resolve(strict=True))
    os.environ.update(COH2_TACTICAL_TEMP=str(a.tactical_temp),COH2_TACTICAL_SEED=str(a.tactical_seed),
                      COH2_TACTICAL_SAMPLE=str(int(a.tactical_sample)),COH2_FASTSIM_SKIP_UI="1")


class Rollout:
    def __init__(self,a,bases,index):
        self.bases = bases
        self.data = [[],[]]
        self.r3 = getattr(a,"tactical_r3",False)
        self.windows = {}
        self.seed = a.tactical_seed+index-1
        self.sample = not a.freeze or a.sample_eval
        self.temp = a.tactical_temp if self.sample else 1.
        if self.sample and a.anneal_iters:
            self.temp = max(.05,self.temp*(1-(1-a.temp_end_ratio)*min(1.,(index-1)/a.anneal_iters)))

    def flags(self,paths,wid):
        flags = ["--tactical-branch","--tactical-seed",str(self.seed),"--tactical-temp",str(self.temp)]
        if self.sample:
            flags.append("--tactical-sample")
        if self.r3:
            flags.append("--tactical-r3")
        for j,path in enumerate(paths):
            if path:
                flags += ["--tactical-"+sp.SIDES[j],str(path)]
        return flags

    def verify(self,folder,records,expert):
        first = records[0]
        n = len(records)
        wid,pid = first["worker"],first["pid"]
        path = folder/f"job_w{wid:02d}"/"native_logs"/f"coh2_frame_bridge_{pid}.log"
        content = path.read_text("utf8",errors="replace")
        count = n*(2 if expert is None else 1)
        if (content.count("TACTICAL_LOAD ")!=count or content.count("TACTICAL_COMMIT ")!=count
                or content.count("GYM_POLICY explore=0 ")!=count or
                any(t in content for t in ("FATAL_", " ERR:", "fallback fresh init", "fallback=error",
                                            "GYM_TRAJ_ERROR"))):
            raise ValueError(f"invalid tactical session {path}")
        if expert is None and (content.count("SELFPLAY_VERIFIED native ")!=n or
                               content.count("SELFPLAY_COMMIT ")!=n or "OPP_AI_VERIFIED" in content):
            raise ValueError(f"invalid two-seat session {path}")
        if self.r3:
            sides = (0,1) if expert is None else (expert,)
            windows = ppo.read_windows(content, sides, [r["ep"] for r in records])
            for (ep,side),events in windows.items():
                self.windows[wid,pid,ep,side] = events

    def consume(self,file,path,side,row,rec):
        file.unlink()  # V4 provided endpoint, controller and outcome evidence only.
        t = file.parent / f"tac_w{row['worker']:02d}_p{rec['pid']}_e{row['ep']:04d}.ttraj"
        ep = ppo.consume(t,path,side,row,rec["pid"],self.sample,self.temp)
        if self.r3:
            events = self.windows.pop((row["worker"],rec["pid"],row["ep"],side))
            ppo.attach_windows(ep,events,row)
        if row["train"]:
            self.data[side].append(ep)


def checkpoint(root,side):
    return root/sp.SIDES[side]/ppo.NAME


def clone(src,dst):
    dst.parent.mkdir(exist_ok=True)
    for suffix in ("",".opt"):
        f = src.with_name(src.name+suffix)
        dest = dst.with_name(dst.name+suffix)
        if f.is_file():
            shutil.copyfile(f,dest)
        elif suffix:
            dest.unlink(missing_ok=True)
        else:
            raise FileNotFoundError(f)


def collect(a,trainer,folder,jobs,pool,active,stop,index,bases):
    rollout = Rollout(a,bases,index)
    try:
        batch = sp.collect(a,trainer,folder,jobs,pool,active,stop,index-1,tactical=rollout)
        return batch,rollout.data
    finally:
        for pattern in ("*.traj*","*.ttraj*"):
            for file in (folder/"trajs").rglob(pattern):
                if file.is_file():
                    file.unlink()


def anchor(args,trainer,folder,stop,bases,paths,best):
    a = copy(args)
    a.freeze,a.sample_eval,a.eval_eps_per_worker = True,False,args.anchor_eps_per_worker
    results = {}
    for j,name in enumerate(sp.SIDES):
        sub = folder/("anchor_"+name)
        sub.mkdir()
        games,_ = collect(a,trainer,sub,[(paths,None,j)]*a.workers,[],(),stop,1,bases)
        floor = getattr(a,"anchor_min_wins_"+name)
        floor = a.anchor_min_wins if floor is None else floor
        wins = sum(g[name]["sign"]>0 for g in games)
        results[name] = dict(wins=wins,total=len(games),floor=floor,passed=wins>=floor,
                             sha256=sp.digest(paths[j]),promote=wins>=floor and wins>best[j])
    (folder/"anchor.json").write_text(json.dumps(results,indent=2))
    return results


def run(args,trainer):
    a = copy(args)
    pair = a.mode=="selfplay"
    a.freeze |= a.mode=="eval"
    sides = (0,1) if pair else (sp.SIDES.index(a.faction),)
    bases = [None,None]
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("use an empty output directory for tactical training")
    initial = out/"initial"
    initial.mkdir(parents=True)
    current,hashes = [None,None],{}
    for j in sides:
        name = sp.SIDES[j]
        base = (getattr(a,"init_"+name) if pair else a.init_model).resolve(strict=True)
        bases[j] = base
        hashes[name] = dict(gen=sp.generation(base,j),sha256=sp.digest(base),path=str(base))
        src = getattr(a,"tactical_"+name)
        path = checkpoint(initial,j)
        path.parent.mkdir()
        if src:
            gen,_ = ppo.load(src,j)
            ppo.adam(src,gen)
            clone(src,path)
        else:
            ppo.initialize(path,j)
        current[j] = path
        hashes[name]["initial_sidecar"] = sp.digest(path)
    (out/"frozen.json").write_text(json.dumps(hashes,indent=2))
    stop = out/"STOP_TRAIN"
    rng = random.Random(a.history_seed)
    pool,best = [],[-1,-1]
    index = 0
    while not trainer._STOP and not stop.exists() and (a.freeze or not a.iters or index<a.iters):
        index += 1
        folder = out/f"batch_{index:05d}"
        folder.mkdir()
        active = () if a.freeze else (sp.schedule(index,a.update_schedule) if pair else sides)
        jobs = (sp.league_jobs(sp.choose_matches(current,pool,a,rng,active),current,a.expert_mix_workers)
                if pair else [(current,None,sides[0])]*a.workers)
        print(f"[P4] batch={index} workers={len(jobs)} expert={sum(e is not None for _,_,e in jobs)} "
              f"train={active} base_explore=0",flush=True)
        batch,data = collect(a,trainer,folder,jobs,pool,active,stop,index,bases)
        if any(sp.digest(bases[j])!=hashes[sp.SIDES[j]]["sha256"] for j in sides):
            raise RuntimeError("base changed during rollout")
        if a.freeze:
            return 0
        if any(sum(r["sign"]>0 for r in sp.training_rows(batch,sp.SIDES[j]))<a.min_batch_wins for j in active):
            print("[P4] minimum wins not reached, no publication")
            break
        pending = folder/"pending"
        pending.mkdir()
        paths,metrics = [None,None],{}
        try:
            for j in sides:
                name = sp.SIDES[j]
                paths[j] = path = checkpoint(pending,j)
                path.parent.mkdir()
                if j not in active:
                    clone(current[j],path)
                    continue
                rows = sp.training_rows(batch,name)
                expert = sum(r["diff"]==3 for r in rows)
                if len(data[j])!=len(rows) or (a.expert_mix_workers and not 0<expert<len(rows)):
                    raise ValueError("incomplete tactical batch")
                result = ppo.tactical_ppo_update(current[j],path,j,data[j],lr=a.tactical_lr,clip=a.tactical_clip,
                    ent=a.tactical_ent,kl=a.tactical_kl,epochs=a.epochs,r3=a.tactical_r3)
                result.update(expert_eps=expert,selfplay_eps=len(rows)-expert,deleted=True)
                metrics[name] = result
                counts = " ".join(f"{key}={tuple(result[key])}" for key in ("cand","pick","greedy_gt0"))
                print(f"[P4_PPO] {name} samples={result['decisions']} gen={result['gen']} "
                      f"eps={result['valid_eps']}/{result['eps']} loss={result['loss']:.6f} "
                      f"KL={result['kl']:.7f} {counts}",flush=True)
            (folder/"updates.json").write_text(json.dumps(metrics,indent=2,allow_nan=False))
            decisions = {}
            if a.anchor_every and index%a.anchor_every==0:
                decisions = anchor(a,trainer,folder,stop,bases,paths,best)
                if not a.anchor_rollback and not all(d["passed"] for d in decisions.values()):
                    break
                for j,name in enumerate(sp.SIDES):
                    if not decisions[name]["passed"]:
                        clone(checkpoint(out/"best" if best[j]>=0 else initial,j),paths[j])
            if trainer._STOP or stop.exists():
                break
            published = out/f"round_{index:05d}"
            pending.rename(published)
            if pair:
                pool.append(dict(paths=current,score=[[0,0],[0,0]]))
                if len(pool)>a.history_size:
                    pool.pop(0)
            current = [checkpoint(published,j) if j in sides else None for j in range(2)]
            for j,name in enumerate(sp.SIDES):
                if decisions and decisions[name]["promote"]:
                    (out/"best").mkdir(exist_ok=True)
                    clone(current[j],checkpoint(out/"best",j))
                    best[j] = decisions[name]["wins"]
        finally:
            if pending.exists():
                shutil.rmtree(pending)
    return 0
