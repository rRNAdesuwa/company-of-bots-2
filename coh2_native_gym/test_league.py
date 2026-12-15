"""Regressions for mixed V4 collection, frozen anchors, and Soviet recovery."""
from argparse import Namespace
import contextlib
import io
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import selfplay as sp
import train_native as trainer
from test_selfplay import record

G = Path(__file__).resolve().parent


def expert_v4(side):
    # Expert returns may include shaping. No selfplay zero-sum assumption.
    raw = bytearray(record(side, [0.0, 2.6 if not side else -2.6]))
    struct.pack_into("<i", raw, 8, 3)
    return raw


class League(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=G)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_invalid_settings_fail_before_staging(self):
        argv = ["trainer","--mode","selfplay","--init-soviet","s","--init-german","g",
                "--out-dir",str(self.root),"--reuse-archives"]
        for extra in ("--expert-mix-workers 3", "--expert-mix-workers 8", "--expert-mix-workers -2",
                      "--expert-mix-workers 4 --freeze", "--anchor-rollback",
                      "--anchor-every 1 --anchor-eps-per-worker 0",
                      "--anchor-every 1 --anchor-eps-per-worker 2 --anchor-min-wins-german 17",
                      "--expert-mix-workers 4 --min-batch-wins 13"):
            with self.subTest(extra=extra), patch.object(sys,"argv",argv+extra.split()), \
                 patch.object(trainer.signal,"signal"), patch("isolated_stage.private_archive_pool") as pool, \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                trainer.main()
            pool.assert_not_called()

    def test_mixed_pfsp_keeps_current_pair_and_experts(self):
        args = Namespace(workers=8, expert_mix_workers=4, history_prob=1.)
        cur = ["s1","g1"]
        old = dict(paths=["s0","g0"],score=[[0,0],[0,1]])
        pairs = sp.choose_matches(cur,[old],args,random.Random(1),(0,1))
        jobs = sp.league_jobs(pairs,cur,4)
        self.assertEqual(len(pairs),4)
        self.assertEqual(sum(f is None for paths,f in pairs),1)
        self.assertEqual(jobs[4:],[(cur,None,0),(cur,None,1)]*2)
        for paths,frozen in pairs:
            if frozen is not None:
                self.assertEqual(paths[1-frozen],cur[1-frozen])

    def test_mixed_v4_source_and_reward(self):
        p = self.root/"sample.traj"
        p.write_bytes(expert_v4(0))
        row,_ = sp.read_v4(p,0,130,3)
        self.assertAlmostEqual(row["reward"],2.6,places=5)
        for bad in [(0,130,4),(0,131,3),(1,130,3)]:
            with self.assertRaises(ValueError):
                sp.read_v4(p,*bad)
        raw=expert_v4(0)
        struct.pack_into("<i",raw,8,4)
        p.write_bytes(raw)
        with self.assertRaises(ValueError):
            sp.read_v4(p,0,130)

    def test_complete_mixed_batch_and_map_rotation(self):
        args = Namespace(workers=8,expert_mix_workers=4,worker_tag="train",worker_offset=3,
                         maps=",".join(trainer.DEFAULT_MAPS),batch_eps=16,freeze=False,
                         tickets=500,burst=8,temp_mac=.3,temp_mic=.4,temp_pt=.5,temp_gate=.2,stagger_s=0)
        cur=[self.model(self.root,side,130+side) for side in range(2)]
        jobs=sp.league_jobs([(cur,None)]*4,cur,4)
        def spawn(wid,tag,name,diff,m,mid,model,traj,folder,stop,q,tickets,burst,explore,
                  tm,ti,tp,tg,summary,german_1v1,selfplay_german):
            dual = selfplay_german is not None
            self.assertEqual((q,diff,tickets,burst,explore),(2,3,500,8,1))
            self.assertEqual(german_1v1,name=="german")
            self.assertEqual(mid,(wid-args.worker_offset+1)%8)
            self.assertEqual(model,cur[sp.SIDES.index(name)])
            self.assertEqual(dual,wid<7)
            if not dual:
                self.assertEqual(traj.name,name)
            records=[]
            for ep in (1,2):
                for j in (range(2) if dual else [sp.SIDES.index(name)]):
                    raw=record(j) if dual else expert_v4(j)
                    h=list(sp.HEADER.unpack_from(raw))
                    h[23:26]=mid,wid,ep
                    d=traj/sp.SIDES[j] if dual else traj
                    (d/f"traj_w{wid:02d}_p42_e{ep:04d}_1.traj").write_bytes(
                        sp.HEADER.pack(*h)+raw[sp.HEADER.size:])
                records.append(dict(ep=ep,pid=42,worker=wid,map=m,match_s=1,
                                    winner_team=1 if name=="soviet" else 2,won=name=="soviet"))
            summary.write_text(json.dumps(dict(episodes=records)))
            return Namespace(returncode=0,poll=lambda:0)
        with patch.object(trainer,"spawn_worker",side_effect=spawn), patch.object(sp,"verify_expert_log") as verify:
            batch=sp.collect(args,trainer,self.root,jobs,[],(0,1),self.root/"stop",rotation=1)
            self.assertEqual(verify.call_count,4)
        self.assertEqual(len(batch),16)
        for name in sp.SIDES:
            rows=sp.training_rows(batch,name)
            self.assertEqual([r["diff"] for r in rows],[4]*8+[3]*4)
            self.assertEqual(len(list((self.root/"trajs"/name).glob("*.traj"))),12)

    def test_native_rejects_unrequested_mix_and_other_difficulty(self):
        # A rejected synchronous update must never touch weights or consume files.
        model = self.model(self.root,0,130)
        sha = sp.digest(model)
        (self.root/"a.traj").write_bytes(record(0))
        b = self.root/"b.traj"
        b.write_bytes(expert_v4(0))
        cmd = [trainer.PPO_EXE,"--model",model,"--traj-dir",self.root,"--strict-gen","--delete"]
        def reject(opts):
            r = subprocess.run(cmd+opts,cwd=self.root,capture_output=True,text=True)
            self.assertEqual(r.returncode,5,(r.stdout,r.stderr))
            self.assertEqual(sp.digest(model),sha)
            self.assertEqual(len(list(self.root.glob("*.traj"))),2)
        reject([])
        reject(["--mixed-expert-eps","2"])
        raw=expert_v4(0)
        struct.pack_into("<i",raw,8,2)
        b.write_bytes(raw)
        reject(["--mixed-expert-eps","1"])

    def test_per_restart_evidence_cannot_be_reused(self):
        log=self.root/"job_w00/native_logs/coh2_frame_bridge_7.log"
        log.parent.mkdir(parents=True)
        records=[dict(worker=0,pid=7,ep=i,faction="soviet",diff=3,own_team=1,winner_team=1,won=True)
                 for i in (1,2)]
        def evidence(i):
            return (f"DUEL_ROSTER players=2 ownHuman=true oppHuman=false oppIsAI=true\n"
                    "OPP_AI_VERIFIED isAI=true aiEnabled=true reqDiff=3 actualDiff=3\n"
                    "team=0 race=soviet aiEnabled=false oppRace=german\n"
                    "SLOT_RATES ownDiff=0 ownFuel=4.00 oppFuel=6.40 oppTeam=1\n"
                    "GYM_POLICY explore=1\n"
                    f"GYM_EP_END ep={i} fac=0 win=1 vp=110/0\nGYM_TRAJ_COMMIT ep={i} gen=41\n")
        log.write_text(evidence(1)+evidence(2))
        sp.verify_expert_log(self.root,records,0,41,True)
        for key in ("actualDiff=3","OPP_AI_VERIFIED","explore=1","ownFuel=4.00","gen=41"):
            log.write_text(evidence(1)+evidence(2).replace(key,"x"))
            with self.assertRaises(ValueError):
                sp.verify_expert_log(self.root,records,0,41,True)

    def model(self,folder,side,gen):
        model=folder/sp.FILES[side]
        model.write_bytes(struct.pack("<16s4i",b"COH2LNNMOE_V1",side,gen,0,97961)+bytes(16+97961*4))
        return model

    def options(self):
        return Namespace(init_soviet=self.model(self.root,0,20),init_german=self.model(self.root,1,25),
                         anchor_min_wins=6,anchor_min_wins_german=9,anchor_min_wins_soviet=None,
                         anchor_rollback=True)

    def gate(self,args,index,wins):
        batch=self.root/f"batch_{index:05d}"
        pending=batch/"pending"
        pending.mkdir(parents=True)
        models=[self.model(pending,j,20+j*5+index) for j in range(2)]
        for p in models:
            p.with_suffix(".bin.opt").write_bytes(struct.pack("<I5i",0x4e4f5033,*[index]*5)+bytes(928508-24))
        rows={name:dict(wins=wins[j],total=16,gen=sp.generation(models[j],j),sha256=sp.digest(models[j]))
              for j,name in enumerate(sp.SIDES)}
        decisions=sp.apply_anchor(args,batch,models,rows)
        final=self.root/f"round_{index:05d}"
        pending.rename(final)
        sp.save_bests(self.root,final,decisions)
        return [final/name for name in sp.FILES]

    def test_initial_fallback_drops_adam_and_preserves_other_side(self):
        args=self.options()
        args.init_soviet.with_suffix(".bin.opt").write_bytes(b"never import")
        s,g=self.gate(args,1,[5,9])
        self.assertEqual(s.read_bytes(),args.init_soviet.read_bytes())
        self.assertFalse(s.with_suffix(".bin.opt").exists())
        self.assertFalse((self.root/("best_"+s.name)).exists())
        self.assertEqual(sp.generation(g,1),26)
        self.assertEqual(sp.digest(g),sp.digest(self.root/("best_"+g.name)))
        self.assertEqual(sp.optimizer_info(g.with_suffix(".bin.opt")),[1]*5)

    def test_best_restore_is_independent_of_pool_and_uses_matching_adam(self):
        args=self.options()
        self.gate(args,1,[10,11])
        self.gate(args,2,[9,12])
        for p in (self.root/"round_00001").iterdir():
            p.unlink()
        s,g=self.gate(args,3,[4,13])
        self.assertEqual((sp.generation(s,0),sp.generation(g,1)),(21,28))
        self.assertEqual(sp.optimizer_info(s.with_suffix(".bin.opt")),[1]*5)
        self.assertEqual(sp.optimizer_info(g.with_suffix(".bin.opt")),[3]*5)
        s,g=self.gate(args,4,[12,4])
        self.assertEqual((sp.generation(s,0),sp.generation(g,1)),(24,28))
        self.assertEqual(sp.optimizer_info(g.with_suffix(".bin.opt")),[3]*5)

    def test_anchor_uses_two_frozen_expert_games_per_worker(self):
        args=self.options()
        args.workers,args.worker_offset,args.anchor_eps_per_worker=8,0,2
        args.sample_eval=True
        def evaluate(run):
            self.assertEqual((run.diff,run.mode,run.sample_eval,run.eval_eps_per_worker),(3,"eval",False,2))
            self.assertEqual(run.german_1v1,run.faction=="german")
            run.out_dir.mkdir()
            rows=[dict(worker=i,won=True) for i in range(8) for _ in range(2)]
            result=dict(explore=0,total=16,wins=16,episodes=rows,returncodes={"0":0},faction=run.faction,diff=3)
            (run.out_dir/f"eval_{run.faction}_d3.json").write_text(json.dumps(result))
        batch=self.root/"batch"
        batch.mkdir()
        with patch.object(trainer,"run",side_effect=evaluate), patch.object(sp,"verify_expert_log") as logs:
            rows=sp.anchor(args,trainer,batch,[args.init_soviet,args.init_german])
            self.assertEqual(logs.call_count,16)
            self.assertTrue(all(v["promote"] for v in rows.values()))
        self.assertTrue(args.sample_eval)

    def test_soviet_recovery_alert_and_retreat_choice(self):
        src=r'''
#define NOMINMAX
#include "gym_engine.h"
#include <cassert>
using namespace gym_engine;
int main() {
    g_faction=0; g_diff=3; g_explore=false;
    ResetEpisode();
    GymObs o{};
    o.bldg_eid[0]=1; o.t_sec=100; o.hq_hp=3000;
    o.en.emplace_back(); o.en[0].x=60;
    assert(ObserveHome(o).alert);
    g_home={}; g_diff=2;
    assert(!ObserveHome(o).alert);
    g_diff=3;
    GymOwnSquad s{}; s.sq_id=10; s.models=2; s.max_models=6; s.can_reinf=1;
    assert(RecoverCrew(o,s,12,false));
    o.t_sec=130; assert(RecoverCrew(o,s,12,false));
    o.t_sec=137; assert(!RecoverCrew(o,s,12,false));
    s.queue=1; assert(RecoverCrew(o,s,12,false));
    o.t_sec=161; assert(!RecoverCrew(o,s,12,false));
    s.models=3; s.max_models=7;
    assert(DepletedCrew(s));
    s.models=4; assert(!DepletedCrew(s));
    s.models=3; g_faction=1; assert(!DepletedCrew(s));
    g_faction=0; g_diff=2; assert(!DepletedCrew(s));
    g_diff=3;
    ResetEpisode();
    g_lastIssuedOp[55]=3; g_lastIssuedSec[55]=598.5f;
    const char* obs="H|600|100|100|0|292|4|6|5|100|500|500|3000|0|0|200|0|17|0|91|0|0|0|94|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0\n"
        "X|0|0|0|0|0\nP|3|-1|100|0|10|0\n"
        "S|55|1|130|0|0.39|4|6|0|0|1|0|0|0|0|0|1|0|0|0|0|0|0\n"
        "S|61|1|118|0|1|6|6|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0\n"
        "S|60|0|10|0|0.4|2|4|0|0|0|0|0|0|0|0|0|1|1|0|0|0|0\n"
        "E|88|1|150|0|1|0|0|0|0|0\n";
    auto cmds=RunGymStep(obs);
    assert(cmds.find("REINF|60;")!=std::string::npos);
    bool choice=false;
    for(auto& m:g_micSteps) if(m.sq_id==55) {
        assert(m.ord_mask&(1u<<10));
        assert(m.ord_mask&(1u<<4));
        choice=true;
    }
    assert(choice);
    // The SCAR clock is per building, including when a different engineer returns.
    ResetEpisode();
    auto resume=[](float t, int eid, int sid) {
        auto h="H|"+std::to_string(t)+"|0|0|0|290|4|6|5|100|500|500|3000|0|0|200|0|5|8|91|0|93|0|0|0|0|0|0|"
            +std::to_string(eid)+"|4|4|0|0|0|0|0|0|0|0|0|0\n"
            "X|0|0|0|0|0\nP|3|-1|100|0|10|0\nS|"+std::to_string(sid)+
            "|0|10|0|1|4|4|0|0|0|0|0|0|0|0|0|0|1|0|0|0|0\n";
        return RunGymStep(h.c_str());
    };
    assert(resume(600,94,60)=="RESUME|60|94;");
    assert(resume(601.5f,94,60).empty());
    assert(resume(603,94,61).empty());
    assert(resume(604.5f,95,61)=="RESUME|61|95;");
    assert(resume(612,94,60)=="RESUME|60|94;");
    ResetEpisode();
    assert(resume(600,94,60)=="RESUME|60|94;");
}
'''
        exe=self.root/"recovery.exe"
        subprocess.run(["g++","-std=c++20","-O1","-I",G/"hook/src","-x","c++","-","-o",exe],
                       cwd=self.root,input=src,text=True,check=True)
        env={k:v for k,v in os.environ.items() if not k.startswith("COH2_GYM_")}
        subprocess.run([exe],cwd=self.root,env=env,check=True)
