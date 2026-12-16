"""Native wire, PPO and Lua 5.1 tests. No game, account or frozen checkpoint writes."""
from argparse import Namespace
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import fieldcraft_exec
import smoke_gym
import tactical_branch as branch
import tactical_ppo_update as ppo
from test_p2_p3 import COMMON
from test_tactical_exec import STUB, LuaRuntime

ROOT = Path(__file__).resolve().parent


class Policy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src,self.dst = self.root/"src.bin",self.root/"dst.bin"
        ppo.initialize(self.src,0)
        self.gen,self.w = ppo.load(self.src,0)
        r = self.rows = np.zeros(12,ppo.ROW)
        r["x"] = np.random.default_rng(5).normal(0,.4,(12,ppo.DIM))
        r["x"][:,-1] = 1
        r["sid"] = np.arange(1,13)
        r["frame"],r["sec"] = 1,3
        r["mask"] = [3,5,9]*4
        r["target"] = np.where(r["mask"]==9,0,123)
        r["action"] = [1,2,3,0,0,0]*2
        r["status"] = np.where(r["action"]==0,0,2)
        r["read_sec"] = np.where(r["action"]==0,0,9)
        _,lp = ppo.policy(self.w,r["x"],r["mask"],4)
        r["logp"] = lp[np.arange(12),r["action"]]
        self.meta = dict(gen=1587,worker=3,ep=1,map_idx=2,diff=3,sign=1,vp=(225,0),seconds=1024,mac=300)
        self.file = self.root/"t.ttraj"

    def read(self):
        h = ppo.HEADER.pack(ppo.ROLLOUT_MAGIC,0,1587,0,3,4,1,2,3,1,len(self.rows),1,225,0,1024,.3,4)
        self.file.write_bytes(h+self.rows.tobytes())
        return ppo.consume(self.file,self.src,0,self.meta,4,True,4)

    def test_protected_start_and_masks(self):
        self.assertEqual((self.gen,self.src.stat().st_size),(0,2836))
        m = np.array([1,3,5,9]*3)
        p,_ = ppo.policy(self.w,self.rows["x"],m,1)
        self.assertTrue((p[:,0]>.9996).all())
        self.assertTrue((p.argmax(axis=1)==0).all())
        self.assertTrue((p[(m[:,None] & (1<<np.arange(4)))==0]==0).all())
        with self.assertRaises(ValueError):
            ppo.policy(self.w,self.rows["x"],m*0,1)

    def test_r2_initial_weights_and_behavior(self):
        self.assertEqual(self.w[0,-1],8.)
        expected = np.zeros((5,141))
        expected[0,-1] = 2.
        for side in (0,1):
            path = self.root/f"r2_{side}.bin"
            ppo.initialize(path,side,init_keep_bias=2.)
            gen,w = ppo.load(path,side)
            self.assertEqual((gen,ppo.adam(path,gen)[0]),(0,0))
            self.assertFalse(path.with_suffix(".bin.opt").exists())
            np.testing.assert_array_equal(w,expected)
            p,_ = ppo.policy(w,self.rows["x"],self.rows["mask"],1.5)
            np.testing.assert_allclose(1-p[:,0],1/(1+np.exp(2/1.5)))
            self.assertFalse(p.argmax(1).any())
        self.dst.with_suffix(".bin.opt").touch()
        with self.assertRaises(FileExistsError):
            ppo.initialize(self.dst,0,init_keep_bias=2.)

    def test_episode_mass_and_empty_rollout(self):
        weights = ppo.episode_weights([1,0,11])
        np.testing.assert_allclose(weights,[.5]+[1/22]*11)
        self.assertAlmostEqual(weights.sum(),1.)
        self.rows = self.rows[:0]
        empty = self.read()
        self.assertEqual(self.meta["tactical"]["decisions"],0)
        self.assertEqual(self.meta["tactical"]["masks"],[0,0,0])
        with self.assertRaisesRegex(ValueError,"no legal tactical"):
            ppo.tactical_ppo_update(self.src,self.dst,0,[empty])
        self.assertFalse(self.dst.exists())

    def test_weighted_clipped_loss_and_gradient(self):
        r = self.rows
        x,m,a = r["x"].astype(float),r["mask"],r["action"]
        w = np.random.default_rng(9).normal(0,.05,self.w.shape)
        w[0,-1] = .6
        old = np.full(len(x),-np.log(2.))
        adv,y = np.linspace(-1,1,len(x)),np.linspace(2,-1,len(x))
        weights = ppo.episode_weights([2,10])
        def evaluate(model,sl=slice(None),mass=weights):
            return ppo.objective(model,x[sl],m[sl],a[sl],old[sl],adv[sl],y[sl],1.5,.15,.015,mass)
        g,info = evaluate(w)
        self.assertTrue(0<info["clip_fraction"]<1)
        g1,m1 = evaluate(w,slice(2),None)
        g2,m2 = evaluate(w,slice(2,None),None)
        np.testing.assert_allclose(g,(g1+g2)/2,atol=1e-14)
        for key in info:
            self.assertAlmostEqual(info[key],(m1[key]+m2[key])/2)
        numerical = np.zeros_like(w)
        for idx in np.ndindex(w.shape):
            step = np.zeros_like(w)
            step[idx] = 1e-5
            numerical[idx] = (evaluate(w+step)[1]["loss"]-evaluate(w-step)[1]["loss"])/2e-5
        np.testing.assert_allclose(g,numerical,atol=1e-8,rtol=0)
        for bad in (weights*2,weights[:-1],np.full(len(x),np.nan)):
            with self.assertRaises(ValueError):
                evaluate(w,mass=bad)

    def test_weighted_rms_exact_kl_and_invariance_to_episode_repetition(self):
        r = self.read().rows
        def episode(rows,y):
            return ppo.Episode(0,True,4.,rows,np.full(len(rows),y))
        def update(dest,repeats):
            eps = [episode(r[:1],5.),episode(r[:0],0.),episode(np.tile(r[1:],repeats),-2.)]
            return ppo.tactical_ppo_update(self.src,dest,0,eps,lr=.015,epochs=3,kl=.008)
        info = update(self.dst,1)
        other = self.root/"repeat.bin"
        repeated = update(other,9)
        self.assertEqual((info["eps"],info["valid_eps"],info["zero_eps"]),(3,2,1))
        self.assertEqual(info["episode_rows"],[1,0,11])
        self.assertAlmostEqual(info["adv_rms"],np.sqrt((25+4)/2))
        self.assertEqual((info["cand"],info["pick"]),([4]*3,[2]*3))
        self.assertEqual(self.dst.read_bytes(),other.read_bytes())
        self.assertAlmostEqual(info["kl"],repeated["kl"])
        x,m = r["x"].astype(float),r["mask"]
        p,old = ppo.policy(self.w,x,m,4.)
        _,new = ppo.policy(ppo.load(self.dst,0)[1],x,m,4.)
        kl = (p*(old-new)).sum(1)
        self.assertAlmostEqual(info["kl"],(kl[0]+kl[1:].mean())/2)
        self.assertGreater(abs(info["kl"]-kl.mean()),1e-7)

    def test_greedy_stats_strictly_above_keep_and_missing_family(self):
        candidate = self.w.copy()
        candidate[1:4,-1] = [8.,8.1,7.9]
        info = ppo.action_stats(self.rows,self.w,candidate,4.)
        self.assertEqual(info["greedy_gt0"],[0,4,0])
        self.assertEqual(info["effective"],[2,2,2])
        info = ppo.action_stats(self.rows[:1],self.w,candidate,4.)
        self.assertEqual(info["cand"],[1,0,0])
        self.assertIsNone(info["p_alt_mean"][1])
        self.assertIsNone(info["gap_p10_p50_p90_max"][2])

    def test_loss_gradient_mask_and_entropy(self):
        r = self.rows
        r["action"] = [0,1]*6
        r["mask"] = 3
        x = r["x"].astype(float)
        _,lp = ppo.policy(self.w,x,r["mask"],4)
        old = lp[np.arange(len(x)),r["action"]]
        args = x,r["mask"],r["action"],old,np.linspace(-1,1,len(x)),np.ones(len(x)),4,.2,.03
        g,info = ppo.objective(self.w,*args)
        self.assertTrue(np.isfinite(g).all())
        self.assertFalse(g[2:4].any())
        for idx in ((0,12),(1,22),(1,-1),(4,-1)):
            step = np.zeros_like(self.w)
            step[idx] = 1e-5
            def loss(sign):
                return ppo.objective(self.w+sign*step,*args)[1]["loss"]
            self.assertAlmostEqual(g[idx],(loss(1)-loss(-1))/2e-5,places=7)

    def test_reward_only_team_and_cleanup(self):
        ep = self.read()
        self.assertFalse(self.file.exists())
        self.assertEqual(ep.rows.tobytes(),self.rows.tobytes())
        np.testing.assert_allclose(ep.returns,2.5+1.4*225/500+.3)
        self.rows["status"][self.rows["action"]>0] = 5
        np.testing.assert_array_equal(self.read().returns,ep.returns)
        self.rows["margin"] = 100
        self.rows["hold"] = .1
        np.testing.assert_allclose(self.read().returns,ep.returns-.38)

    def test_ppo_and_kl_backtrack(self):
        ep = self.read()
        original = self.src.read_bytes()
        metrics = ppo.tactical_ppo_update(self.src,self.dst,0,[ep],lr=.5,kl=.0001,epochs=2)
        self.assertTrue(metrics["finite"] and metrics["actor_delta"]>0)
        self.assertTrue(all(0<=r["kl"]<=.0001 for r in metrics["epochs"]))
        self.assertGreater(metrics["epochs"][0]["backtracks"],0)
        self.assertEqual(ppo.load(self.dst,0)[0],1)
        self.assertEqual(ppo.adam(self.dst,1)[0],metrics["clock"])
        self.assertEqual(self.src.read_bytes(),original)
        with self.assertRaises(ValueError):
            ppo.tactical_ppo_update(self.dst,self.root/"stale.bin",0,[ep])

    def test_forged_masks_logp_and_outcomes(self):
        for field,bad in (("mask",4),("mask",5),("action",3),("logp",0.),("status",0),
                          ("read_sec",1.),("sec",float("nan")),("hold",1.)):
            before = self.rows[field][0]
            self.rows[field][0] = bad
            with self.subTest(field=field,bad=bad),self.assertRaises(ValueError):
                self.read()
            self.assertFalse(self.file.exists())
            self.rows[field][0] = before
        self.meta["ep"] = 2
        with self.assertRaises(ValueError):
            self.read()

    def test_readonly_faction_and_no_clobber(self):
        with self.assertRaises(FileExistsError):
            ppo.initialize(self.src,1)
        with self.assertRaises(ValueError):
            ppo.load(self.src,1)
        with self.assertRaises(ValueError):
            ppo.save(self.dst,1,0,self.w+np.inf)
        self.assertFalse(self.dst.exists())

    def test_native_hidden_copy_and_ttraj(self):
        cpp = r"""
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define COH2_GYM_TACTICAL 1
#include "gym_engine.h"
#include <cassert>
#include <iostream>
using namespace gym_engine;
int main(){
    g_explore=false; g_diff=3; g_epActive=true; g_model.generation=1587;
    g_workerId=3; g_mapIdx=2; g_episodeCounter=1; g_lastStepSec=3;
    g_macSteps.emplace_back(); g_macState.h[0]=.75f; g_micStates[12].h[0]=-.25f;
    std::strcpy(g_trajDir,".");
    g_rngState=77;
    assert(tactical.begin(false));
    tactical.frame(5,1,1.5);
    assert(tactical.request("D|12|7|1|0").empty());
    for (int mask : {3,5,9}) {
        std::string s="D|12|"+std::to_string(mask)+(mask==9?"|0":"|99");
        for(int i=0;i<32;++i) s+="|0";
        auto reply=tactical.request(s.c_str());
        assert(!reply.empty() && tactical.rows.back().action==0);
        g_macSteps.emplace_back();
    }
    assert(g_rngState==77 && g_macState.h[0]==.75f && g_micStates[12].h[0]==-.25f);
    assert(tactical.commit(1,225,0,1024));
    std::cout << GetCurrentProcessId();
}"""
        exe = self.root/"test.exe"
        subprocess.run(["g++","-std=c++20","-O1","-I",ROOT/"hook/src","-x","c++","-","-o",exe],
                       cwd=self.root,input=cpp,text=True,check=True)
        env = dict(os.environ,COH2_TACTICAL_SOVIET=str(self.src),COH2_TACTICAL_SAMPLE="0",COH2_TACTICAL_TEMP="1")
        pid = int(subprocess.check_output([exe],cwd=self.root,env=env))
        path, = self.root.glob("*.ttraj")
        ep = ppo.consume(path,self.src,0,self.meta,pid,False,1)
        self.assertTrue((ep.rows["x"][:,0]==.75).all() and (ep.rows["x"][:,64]==-.25).all())
        self.assertEqual(self.meta["tactical"]["choices"],[3,0,0,0])
        with self.assertRaises(ValueError):
            ppo.tactical_ppo_update(self.src,self.dst,0,[ep])

    def test_r3_initial_and_greedy_boundary(self):
        for side in (0,1):
            f = self.root/f"r3_{side}.bin"
            ppo.initialize(f,side,1.)
            gen,w = ppo.load(f,side)
            self.assertEqual((gen,np.count_nonzero(w),w[0,-1],ppo.adam(f,gen)[0]),(0,1,1.,0))
            p,_ = ppo.policy(w,self.rows["x"],self.rows["mask"],1.4)
            np.testing.assert_allclose(1-p[:,0],1/(1+np.exp(1/1.4)))
            self.assertFalse(p.argmax(1).any())

    def make_windows(self, outcome=("alive",.5,2)):
        self.rows["x"][:,125] = .75
        ep = self.read()
        events = {i+1:(int(d["sid"]),int(d["action"]),int(d["mask"]),3.,23.,.75,3,*outcome)
                  for i,d in enumerate(ep.rows)}
        return ep,events

    def test_r3_no_action_reward_and_death_dominates_win(self):
        for outcome,expected in [(("alive",.5,2),-.75*.25),(("alive",1.,4),0.),
                                 (("unknown",-1.,-1),0.),(("dead",0.,0),-.75)]:
            ep,events = self.make_windows(outcome)
            ppo.attach_windows(ep,events,self.meta)
            np.testing.assert_array_equal(ep.local,np.full(12,expected))
            self.assertEqual(len(self.meta["tactical"]["window20"]),6)
            np.testing.assert_allclose(ep.returns,2.5+1.4*225/500+.3)
            if expected==-.75:
                self.assertTrue((ppo.r3_advantage(np.full(12,100.),ep.local)<0).all())
            with self.assertRaises(ValueError):
                ppo.attach_windows(ep,events,self.meta)

    def test_r3_censored_and_corrupt_snapshots(self):
        ep,events = self.make_windows(("short",-1.,-1))
        for i,event in events.items():
            events[i] = (*event[:4],22.,*event[5:])
        with self.assertRaises(ValueError):
            ppo.attach_windows(ep,events,self.meta)
        ppo.attach_windows(ep,events,dict(self.meta,seconds=22.))
        self.assertFalse(ep.local.any())
        ep,events = self.make_windows()
        for j,bad in enumerate([22,0,5,2.5,23.125,.65,0,"dead",float("nan"),0]):
            changed = list(events[1])
            changed[j] = bad
            with self.subTest(j=j),self.assertRaises(ValueError):
                ppo.attach_windows(ep,{**events,1:changed},self.meta)
        for invalid in [{},{**events,13:events[1]}]:
            with self.assertRaises(ValueError):
                ppo.attach_windows(ep,invalid,self.meta)
        for invalid in (np.array([.001]),np.array([-.76]),np.array([np.inf]),np.zeros(2)):
            with self.assertRaises(ValueError):
                ppo.r3_advantage(np.zeros(1),invalid)

    def test_r3_log_sessions_identity_restarts_and_both_seats(self):
        def marker(kind,ep,j):
            return f"TACTICAL_{kind} ep={ep} fac={j} gen=0"
        event = ("[42] GYM_LUA:  SOV P4_WINDOW side=soviet t=23.000 id=1 sid=7 act=0 "
                 "start=3.000 mask=5 hp0=0.76500000 n0=4 state=dead hp1=0.00000000 n1=0")
        lines = []
        for ep in [1,2]:
            lines += [marker("LOAD",ep,0),marker("LOAD",ep,1),event.replace("soviet","german"),
                      event,marker("COMMIT",ep,0),marker("COMMIT",ep,1)]
        parsed = ppo.read_windows("\n".join(lines),[0,1],[1,2])
        self.assertEqual(len(parsed),4)
        self.assertEqual(parsed[2,1][1],(7,0,5,3.,23.,.765,4,"dead",0.,0))
        for seq in (lines[1:],lines[:-1],lines+[event],lines+lines,
                    lines[:2]+[event]+lines[2:],lines[:2]+[event+" bad"]+lines[2:]):
            with self.assertRaises(ValueError):
                ppo.read_windows("\n".join(seq),[0,1],[1,2])

    def test_r3_frequency_cap_time_and_episode_balance(self):
        ep,ev = self.make_windows()
        r = self.rows.copy()
        r["mask"] = [3]+[5]*11
        def part(rows):
            return ppo.Episode(0,True,4.,rows,np.zeros(len(rows)))
        w,b = ppo.r3_weights([part(r),part(r[:0])])
        self.assertEqual(b["factor"],[2.,1.,1.])
        np.testing.assert_allclose(w,[2/13]+[1/13]*11)
        r["sid"] = 1
        r["sec"] = np.arange(12)*1.5
        r["mask"] = 5
        parts = [part(r),part(r[:0]),part(r[:1])]
        w,b = ppo.r3_weights(parts)
        np.testing.assert_allclose(w[1:12]/w[0],1.5/20)
        np.testing.assert_allclose([w[:12].sum(),w[-1]],[.5,.5])
        r["action"] = 0
        r["status"] = 0
        np.testing.assert_array_equal(w,ppo.r3_weights(parts)[0])
        r["sec"][1] = 0
        with self.assertRaises(ValueError):
            ppo.r3_weights(parts)
        with self.assertRaises(ValueError):
            ppo.r3_weights([part(r[:0])])

    def test_r3_mobilization_keeps_raw_hp_and_removes_only_denominator_loss(self):
        ep,events = self.make_windows()
        lines = ["TACTICAL_LOAD ep=1 fac=0 gen=0"]
        for i in (2,3,5,6):
            sid,a,m = events[i][:3]
            # Same total HP, real damage, reinforcement, and no change apart from rounding.
            end = {2: .64285713, 3: .42857143, 5: 1., 6: .64285713}[i]
            lines.append(f"P4_WINDOW side=soviet t=23.000 id={i} sid={sid} act={a} start=3.000 "
                         f"mask={m} hp0=0.75000000 n0=5 state=alive hp1={end:.8f} n1={7 if i==5 else 5} "
                         "max0=6 max1=7")
        lines.append("TACTICAL_COMMIT ep=1 fac=0 gen=0")
        tagged = ppo.read_windows("\n".join(lines),[0],[1])[1,0]
        self.assertEqual(tagged[2][8:],(.64285713,5,6,7))
        ppo.attach_windows(ep,{**events,**tagged},self.meta)
        np.testing.assert_allclose(ep.local[[1,2,4,5]],[0.,-.1875,0.,0.],atol=1e-8)
        self.assertEqual(ep.local[0],-.1875)
        self.assertEqual(self.meta["tactical"]["window20"]["5/2"]["hurt"],1)

    def test_r3_reject_invalid_capacity_markers(self):
        raw = ("TACTICAL_LOAD ep=1 fac=0 gen=0\n"
               "P4_WINDOW side=soviet t=23.000 id=1 sid=1 act=0 start=3.000 mask=5 "
               "hp0=0.64999998 n0=5 state=alive hp1=0.55714285 n1=5 max0=6 max1=7\n"
               "TACTICAL_COMMIT ep=1 fac=0 gen=0")
        for key,value in (("max0=6","max0=5"),("max1=7","max1=6"),("n0=5","n0=7"),
                          ("n1=5","n1=8"),("alive","dead"),("mask=5","mask=3")):
            with self.subTest(key=key),self.assertRaises(ValueError):
                ppo.read_windows(raw.replace(key,value),[0],[1])
        with self.assertRaises(ValueError):
            ppo.read_windows(raw.replace("soviet","german").replace("fac=0","fac=1"),[1],[1])

    def test_r3_recorded_mobilization_and_legacy_cost(self):
        # C24 w00/e1/d8, and the first decision of the R3 w02/e1 paired seat.
        for h0,h1,n0,n1,correct in ((.64999998,.55714285,5,5,0.),
                                     (.52708334,.08392857,4,1,-.32187500625)):
            ep,events = self.make_windows()
            for i in (2,5):
                self.rows["x"][i-1,125] = h0
                events[i] = (*events[i][:5],h0,n0,"alive",h1,n1)
            ep = self.read()
            events[2] += (6,7)
            ppo.attach_windows(ep,events,self.meta)
            self.assertAlmostEqual(ep.local[1],correct)
            self.assertAlmostEqual(ep.local[4],-.75*(h0-h1))

    def test_r3_loss_gradient_sign_symmetric_alternative_vs_keep(self):
        for mask,action in zip((3,5,9),(1,2,3)):
            w = np.zeros_like(self.w)
            x = self.rows["x"][:2].astype(float)
            x[1] = x[0]
            m,a = np.full(2,mask),np.array([0,action])
            for dead,sign in ((0,-1),(1,1)):
                local = np.zeros(2)
                local[dead] = -ppo.LOSS_CAP
                adv = ppo.r3_advantage(np.zeros(2),local)
                g,_ = ppo.objective(w,x,m,a,np.full(2,-np.log(2)),adv,np.zeros(2),1.,.15,0.)
                self.assertEqual(np.sign(g[action,-1]-g[0,-1]),sign)
                self.assertAlmostEqual(g[action,-1],sign*ppo.LOSS_CAP/4)

    def test_r3_synthetic_outcomes_move_all_three_gaps_both_ways(self):
        # Identical states and neutral team targets. Only reverse the synthetic
        # outcome labels. These are disposable numerical fixtures, not game data.
        for keep_lost in (True,False):
            rng = np.random.default_rng(42)
            src = self.root/f"start_{keep_lost}.bin"
            ppo.initialize(src,0,1.)
            first_cross = None
            for step in range(1,13):
                gen,w = ppo.load(src,0)
                rows = np.zeros(120,ppo.ROW)
                rows["mask"] = [3,5,9]*40
                rows["sid"] = np.arange(1,121)
                rows["sec"] = 100
                rows["x"][:,-1] = 1.
                rows["x"][:,:64] = .5
                rows["x"][:,125] = 1.
                p,lp = ppo.policy(w,rows["x"],rows["mask"],1.4)
                take = rng.random(len(rows)) < 1-p[:,0]
                rows["action"] = np.where(take,np.tile([1,2,3],40),0)
                rows["logp"] = lp[np.arange(len(rows)),rows["action"]]
                ep = ppo.Episode(gen,True,1.4,rows,np.zeros(len(rows)))
                events = {i+1:(d["sid"],d["action"],d["mask"],100.,120.,1.,1,
                               *(("dead",0.,0) if take[i]!=keep_lost else ("alive",1.,1)))
                          for i,d in enumerate(rows)}
                ppo.attach_windows(ep,events,dict(seconds=130,tactical={}))
                dst = self.root/f"{keep_lost}_{step}.bin"
                info = ppo.tactical_ppo_update(src,dst,0,[ep],r3=True,epochs=3,lr=.0015,
                                              clip=.15,ent=.015,kl=.008)
                src = dst
                if min(info["gap_mean"])>0 and first_cross is None:
                    first_cross = step
                self.assertLessEqual(info["kl"],.008)
            print("R3_SYNTHETIC keep_lost",keep_lost,"first_cross",first_cross,"final",info["gap_mean"])
            if keep_lost:
                self.assertIsNotNone(first_cross)
                self.assertGreater(min(info["gap_mean"]),0)
            else:
                self.assertIsNone(first_cross)
                self.assertLess(max(info["gap_mean"]),-1.)

    def test_r3_optimizer_with_exact_weighted_kl(self):
        ep,events = self.make_windows()
        with self.assertRaises(ValueError):
            ppo.tactical_ppo_update(self.src,self.dst,0,[ep],r3=True)
        ppo.attach_windows(ep,events,self.meta)
        with self.assertRaises(ValueError):
            ppo.tactical_ppo_update(self.src,self.dst,0,[ep])
        eps = [ppo.Episode(0,True,4.,ep.rows[s],ep.returns[s],ep.local[s])
               for s in (slice(1),slice(1,1),slice(1,None))]
        info = ppo.tactical_ppo_update(self.src,self.dst,0,eps,r3=True,lr=.05,kl=.002)
        x,m = ep.rows["x"].astype(float),ep.rows["mask"]
        p,old = ppo.policy(self.w,x,m,4.)
        _,w = ppo.load(self.dst,0)
        _,new = ppo.policy(w,x,m,4.)
        weights,_ = ppo.r3_weights(eps)
        self.assertAlmostEqual(info["kl"],weights@np.sum(p*(old-new),axis=1))
        self.assertLessEqual(info["kl"],.002)
        self.assertAlmostEqual(info["r3"]["mean_local"],-.75*.25)
        for i,mask in enumerate((3,5,9),1):
            self.assertAlmostEqual(info["gap_mean"][i-1],(x[m==mask]@(w[i]-w[0])).mean())


@unittest.skipUnless(LuaRuntime,"requires lupa.lua51")
class Tactics(unittest.TestCase):
    def setUp(self):
        self.vm = LuaRuntime()
        sources = [fieldcraft_exec.source(True)] + [(ROOT/f"{n}.scar").read_text("utf8")
                   for n in ("anti_armor","tactical_exec","tactical_branch")]
        ext = smoke_gym.GYM_EXT_SCAR.read_text("utf8")
        splitter = ext[ext.index("local function Gym_Split"):ext.index("-- Commands are requests.")]
        self.vm.execute("\n".join(sources+[STUB,COMMON,splitter])+"""
        newField=Fieldcraft_New
        requests={};side="soviet";clock=90;take=0
        function Gym_Tactical(line)
            if string.sub(line,3,3)=="R" then return "OK" end
            local f=split(line,"|")
            assert(#f==37)
            requests[#requests+1]=f
            return #requests.."|"..take.."|-0.5"
        end
        function Player_GetID(p) return p end
        function Player_GetRaceName(p) return side end
        function PromoterCapability_NormalizeRace(x) return x end
        function Squad_GetPlayerOwner(s) return 1 end
        function World_OwnsSquad(s) return false end
        function Squad_IsMoving(s) return moving end
        function Squad_IsAttacking(s) return hurt end
        function Squad_IsUpgradingAny(s) return false end
        function Squad_IsReinforcing(s) return false end
        function Player_HasUpgrade() return false end
        function Player_CanConstructOnPosition() return can end
        function Player_GetResourceRate() return .1 end
        function Command_PlayerSquadConstructBuilding(p,g,eb) calls[#calls+1]=eb end
        function Command_PlayerSquadConstructFence(p,g,eb) calls[#calls+1]=eb end
        function Squad_GetAttackTargets(s,g) g[1]=s==a and b or a end
        function Squad_GetCoverLevel() return cover or 0 end
        function setup(fac,r3)
            side=fac
            branch=Gym_TacticalBranch(fac,"",function(x) return x end,echo,Gym_Split,r3)
        end
        function act(raw)
            branch.context(1,own,clock,{},tech or 0,2)
            return branch.plan(raw,1,own,visible,{},hq)
        end
        setup(side)
        """)

    def test_no_rule_override_or_fog_leak(self):
        self.vm.execute("""
        local cmd="MOVE|1|-20|0;"
        hidden=true;assert(act(cmd)==cmd and #requests==0)
        hidden=false;assert(act(cmd)==cmd and requests[1][4]=="3")
        assert(#calls==0)
        take=1;assert(act(cmd)=="P4|1;")
        assert(branch.issue(1) and calls[1]=="reverse")
        """)

    def test_gun_hq_and_busy_exclusions(self):
        self.vm.execute("""
        a.bp="m1942_zis-3_76mm_at_gun_squad_mp"
        a.e.bp="m1942_76mm_divisional_gun_zis-3_mp"
        act("MOVE|1|-50|0"); act("RET|1"); act("MOVE|1|-20|0;REP|1|8")
        assert(#requests==0)
        act("MOVE|1|-20|0");assert(#requests==1 and requests[1][4]=="3")
        """)

    def test_evasion_mask_needs_no_effective_at(self):
        self.vm.execute("""
        a.bp="conscript_squad_mp";cmd=SQUADSTATEID_AttackMove
        item="ptrs_41_anti_tank_rifle_mp";act("AMOVE|1|0|0")
        item=nil;tech=1;act("CAP|1|41")
        tech=0;pinned=true;act("CAP|1|41");pinned=false
        hidden=true;act("CAP|1|41");hidden=false
        act("RET|1");act("SNARE|1|2");assert(#requests==0)
        take=2;assert(act("CAP|1|41")=="P4|1")
        assert(requests[1][4]=="5" and requests[1][8]=="1" and branch.issue(1))
        assert(calls[1]==-7)
        """)

    def test_construction_window_and_spacing(self):
        self.vm.execute("""
        clock=180;a.bp="conscript_squad_mp";visible={}
        act("");hurt=false;cover=2;act("")
        cover=0;can=false;act("");can=true;moving=true;act("")
        moving=false;act("BUILD|1|2");assert(#requests==0)
        take=3;assert(act("AMOVE|1|8|0")=="P4|1" and requests[1][4]=="9")
        assert(branch.issue(1) and calls[1]=="sand_bag_soviet__construction__mp")
        own[3]={id=3,bp=a.bp,e={x=3,z=1}}
        -- The second builder is too close to an active site.
        function Player_GetEntities() return {} end
        function EGroup_CountSpawned() return 0 end
        act("");assert(#requests==1)
        """)

    def test_build_keep_per_squad_15_seconds_and_cap_protection(self):
        self.vm.execute("""
        a.bp="conscript_squad_mp";visible={};hurt=false
        clock=179.875;act("");act("AMOVE|1|5|0");assert(#requests==0)
        clock=180;local cap="CAP|1|8"
        assert(act(cap)==cap and #requests==0)
        act("");assert(#requests==1 and requests[1][4]=="9")
        own[3]={id=3,bp=a.bp,e={x=30,z=1}}
        clock=181.5;act("");assert(#requests==2 and requests[2][3]=="3")
        clock=194.875;act("");assert(#requests==2)
        clock=195;assert(act(cap)==cap and #requests==2)
        local cmd="AMOVE|1|5|0"
        assert(act(cmd)==cmd and #requests==3 and requests[3][3]=="1" and requests[3][4]=="9")
        assert(#calls==0)
        """)

    def test_build_keep_never_blocks_evade_or_reverse(self):
        self.vm.execute("""
        clock=180;a.bp="conscript_squad_mp";visible={};hurt=false
        act("");assert(requests[1][4]=="9")
        clock=181.5;visible={[2]=b};hurt=true
        act("CAP|1|41");assert(requests[2][4]=="5")
        -- Reuse the ID to check that even the reverse path has no shared gate.
        clock=183;a.bp="t_34_76_squad_mp"
        act("MOVE|1|-20|0");assert(requests[3][4]=="3")
        """)

    def test_build_dispatch_90_seconds_preserves_new_cap_and_evade(self):
        self.vm.execute("""
        function Player_GetEntities() return {} end
        function EGroup_CountSpawned() return 0 end
        clock=180;a.bp="conscript_squad_mp";visible={};hurt=false;take=3
        assert(act("AMOVE|1|7|0")=="P4|1" and branch.issue(1))
        clock=181.5;take=0
        assert(act("CAP|1|8")=="CAP|1|8" and #requests==1)
        assert(string.find(log[#log],"superseded=CAP"))
        clock=183;visible={[2]=b};hurt=true
        act("");assert(requests[2][4]=="5")
        clock=269.875;visible={};hurt=false;act("");assert(#requests==2)
        clock=270;act("");assert(#requests==3 and requests[3][4]=="9")
        """)

    def test_rejected_build_keeps_only_15_second_cooldown(self):
        self.vm.execute("""
        clock=180;a.bp="conscript_squad_mp";visible={};hurt=false;take=3
        act("");can=false;assert(not branch.issue(1))
        can=true;clock=194.875;act("");assert(#requests==1)
        clock=195;act("");assert(#requests==2 and #calls==0)
        """)

    def test_only_approved_builders_and_no_mines(self):
        self.vm.execute("""
        clock=180;visible={};hurt=false;money=500
        for _,s in ipairs({"soviet","german"}) do
            setup(s)
            for _,bp in ipairs({"combat_engineer_squad_mp","pioneer_squad_mp","conscript_squad_mp"}) do
                a.bp=bp
                local fc=newField(1,s,true)
                for _,kind in ipairs({"mine","teller","field"}) do
                    local ok,why=fc.submit(a,kind,a.e,hq,0)
                    assert(not ok and why=="unverified_cost")
                end
                assert(act("CAP|1|100")=="CAP|1|100")
                act("")
            end
        end
        assert(#requests==2 and #calls==0)
        """)

    def test_selfplay_plan_order_and_custom_scar_exclusion(self):
        code = branch.instrument(smoke_gym.GYM_EXT_SCAR.read_text("utf8"))
        self.vm.compile(code)
        self.assertIn("local sendA, sendB = dispatchA(u), dispatchB(v)",code)
        self.assertNotIn("GYM_STATE.opp_hq_pos = Gym_FindHqPos(opp_p)",code)
        self.assertNotIn("curOppAlive[sid] = isVeh",code)
        with patch.dict(os.environ,COH2_GYM_SAFE_REVERSE="1"),self.assertRaises(ValueError):
            smoke_gym.build_gym_scar(ROOT/"unused.scar","soviet",3,tactical_branch=True)

    def test_r3_observe_keep_and_unissued_pick_at_exact_deadlines(self):
        self.vm.execute("""
        setup(side,true)
        function Player_GetSquads(p) assert(p==1);return roster end
        function Squad_IsValid(sid) assert(sid==1);return false end
        local cmd="MOVE|1|-20|0"
        act(cmd);clock=91.5;take=1;act(cmd)
        clock=109.875;branch.funds();assert(#log==2)
        roster={a};clock=110
        function Squad_GetHealthPercentage(s) assert(s==a); return .4 end
        branch.funds();branch.funds();assert(#log==3)
        assert(string.find(log[3],"id=1 sid=1 act=0") and string.find(log[3],"state=alive hp1=0.40000000"))
        roster={};clock=111.5;branch.funds();branch.finish()
        assert(#log==4 and string.find(log[4],"id=2 sid=1 act=1") and string.find(log[4],"state=dead"))
        assert(#calls==0)
        """)

    def test_r3_short_missing_alive_and_reused_id(self):
        self.vm.execute("""
        setup(side,true)
        function Player_GetSquads(p) return roster end
        function Squad_IsValid(sid) return true end
        local cmd="MOVE|1|-20|0"
        act(cmd);clock=91.5;act(cmd);clock=93;act(cmd)
        roster={};clock=110;branch.funds()
        assert(string.find(log[4],"state=unknown"))
        roster={{id=1,bp="changed"}};clock=111.5;branch.funds()
        assert(string.find(log[5],"state=unknown"))
        branch.finish();clock=113;branch.funds()
        assert(#log==6 and string.find(log[6],"state=short"))
        """)

    def test_r3_conscript_capacity_and_distances_are_observation_only(self):
        self.vm.execute("""
        setup(side,true)
        function Player_GetSquads(p) return {a} end
        function Squad_GetMax(s) assert(s==a);return maximum end
        local cmd="MOVE|1|-20|0"
        SQUADSTATEID_Move={};_G.cmd=SQUADSTATEID_Move
        assert(act(cmd)==cmd and string.find(log[1],"frontD=15.000 nearD=15.000 homeD=50.000 active=MOVE"))
        _G.cmd=SQUADSTATEID_Combat
        clock=110;branch.funds()
        a.bp="conscript_squad_mp";maximum=6
        assert(act("")=="" and string.find(log[3],"armorD=15.000 active=COMBAT"))
        clock=130;maximum=7;branch.funds()
        assert(string.find(log[4],"max0=6 max1=7"))
        act("");clock=150;branch.funds()
        assert(not string.find(log[6],"max0") and #calls==0)
        """)

    def test_r3_script_toggle_and_fog_boundary(self):
        raw = smoke_gym.GYM_EXT_SCAR.read_text("utf8")
        code = branch.instrument(raw,r3=True)
        self.vm.compile(code)
        self.assertIn("branch.finish()",code)
        self.assertNotIn("branch.finish()",branch.instrument(raw))
        window = code.split("local function settle(terminal)")[1].split("local pending,sites")[0]
        for bad in ("visible","opp_p","World_GetEntity","Cmd_","Gym_Tactical("):
            self.assertNotIn(bad,window)
        with self.assertRaises(ValueError):
            smoke_gym.build_gym_scar(ROOT/"unused.scar","soviet",3,tactical_r3=True)


class Scheduling(unittest.TestCase):
    def test_worker_args_and_freeze(self):
        a = Namespace(tactical_seed=42,tactical_temp=4.,anneal_iters=0,freeze=True,sample_eval=False)
        r = branch.Rollout(a,[],1)
        self.assertEqual(r.flags([Path("a"),Path("b")],1),[
            "--tactical-branch","--tactical-seed","42","--tactical-temp","1.0",
            "--tactical-soviet","a","--tactical-german","b"])
        a.freeze=False
        self.assertIn("--tactical-sample",branch.Rollout(a,[],1).flags([None,None],1))
        a.tactical_r3=True
        self.assertIn("--tactical-r3",branch.Rollout(a,[],1).flags([None,None],1))

    def test_tactical_replay_export_rejected(self):
        import sys
        import train_native as tr
        with patch.object(sys,"argv",["train_native.py","--tactical-branch","--mode","eval",
            "--archive-replays","--out-dir","unused","--faction","soviet","--diff","3",
            "--init-model","dummy"]),self.assertRaises(SystemExit):
            tr.main()

    def test_failed_worker_cleanup(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            folder=Path(td)
            traj=folder/"trajs"/"soviet"
            traj.mkdir(parents=True)
            for s in (".traj",".traj.tmp",".ttraj",".ttraj.tmp"):
                (traj/("frame"+s)).touch()
            a=Namespace(freeze=False,anneal_iters=0,tactical_seed=42,tactical_temp=3.)
            with patch.object(branch.sp,"collect",side_effect=RuntimeError),self.assertRaises(RuntimeError):
                branch.collect(a,None,folder,[],[],[],None,1,[])
            self.assertFalse(list(traj.iterdir()))


if __name__=="__main__":
    unittest.main()
