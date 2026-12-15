"""Paired collection, read-only rollout, native state isolation and shadow ABI."""
import argparse
import contextlib
import ctypes as ct
import io
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import duplex_live
import selfplay as sp
import train_native as trainer

G = Path(__file__).resolve().parent
MJA = G.parent/"coh2_multimodal_jepa/verified/phase3/unified_duplex.mja"


def record(side, rewards=None):
    sign = 1-2*side
    rewards = rewards if rewards is not None else [.28*sign, 2.5*sign]
    a,b = (100,0) if not side else (0,100)
    data = sp.HEADER.pack(0x47594D34,side,4,sign,a,b,80,
                         2,1,1,0,0,0,1,2,1,0,0,4,0,40,0,0,
                         0,2,1,130+side,.3,.4,.5,.2,sum(rewards))
    return data+b"".join(bytes(sp.MAC-4)+struct.pack("<f",r) for r in rewards)+bytes(sp.MIC+sp.PT)


class PairedRollouts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=G)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = [self.root/f"{s}.traj" for s in sp.SIDES]
        for i,p in enumerate(self.files):
            p.write_bytes(record(i))
        self.ep = dict(worker=2,ep=1,winner_team=1)

    def test_mirrored_v4_replay(self):
        a,b = sp.validate_pair(self.files,[130,131],self.ep,0)
        self.assertEqual(a["reward"],-b["reward"])
        self.assertGreater(a["reward"],0)
        self.files[1].write_bytes(record(1,[-2.5,-.28]))
        with self.assertRaises(ValueError):
            sp.validate_pair(self.files,[130,131],self.ep,0)

    def test_identity_generation_and_bad_return(self):
        with self.assertRaises(ValueError):
            sp.validate_pair(self.files[::-1],[130,131],self.ep,0)
        with self.assertRaises(ValueError):
            sp.validate_pair(self.files,[130,132],self.ep,0)
        with self.assertRaises(ValueError):
            sp.validate_pair(self.files,[130,131],dict(self.ep,worker=3),0)
        for raw in (record(0)[:-1],record(0,[0,-1]),record(0,[float("nan"),1])):
            self.files[0].write_bytes(raw)
            with self.assertRaises(ValueError):
                sp.read_v4(self.files[0],0,130)

    def test_history_is_off_policy_only_for_frozen_side(self):
        a = argparse.Namespace(workers=8,history_prob=1)
        old = dict(paths=["s0","g0"],score=[[0,1],[1,1]])
        matches = sp.choose_matches(["s1","g1"],[old],a,random.Random(42),(0,1))
        self.assertTrue(any(frozen is None for paths,frozen in matches))
        for paths,frozen in matches:
            if frozen is not None:
                self.assertEqual(paths[frozen],old["paths"][frozen])
                self.assertTrue(paths[1-frozen].endswith("1"))
        for j in (1,2):
            active = sp.schedule(j,"alternate")
            self.assertEqual(active,(j-1,))
            for paths,frozen in sp.choose_matches(["s1","g1"],[old],a,random.Random(1),active):
                self.assertNotIn(frozen,active)

    def test_optimizer_rejects_corruption(self):
        path = self.root/"model.opt"
        path.write_bytes(struct.pack("<I5i",0x4E4F5033,1,1,1,1,1) + bytes(928508-32)
                         + struct.pack("<fi",float("inf"),1))
        with self.assertRaises(ValueError):
            sp.optimizer_info(path)

    def test_unsafe_arguments_never_stage(self):
        base = ["train_native.py","--mode","selfplay","--init-soviet","s","--init-german","g",
                "--out-dir",str(self.root)]
        for opt in ([],["--reuse-archives","--tickets","250"],
                    ["--reuse-archives","--duplex-mja",str(MJA)],
                    ["--reuse-archives","--duplex-mode","live","--duplex-mja",str(MJA)],
                    ["--reuse-archives","--batch-eps","9"]):
            with patch.object(sys,"argv",base+opt), patch.object(trainer.signal,"signal"), \
                    patch("isolated_stage.private_archive_pool") as stage, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                trainer.main()
            stage.assert_not_called()

    def test_early_control_and_fog_checks(self):
        from smoke_gym import build_gym_scar
        scar = self.root/"pair.scar"
        build_gym_scar(scar,"soviet",3,selfplay=True)
        s = scar.read_text(encoding="utf8")
        self.assertIn("GYM_SELFPLAY = true",s)
        self.assertNotIn('local enabled = requested.controller == "computer"',s)
        self.assertNotIn("Rule_AddInterval(PromoterCapability_CommandBridge_Poll",s)
        self.assertLess(s.index("FATAL_SELFPLAY_START"),s.index("pcall(Gym_Init)"))
        self.assertLess(s.index("pcall(Player_CanSeeSquad, own_p, esq"),s.index("local sid = Squad_GetGameID(esq)"))
        self.assertLess(s.index("local y, dispatchB = b.tick()"),s.index("dispatchA(u)"))

    def test_native_dual_replay_and_repeated_id(self):
        src = r'''
#define NOMINMAX
#include "gym_selfplay.h"
#include <cassert>
using namespace gym_engine;
int main() {
    static_assert(sizeof(GymTrajHeader)==128 && sizeof(GymMacStep)==660 &&
                  sizeof(GymMicStep)==444 && sizeof(GymPtStep)==1556);
    std::string ids;
    assert(VerifyOpening("11|22|0|0|0|1|4|4|500|500",ids));
    assert(ids=="11|22|0|0");
    assert(!VerifyOpening("11|22|0|1|0|1|4|4|500|500",ids));
    assert(!VerifyOpening("11|22|0|0|0|3|4|8|500|500",ids));
    assert(!VerifyOpening("11|11|0|0|0|1|4|4|500|500",ids));
    static Coh2LnnMoeModel w;
    for(int k=0;k<2;++k) {
        coh2_model_init(&w,k,19+k);
        assert(coh2_model_save(k?"g.bin":"s.bin",&w));
    }
    SetEnvironmentVariableA("COH2_GYM_MODEL_PATH","s.bin");
    SetEnvironmentVariableA("COH2_GYM_MODEL_GERMAN","s.bin");
    SetEnvironmentVariableA("COH2_GYM_TRAJ_DIR",".");
    SetEnvironmentVariableA("COH2_GYM_DIFF","3");
    SetEnvironmentVariableA("COH2_GYM_EXPLORE","0");
    assert(!GermanSeat().begin(nullptr));
    SetEnvironmentVariableA("COH2_GYM_MODEL_GERMAN","g.bin");
    const char* obs="H|2.9|403|20|0|292|4|6|5|100|500|500|3000|150|-103|-150|103|1|0|91|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0\n"
        "X|0|0|0|0|0\nP|3|-1|0|0|10|0\nP|1|-1|80|-94|15|0\n"
        "S|50001|0|159|-100|1|4|4|0|0|0|0|0|0|0|0|0|0|1|0|0|0|0\n";
    std::string first,second,replay;
    float t;
    assert(seat<>.begin(nullptr) && GermanSeat().begin(nullptr));
    assert(seat<>.step(obs,first,t));
    const auto state=g_macState;
    g_lastTargetPt[50001]=99;
    g_lastOrd[50001]=11;
    assert(GermanSeat().step(obs,second,t));
    assert(g_faction==0 && g_macSteps.size()==1 && g_lastTargetPt[50001]==99);
    assert(std::memcmp(&state,&g_macState,sizeof(state))==0);
    assert(!seat<>.step(obs,replay,t)); // no duplicate tick
    assert(seat<>.begin(nullptr) && g_lastTargetPt.empty() && g_lastOrd.empty());
    assert(seat<>.step(obs,replay,t) && replay==first && !first.empty());
    assert(GermanSeat().begin(nullptr) && GermanSeat().step(obs,replay,t) && replay==second);
}
'''
        env = {k:v for k,v in os.environ.items() if not k.startswith("COH2_GYM_")}
        exe = self.root/"pair.exe"
        subprocess.run(["g++","-std=c++20","-O1","-I",G/"hook/src",G/"hook/src/gym_second_seat.cpp",
                        "-x","c++","-","-o",exe],input=src,text=True,cwd=self.root,check=True)
        subprocess.run([exe],cwd=self.root,check=True,env=env)

    def test_input_chunks_and_addresses(self):
        f = self.root/"input.txt"
        queue = duplex_live.Inbox(f)
        msg = "先去拿油。"
        f.write_bytes(msg.encode()[:4])
        self.assertIsNone(queue.read())
        with f.open("ab") as h:
            h.write(msg.encode()[4:]+b"\n\xff\n"+b"50001\t"+msg.encode()+b"\n")
        self.assertEqual(queue.read(),msg)
        self.assertEqual(queue.read(),"")
        self.assertEqual(queue.read(),(50001,msg))
        self.assertIsNone(queue.read())


    def test_c11_stream_and_named_queue_lifetime(self):
        src = r'''
#include "duplex_live.c"
#include <assert.h>
int main(int argc,char** argv) {
    assert(argc==2);
    char name[96];
    snprintf(name,sizeof name,"Local\\GymTest_%lu",(unsigned long)GetCurrentProcessId());
    assert(live_open(argv[1],name));
    HANDLE h=OpenFileMappingA(FILE_MAP_WRITE,FALSE,name);
    assert(h!=NULL);
    GymQueue *writer=MapViewOfFile(h,FILE_MAP_WRITE,0,0,sizeof(GymQueue));
    assert(writer);
    GymEvent *e=&writer->ring[0];
    e->episode=e->frame=e->has_micro=e->has_point=1;
    e->micro.dt=e->macro.dt=1.5f;
    e->micro.sq_id=50001;
    e->micro.ord_mask=15;
    e->point.n_cands=2;
    e->point.pf[1][4]=.5f;
    InterlockedIncrement(&writer->produced);
    MjaDuplex s;
    int ids[4],v[9],counts[3]; float sec;
    assert(live_init(&s) && live_next(ids,&sec)==1 && ids[2]==50001);
    assert(live_observe(&s) && s.in.pmask[1]==1 && s.in.pf[1][4]==.5f);
    assert(!live_next(ids,&sec) && live_count(counts));
    live_state(&s,v);
    assert(v[1]>=0 && v[1]<4);
    assert(!live_push(&s,"bad",3,0,1));
    assert(live_push(&s,"\xe6",1,.001f,0));
    assert(live_push(&s,"\xb2\xb9",2,.01f,1));
    live_state(&s,v);
    assert(!v[8]);
    writer->dropped=1;
    assert(live_next(ids,&sec)==-1 && !live_count(counts));
    UnmapViewOfFile(writer); CloseHandle(h);
    live_close();
}
'''
        exe = self.root/"stream.exe"
        subprocess.run(["gcc","-std=c11","-O2","-ffp-contract=off","-I",G,"-x","c","-",
                        "-o",exe,"-lm"],input=src,text=True,cwd=self.root,check=True)
        subprocess.run([exe,MJA],cwd=self.root,check=True)

    def test_pending_pair_is_discarded_on_anchor_rejection(self):
        args = argparse.Namespace(out_dir=self.root/"fresh",init_soviet=self.files[0],
                                  init_german=self.files[1],workers=2,freeze=False,history_seed=42,
                                  history_size=1,iters=3,min_batch_wins=0,anneal_iters=0,
                                  anchor_every=1,update_schedule="both",history_prob=.5)
        def update(args,trainer,directory,current,active,games):
            folder = directory/"pending"
            folder.mkdir()
            for model in sp.FILES:
                (folder/model).write_bytes(b"rejected")
            return [folder/model for model in sp.FILES]
        with patch.object(sp,"generation",return_value=123), patch.object(sp,"collect",return_value=[]), \
                patch.object(sp,"update",side_effect=update), patch.object(sp,"anchor",return_value=False), \
                contextlib.redirect_stdout(io.StringIO()):
            sp.run(args,trainer)
        self.assertFalse(list(args.out_dir.rglob("*.bin")))
        self.assertFalse(list(args.out_dir.glob("round_*")))

    def test_optimizer_paths_clocks_and_inactive_side(self):
        batch = self.root/"batch_00002"
        src = self.root/"round_00001"
        src.mkdir()
        batch.mkdir()
        current = [src/file for file in sp.FILES]
        for j,p in enumerate(current):
            p.write_bytes(b"old-"+bytes([j]))
            p.with_suffix(".bin.opt").write_bytes(bytes([j]))
            (batch/"trajs"/sp.SIDES[j]).mkdir(parents=True)
        args = argparse.Namespace(epochs=4,lr=.00015,lr_mac_mult=2.5,lr_mic_mult=1.5,lr_pt_mult=6,
                                  lr_gate_mult=1,ent=.007,target_kl=.002,entropy_temp=.8)
        def run(cmd,**kw):
            self.assertIn("--strict-gen",cmd)
            self.assertIn("--delete",cmd)
            self.assertEqual(Path(cmd[cmd.index("--traj-dir")+1]).name,"soviet")
            model = Path(cmd[cmd.index("--model")+1])
            opt = Path(cmd[cmd.index("--opt")+1])
            self.assertEqual(model.parent,batch/"pending")
            self.assertEqual(opt.read_bytes(),b"\x00")
            self.assertEqual(model.read_bytes(),b"old-\x00")
            model.write_bytes(b"new")
            opt.write_bytes(b"new-optimizer")
            from test_train_native import metric
            line=metric(124,12,"+0.0").replace("p=0.00000049)","p=0.00000049,g=0.000134)")
            return subprocess.CompletedProcess(cmd,0,line,"")
        with patch.object(sp,"generation",side_effect=[123,124]), \
                patch.object(trainer.subprocess,"run",side_effect=run) as called, \
                patch.object(sp,"optimizer_info",return_value=[4]*5),contextlib.redirect_stdout(io.StringIO()):
            models = sp.update(args,trainer,batch,current,(0,),[dict(soviet=dict(train=True))]*24)
        called.assert_called_once()
        self.assertEqual(models[0].read_bytes(),b"new")
        self.assertEqual(current[0].read_bytes(),b"old-\x00")
        self.assertEqual(models[1].read_bytes(),current[1].read_bytes())
        self.assertEqual(models[1].with_suffix(".bin.opt").read_bytes(),b"\x01")

