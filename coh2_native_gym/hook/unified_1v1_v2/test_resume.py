"""Offline continuation, ownership and entry point regressions. No live dispatch."""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import struct
import tempfile
import time
import shutil
import unittest
from unittest.mock import patch

import run
from continuation import ADAM, check_adam, describe, stage
from episodes import load, save
from policy import BUILD, HOSTS, N, SOURCES, sha, warm
import pool_storage as storage
from schedule import train_plan


class Continuation(unittest.TestCase):
    def setUp(self):
        def warm_fixture(host, path):
            return shutil.copyfile(BUILD/"offline"/(host+".bin"), path)
        replacement = patch.object(run, "warm", warm_fixture)
        replacement.start()
        self.addCleanup(replacement.stop)
        temp=tempfile.TemporaryDirectory(dir=BUILD)
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.run=self.root/'run'
        self.run.mkdir()
        self.parents={}
        for side,h in enumerate(HOSTS):
            p=self.root/h/'round_0014'/(h+'.bin')
            p.parent.mkdir(parents=True)
            w=bytearray(run.warm(h,p).read_bytes())
            gen=SOURCES[side][1]+14
            struct.pack_into('<i',w,8,gen)
            struct.pack_into('<f',w,16,.91)
            p.write_bytes(w)
            opt=p.with_suffix('.opt')
            opt.write_bytes(struct.pack('<4if',ADAM,side,gen,42,.05)+bytes(8*N-4))
            save(p.with_suffix('.json'),dict(sha=sha(p),gen=gen,opt=sha(opt),parent='a'*64))
            self.parents[h]=p

    def plan(self,*opts):
        out=StringIO()
        with redirect_stdout(out):
            self.assertEqual(run.main(['--plan',*map(str,opts)]),0)
        return json.loads(out.getvalue())

    def test_default_overnight_schedule(self):
        with patch.object(run,'exclusive',side_effect=AssertionError('live')):
            plan=self.plan()
            self.assertNotIn('continuation',plan)
            self.assertEqual(plan['train'],train_plan(42,1))
            self.assertEqual(plan['seconds'],36000)
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                run.main(['--overnight'])
        with patch.object(run,'batch',side_effect=RuntimeError('offline')) as b,patch.object(run,'free_space'):
            with self.assertRaisesRegex(RuntimeError,'offline'):
                run.overnight(self.run,None,42,time.time()+36000)
            self.assertEqual(b.call_args.args[1:3],(1,dict.fromkeys(HOSTS,'initial')))
            self.assertEqual(b.call_args.kwargs,dict(german_soviet_games=7))

    def test_both_copy_optimizer_anchor_and_round(self):
        entries=[]
        for h,p in self.parents.items():
            entries.append(dict(host=h,round=p.parent.name,files={
                ext:dict(sha256=sha(p.with_suffix('.'+ext))) for ext in ('bin','json','opt')}))
        save(self.root/'MANIFEST.json',dict(entries=entries,completed_rounds=49))
        plan=self.plan('--resume-german',self.parents['german'],'--resume-soviet',self.parents['soviet'],
                       '--german-soviet-games','8')
        spec=plan['continuation']
        self.assertEqual(spec['first_round'],50)
        g=[d for d in plan['train'] if d['host']=='german']
        self.assertEqual(Counter(d['slots'][1]['race'] for d in g),dict(soviet=8,british=1,aef=1))
        self.assertEqual(len({d['map_id'] for d in g}),8)
        self.assertEqual([d for d in plan['train'] if d['host']=='soviet'],
                         [d for d in train_plan(42,50) if d['host']=='soviet'])
        run.initialize(self.run/'initial')
        stage(self.run,spec)
        for h,p in self.parents.items():
            f=run.policy(self.run,'resume',h)
            a=run.policy(self.run,'initial',h)
            self.assertEqual(sha(a),sha(BUILD/'offline'/(h+'.bin')))
            self.assertNotEqual(sha(a),sha(p))
            self.assertFalse(f.samefile(p))
            self.assertEqual(sha(f),sha(p))
            self.assertEqual(sha(f.with_suffix('.opt')),sha(p.with_suffix('.opt')))
            self.assertEqual(spec['parents'][h]['step'],42)
            self.assertEqual(spec['parents'][h]['source_parent'],'a'*64)
        with patch.object(run,'batch',side_effect=RuntimeError('offline')) as b,patch.object(run,'free_space'):
            with self.assertRaisesRegex(RuntimeError,'offline'):
                run.overnight(self.run,None,42,time.time()+36000,spec)
            self.assertEqual(b.call_args.args[1:3],(50,dict.fromkeys(HOSTS,'resume')))
        with patch.object(run,'optimize',return_value=dict(epochs=1)) as opt, \
                patch.object(run,'summary',return_value=dict(wins=0,n=0,mean_dvp=0)), \
                patch.object(run.Pool,'series',return_value=[{'host':h} for h in HOSTS for _ in range(10)]):
            with redirect_stdout(StringIO()):
                run.batch(self.run,50,spec['versions'],run.Pool(1,'offline'),42,0,german_soviet_games=8)
            for h,call in zip(HOSTS,opt.call_args_list):
                self.assertEqual(call.args[:2],(self.run/'resume'/(h+'.bin'),self.run/'initial'/(h+'.bin')))
        entries[0]['files']['bin']['sha256']='0'*64
        save(self.root/'MANIFEST.json',dict(entries=entries,completed_rounds=49))
        with self.assertRaisesRegex(ValueError,'archive digest'):
            describe(self.parents['soviet'],'soviet',False)

    def test_single_faction_archive_resume(self):
        entries=[]
        p=self.parents['german']
        for label in (p.parent.name,'round_0254'):
            folder=p.parent.parent/label
            folder.mkdir(exist_ok=True)
            files={}
            for src in p.parent.glob('german.*'):
                f=folder/src.name
                if f!=src:
                    f.write_bytes(src.read_bytes())
                files[f.name]=dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f))
            entries.append(dict(round=label,files=files))
        manifest=self.root/'MANIFEST.json'
        save(manifest,dict(archive=str(self.root),entries=entries))
        spec=self.plan('--only-faction','german','--resume-german',p)['continuation']
        self.assertEqual(spec['first_round'],255)
        self.assertEqual(spec['parents']['german']['step'],42)
        entries[1]['files']['german.bin']['sha256']='0'*64
        save(manifest,dict(archive=str(self.root),entries=entries))
        with self.assertRaisesRegex(ValueError,'archive digest'):
            describe(p,'german',False)

    def test_bin_only_and_explicit_reset(self):
        for h,reset in zip(HOSTS,(True,False)):
            p=self.parents[h]
            if not reset:
                p.with_suffix('.opt').unlink()
                with self.assertRaisesRegex(ValueError,'optimizer missing'):
                    describe(p,h,False)
                p.with_suffix('.json').unlink()
            spec=self.plan('--resume-'+h,p,*(['--reset-optimizer'] if reset else []))['continuation']
            self.assertEqual(spec['versions'][h],'resume')
            self.assertIn('initial',spec['versions'].values())
            self.assertEqual(spec['first_round'],15)
            stage(self.root/h,spec)
            opt=run.policy(self.root/h,'resume',h).with_suffix('.opt')
            self.assertEqual(check_adam(opt,h,spec['parents'][h]['gen']),0)
            self.assertEqual(opt.read_bytes()[16:],bytes(8*N))

    def test_reject_wrong_side_corruption_and_changed_source(self):
        p=self.parents['soviet']
        with self.assertRaises(ValueError):
            describe(p,'german',False)
        spec=self.plan('--resume-soviet',p)['continuation']
        opt=p.with_suffix('.opt')
        raw=bytearray(opt.read_bytes())
        for offset,fmt,bad in ((4,'i',1),(8,'i',1),(12,'i',-1),(16,'f',float('nan')),(16+4*N,'f',-1)):
            copy=raw.copy()
            struct.pack_into('<'+fmt,copy,offset,bad)
            opt.write_bytes(copy)
            with self.assertRaisesRegex(ValueError,'Adam'):
                check_adam(opt,'soviet',1653)
        with self.assertRaisesRegex(ValueError,'optimizer mismatch'):
            describe(p,'soviet',False)
        with self.assertRaisesRegex(ValueError,'changed Adam'):
            stage(self.run,spec)

    def test_published_schedule(self):
        p = self.parents["german"]
        meta = load(p.with_suffix(".json"))
        save(p.with_suffix(".json"), dict(meta, through_round=258))
        self.assertEqual(describe(p, "german", True)["through_round"], 258)
        save(p.with_suffix(".json"), dict(meta, through_round=-1))
        with self.assertRaisesRegex(ValueError, "schedule progress"):
            describe(p, "german", True)

    def test_native_greedy_backtrack(self):
        # A real Adam step with tiny KL reverses both greedy decisions.
        # The reference must protect either mode, with no action-specific rule.
        from math import exp, log
        from episodes import ROW, SUFFIX
        from policy import ACTIONS, DIM
        from u_reader import HEADER
        run.initialize(self.run/'initial')
        h='german'
        parent=self.parents[h]
        gen=SOURCES[1][1]+14
        for k,z in ((1,.0005),(21,-.0005)):
            raw=bytearray(16+4*N)
            struct.pack_into('<4s3i',raw,0,b'U1V2',1,gen,N)
            struct.pack_into('<f',raw,16+4*(97961+(k-1)*DIM+159),z)
            parent.write_bytes(raw)
            parent.with_suffix('.opt').write_bytes(struct.pack('<4i',ADAM,1,gen,0)+bytes(8*N))
            save(parent.with_suffix('.json'),dict(sha=sha(parent),gen=gen,opt=sha(parent.with_suffix('.opt'))))
            for guarded in (False,True):
                folder=self.run/f'{k}_{guarded}'
                folder.mkdir()
                rows=[]
                for sign in (1,-1):
                    key=str(sign)
                    f=folder/(key+'.traj')
                    reward=sign*3.9
                    head=HEADER.pack(0x32544a55,1,3,sign,500*(sign>0),500*(sign<0),4.,
                        1,*([0]*12),0.,0.,0.,0,0,1,gen,.65,.5,.6,.35,reward)
                    macro=bytearray(660)
                    struct.pack_into('<ffi',macro,116*4,1.5,3.,1)
                    struct.pack_into('<f',macro,656,reward)
                    x=[0.]*DIM
                    x[159]=1
                    choice=sign*z<0
                    lp=-log(1+exp(-z if choice else z))
                    row=ROW.pack(1,7,1|(1<<k),k if choice else 0,2 if choice else 0,0,0,0,
                                 3.,lp,*([0.]*7),*x)
                    f.write_bytes(head+macro+SUFFIX.pack(0x32544a55,1,1,1)+row)
                    rows.append(dict(host=h,key=key,digest=key,role='train',explore=True,
                                     sha=sha(parent),traj_sha=sha(f)))
                rep=run.optimize(parent,run.policy(self.run,'initial',h),folder,rows,folder,quick=True,
                                 reference=parent if guarded else None)
                m=rep['tactics'][ACTIONS[k-1]]
                self.assertLess(m['step'],.00001)
                self.assertEqual(rep['epochs'],1)
                self.assertEqual(rep['greedy_backtracks']>0,guarded)
                self.assertEqual(m['greedy_before'],2*(z>0))
                self.assertEqual(m['greedy_after'],2*((z>0)==guarded))

    def test_native_adam_step_offline(self):
        from u_reader import HEADER
        run.initialize(self.run/'initial')
        for h, source in self.parents.items():
            for n, limit in enumerate((.01, .04)):
                spec=self.plan('--resume-'+h,source)['continuation']
                parent=spec['parents'][h]
                root=self.run/(h+str(n))
                root.mkdir()
                stage(root,spec)
                dest=root/'child'
                dest.mkdir()
                rows=[]
                for sign in (1,-1):
                    key=f'mock{sign}'
                    f=root/(key+'.traj')
                    win=int(sign>0)
                    ret=sign*3.9
                    head=HEADER.pack(0x32544a55,HOSTS.index(h),3,sign,500*win,500*(1-win),4.,
                        1,*([0]*12),0.,0.,0.,0,0,1,parent['gen'],.65,.5,.6,.35,ret)
                    macro=bytearray(660)
                    struct.pack_into('<ffi',macro,116*4,1.5,3.,1)
                    struct.pack_into('<f',macro,656,ret)
                    f.write_bytes(head+macro+struct.pack('<4i',0x32544a55,1,1,0))
                    rows.append(dict(host=h,key=key,digest=key,role='train',explore=True,
                                     sha=parent['sha'],traj_sha=sha(f)))
                result=run.optimize(run.policy(root,'resume',h),run.policy(self.run,'initial',h),
                                    dest,rows,root,quick=True,backbone_anchor_kl=limit)
                self.assertEqual(result["backbone_anchor_kl"], limit)
                self.assertEqual(result['parent'],sha(source))
                self.assertEqual(result['gen'],parent['gen']+1)
                opt=run.policy(root,'child',h).with_suffix('.opt')
                self.assertEqual(check_adam(opt,h,result['gen']),parent['step']+1)
                self.assertFalse(list(root.glob('*.traj')))


class Dispatch(unittest.TestCase):
    def test_only_unissued_german_snare_releases_prediction(self):
        from scar import library
        from lupa.lua51 import LuaRuntime
        src=library("local profiles={}\n")
        start=src.index('V2Budget(V.player,lines,split,function(id,op)')
        stop=src.index('end)',start)+4
        lua=LuaRuntime()
        lua.execute('''
            V={own={[7]=true}}
            function trace() end
            function forget() end
            function ack(sid,op,target)
                assert(sid==7 and op==11 and target==0)
                resets=resets+1
            end
            function V2Budget(p,lines,split,drop)
                if blocked then drop(7,operation) end
            end
            function test(h,k,veto)
                side,operation,blocked,resets=h,k,veto,0
        '''+src[start:stop]+'''
                return resets
            end
            assert(test("german","SNARE",true)==1)
            assert(test("german","SNARE",false)==0)
            assert(test("soviet","SNARE",true)==0)
            assert(test("german","ABIL",true)==0)
            assert(test("german","REINF",true)==0)
        ''')


class Storage(unittest.TestCase):
    def test_reject_unowned_paths(self):
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            with self.assertRaisesRegex(ValueError,'unsafe private'):
                storage.remove_pool(Path(tmp))
            self.assertTrue(Path(tmp).is_dir())

    def test_worker_and_round_cleanup_on_error(self):
        import _winapi
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            keep=Path(tmp)/'protected'
            keep.touch()
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                with storage.scratch() as root:
                    out=root/'eg00_base_0'
                    out.mkdir()
                    job=storage.make_job(out)
                    (out/'game.traj').touch()
                    for folder in (job,job/'stage_34/engine/CoH2'):
                        folder.mkdir(exist_ok=True,parents=True)
                        _winapi.CreateJunction(tmp,str(folder/'Archives'))
                    raise RuntimeError('interrupted')
            self.assertTrue(keep.exists())
            self.assertFalse(root.exists() or job.exists())

    def test_forged_receipt_cannot_reclaim_another_worker(self):
        with storage.scratch() as work:
            a,b=work/'eg00_base_0',work/'eg01_base_0'
            a.mkdir()
            b.mkdir()
            job=storage.make_job(b)
            save(a/'scratch.json',dict(job=str(job)))
            try:
                with self.assertRaisesRegex(ValueError,'unsafe private'):
                    storage.clean_orphan(a)
                self.assertTrue(job.is_dir())
            finally:
                (a/'scratch.json').unlink()
        self.assertFalse(job.exists())


if __name__=='__main__':
    unittest.main()
