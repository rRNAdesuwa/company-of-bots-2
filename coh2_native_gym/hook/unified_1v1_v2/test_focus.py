"""Focused schedules, isolated updates, archive range and actual repair code."""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run
import continuation
from policy import HOSTS, BUILD, ROOT, PPO, sha
from episodes import load
from schedule import OLD, train_plan, paired_plan, select
from u_reader import HEADER
from test_unified import BASIC, LuaRuntime, bridge, local

SOURCE=ROOT/'checkpoints_unified_1v1_v2/archive_20261221_r118/german/round_0079/german.bin'


def plan(*args):
    stream=StringIO()
    with redirect_stdout(stream):
        run.main(['--plan',*map(str,args)])
    return json.loads(stream.getvalue())


class Focus(unittest.TestCase):
    def test_plan_and_crossover(self):
        for h,expected in [('german',{'soviet':16,'aef':2,'british':2}),
                           ('soviet',{'german':14,'west_german':6})]:
            data=plan('--only-faction',h)
            side=data['continuation']
            self.assertEqual(side['backbone_anchor_kl'],.01)
            self.assertEqual(side['versions'],{h:'initial'})
            self.assertEqual(len(data['evaluation']),16)
            self.assertEqual(data['evaluation'],[[d,r] for d,r in paired_plan(42) if d['host']==h])
            for n in range(1,17):
                g=train_plan(42,n,only_faction=h)
                self.assertEqual({d['host'] for d in g},{h})
                self.assertEqual(len(set(d['digest'] for d in g)),20)
                self.assertEqual(Counter(d['slots'][1]['race'] for d in g),expected)
                maps=Counter(d['map_id'] for d in g if d['slots'][1]['race']==next(iter(expected)))
                self.assertEqual(set(maps),set(OLD))
                if h=='german':
                    self.assertEqual(set(maps.values()),{2})
        west=plan('--only-faction','german','--eval-west','--german-soviet-games',18)
        self.assertEqual(Counter(d['slots'][1]['race'] for d,_ in west['evaluation']),
                         dict(soviet=16,aef=2,british=2))
        self.assertEqual(len(plan()['evaluation']),32)
        self.assertEqual(plan()['train'],train_plan(42,1,7))

    def test_invalid(self):
        for args in (['--only-faction','german','--resume-soviet','x'],
                     ['--only-faction','soviet','--german-soviet-games',16],
                     ['--german-soviet-games',16],['--only-faction','german','--german-soviet-games',19],
                     ['--eval-west'],['--max-rounds',0],
                     *[['--backbone-anchor-kl',x] for x in (0,'nan','inf',-1)]):
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                plan(*args)
        for k in ('0','nan','-1','1junk'):
            out=subprocess.run([PPO,'--backbone-anchor-kl',k],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertIn(b'invalid backbone anchor KL',out.stderr)
        with self.assertRaises(ValueError):
            continuation.completed_round('50..118 (68 rounds, 1379 train + 32 eval)')

    def test_scored_selection_and_separate_west_report(self):
        # 12/16 + 0/4 beats 7/16 + 4/4 at 80/20, loses at 70/30.
        history=[]
        for version,s,w in [('resume',16,4),('round_0119',12,0),('round_0120',7,4)]:
            rows=[dict(host='german',version=version,opponent='soviet' if i<16 else 'aef',
                       win=i<s if i<16 else i-16<w,delta=1) for i in range(20)]
            history.append(dict(accepted=True,games=rows))
        self.assertEqual(select(history,'german',.8),'round_0119')
        self.assertEqual(select(history,'german'),'round_0120')
        def series(folder,work,jobs,purpose,deadline):
            self.assertEqual(len(jobs),20)
            for desc,role,version,file in jobs:
                self.assertEqual(version,'resume' if role=='base' else 'round_0119')
            return [dict(host='german',key=d['episode_id']+'_'+role,role=role,version=v,
                         opponent=d['slots'][1]['race'],map=d['map_id'],digest=d['digest'],
                         bridge='same',win=role=='candidate',delta=1,explore=False)
                    for d,role,v,p in jobs]
        with tempfile.TemporaryDirectory(dir=BUILD) as td, \
             patch.object(run,'policy',lambda r,v,h:r/v/(h+'.bin')), \
             patch('schedule.summary',lambda rows:dict(n=len(rows))), \
             patch.object(run.Pool,'series',side_effect=series):
            report=run.evaluate(Path(td),history,run.Pool(1,'offline'),42,0,{'german':'resume'},
                                eval_west=True,primary_weight=.8)
            self.assertTrue(report['complete'])
            self.assertNotIn('soviet',report)
            self.assertEqual(report['german']['win_delta'],8)
            self.assertEqual(report['german']['candidate']['n'],8)
            self.assertEqual({k:len(v['pairs']) for k,v in report['west'].items()},dict(aef=1,british=1))

    def test_two_round_limit_and_latest(self):
        spec=plan('--only-faction','german','--max-rounds',2,'--eval-latest',
                  '--backbone-anchor-kl',.04)['continuation']
        def fake_series(folder,work,jobs,purpose,deadline):
            self.assertEqual({r['host'] for r,*_ in jobs},{'german'})
            return [dict(host=r['host'],key=r['episode_id']+'_'+role,role=role,version=v,
                         opponent=r['slots'][1]['race'],map=r['map_id'],digest=r['digest'],
                         bridge='same',win=True,delta=1,explore=purpose=='train',fairness={})
                    for r,role,v,p in jobs]
        def update(parent,anchor,dest,rows,work,**kw):
            self.assertEqual(len(rows),20)
            self.assertEqual(kw['backbone_anchor_kl'],.04)
            self.assertEqual(parent.name,'german.bin')
            self.assertEqual(anchor.parent.name,'initial')
            return dict(epochs=3)
        def stats(rows):
            return dict(n=len(rows),wins=len(rows),mean_dvp=1)
        with tempfile.TemporaryDirectory(dir=BUILD) as td, \
             patch.object(run,'policy',lambda r,v,h:r/v/(h+'.bin')), \
             patch.object(run,'optimize',side_effect=update) as calls, \
             patch.object(run,'summary',stats),patch('schedule.summary',stats), \
             patch.object(run,'free_space'),patch.object(run,'verify',return_value=({},None)), \
             patch('safety.no_games',return_value={}), \
             patch.object(run.Pool,'series',side_effect=fake_series),redirect_stdout(StringIO()):
            root=Path(td)
            self.assertEqual(run.overnight(root,run.Pool(1,'offline'),42,1e12,spec),0)
            self.assertEqual(calls.call_count,2)
            summary=load(root/'summary.json')
            self.assertEqual(summary['rounds'],2)
            self.assertEqual(summary['evaluation']['selected'],{'german':'round_0002'})
            self.assertEqual(len(summary['evaluation']['games']),16)
            self.assertNotIn('soviet',summary['training'])
            self.assertEqual(list(root.rglob('soviet.*')),[])

    @unittest.skipUnless(SOURCE.exists(),'archived German parent unavailable')
    def test_r118_native(self):
        spec=plan('--only-faction','german','--resume-german',SOURCE,'--backbone-anchor-kl',.04)['continuation']
        self.assertEqual(spec['first_round'],119)
        meta=spec['parents']['german']
        self.assertEqual((meta['step'],meta['gen']),(130,1689))
        with tempfile.TemporaryDirectory(dir=BUILD) as td:
            root=Path(td)
            run.initialize(root/'initial',spec['versions'])
            continuation.stage(root,spec)
            parent=run.policy(root,'resume','german')
            self.assertEqual(sha(parent),sha(SOURCE))
            for limit in (.01,.04):
                dest=root/str(limit)
                dest.mkdir()
                rows=[]
                for sign in (1,-1):
                    key='mock'+str(sign)
                    file=root/(key+'.traj')
                    win=int(sign>0)
                    ret=sign*3.9
                    head=HEADER.pack(0x32544a55,1,3,sign,500*win,500*(1-win),4.,
                        1,*([0]*12),0.,0.,0.,0,0,1,meta['gen'],.65,.5,.6,.35,ret)
                    macro=bytearray(660)
                    struct.pack_into('<ffi',macro,116*4,1.5,3.,1)
                    struct.pack_into('<f',macro,656,ret)
                    file.write_bytes(head+macro+struct.pack('<4i',0x32544a55,1,1,0))
                    rows.append(dict(host='german',key=key,digest=key,role='train',explore=True,
                                     sha=meta['sha'],traj_sha=sha(file)))
                rep=run.optimize(parent,run.policy(root,'initial','german'),dest,rows,root,quick=True,
                                 backbone_anchor_kl=limit)
                self.assertEqual(rep['backbone_anchor_kl'],limit)
                self.assertEqual(rep['gen'],1690)
                self.assertEqual(continuation.check_adam(dest/'german.opt','german',1690),131)
            self.assertEqual(list(root.rglob('*.traj')),[])
            self.assertEqual(list(root.rglob('soviet.*')),[])

    def test_german_debit_boundary(self):
        src=bridge()
        LuaRuntime().execute(BASIC+local('ledger')+"""
        CMown=q
        World_OwnsSquad=no
        function Squad_GetPlayerOwner() return q end
        function Squad_Count() return 1 end
        Squad_HasVehicle=yes CMgate=yes Squad_EntityAt=same Entity_GetGameID=same
        Squad_GetGameID=same BP_GetAbilityBlueprint=same Entity_HasAbility=yes
        function Entity_GetHealth() return 70 end
        function Entity_GetHealthMax() return 100 end
        Squad_IsMoving=no Squad_IsUnderAttack=no Squad_IsAttacking=no Squad_IsUpgradingAny=no
        Squad_IsDoingAbility=no Squad_CanCastAbilityOnPosition=yes Squad_GetPosition=same
        SGroup_CreateIfNotFound=yes SGroup_Clear=no SGroup_Add=no
        function Command_SquadAbility(x,g,bp) x[2]=x[2]-35 end
        """+src[src.index('local paidRepair'):src.index('local prices')]+
        src[src.index('function V2Authorize'):src.index('function V2Start')]+"""
        V2Ticket={k=17,sid=43}
        assert(CMrepair(q,43))
        V2Ticket={k=17,sid=43}
        now=60
        assert(not CMrepair(q,43,nil,true) and not CMrepair(q,43) and q[2]==165)
        assert(CMrepair(q,44,nil,true))
        now=60.125
        assert(CMrepair(q,43,nil,true))
        now=61.5
        assert(CMrepair(q,43) and q[2]==130)
        now=123
        V2Ticket={k=17,sid=43}
        Command_SquadAbility=no
        assert(not pcall(CMrepair,q,43))
        """)
