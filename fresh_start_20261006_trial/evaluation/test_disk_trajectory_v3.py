import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
import numpy as np

T=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(T.parent),str(T/'learner/reward_tech_v5')]
from fresh_start_20261006_trial.evaluation.disk_trajectory_store_v1 import Store,EventTail,specs
from fresh_start_20261006_trial.evaluation.native_match_reward_observation_v8 import Trajectory
from disk_arrays import DiskArray,Writer,read_npz,cache
from train_round_tech import gae


class StoreTests(unittest.TestCase):
    def row(self):
        result={k:np.zeros(s or (),dtype=d) for k,d,s in specs(np)}
        result.update(opcode_index=0,actor=0,old_log_probability=-1.,value=.25)
        return result
    def test_full_episode_crosses_old_decision_limit_and_terminal_only_last(self):
        with tempfile.TemporaryDirectory() as root:
            store=Store(root,np); row=self.row(); n=16385
            for i in range(n):
                row['features'][0,0]=i
                store.add(row,dict(index=i,outcome='recorded'))
                store.credit((i%7)/10.,1.)
            store.outcome(0,'ack',{'sequence':7}); store.credit(1.,0.)
            path=Path(root)/'trajectory.npz'; contract=store.write_npz(path,True,lambda:None)
            scratch=Path(root)/'shards'; scratch.mkdir()
            arrays=read_npz(path,scratch,{k:(tuple(v['shape']),v['dtype']) for k,v in contract.items()},lambda:None)
            self.assertEqual(len(arrays['actor']),n)
            self.assertEqual(float(arrays['features'][-1][0,0]),16384.)
            self.assertEqual(float(arrays['features'][128][0,0]),128.)
            term=arrays['terminated'][:]; self.assertEqual(int(term.sum()),1); self.assertTrue(term[-1])
            self.assertAlmostEqual(float(arrays['reward'][-1]),(16384%7)/10.+1.,places=6)
            self.assertEqual(len(store.outcome_tail()),1024)
            self.assertEqual(json.loads(store.db.execute('SELECT outcome FROM decisions WHERE id=0').fetchone()[0])['sequence'],7)
            self.assertLess(path.stat().st_size,512*2**20); store.close(); [a.close() for a in arrays.values()]
    def test_nonqualified_archive_has_no_terminal(self):
        with tempfile.TemporaryDirectory() as root:
            s=Store(root,np);s.add(self.row(),dict(index=0));p=Path(root)/'trajectory.npz';s.write_npz(p,False,lambda:None);s.close()
            with np.load(p,allow_pickle=False) as z:self.assertFalse(z['terminated'].any())
    def test_event_count_crosses_old_limit_with_explicit_unknown_and_complete_journal(self):
        with tempfile.TemporaryDirectory() as root:
            tail=EventTail(Path(root)/'events.jsonl',limit=1024)
            for i in range(65537):tail.append(dict(index=i,reward=0.))
            proof=tail.finish();self.assertEqual(proof['total_events'],65537)
            self.assertGreater(proof['omitted_from_canonical_json'],0)
            self.assertEqual(proof['earlier_event_coverage'],'UNKNOWN')
            with Path(proof['path']).open('rb') as stream:self.assertEqual(sum(1 for _ in stream),65537)
    def test_actor_binding_failure_before_storage(self):
        with tempfile.TemporaryDirectory() as root:
            t=Trajectory(root,token='x',roles={'model_player_id':1},source_hashes={})
            with self.assertRaises(ValueError):t.add({'rl_decision':{'action':{'actor':-1,'opcode_index':0}}},{},{})
            self.assertEqual(len(t.rows),0);t.rows.close();t.events.finish()
    def test_bounded_archive_header_rejects_wrong_shape(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'x.npz';np.savez(p,a=np.zeros((2,3),np.float32))
            with self.assertRaises(ValueError):read_npz(p,Path(root),{'a':((2,4),'float32')},lambda:None)
    def test_archive_rejects_duplicate_member(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'x.npz'
            with zipfile.ZipFile(p,'w') as z:z.writestr('a.npy',b'x');z.writestr('a.npy',b'x')
            with self.assertRaises(ValueError):read_npz(p,Path(root),{'a':((2,),'float32')},lambda:None)


class ArrayTests(unittest.TestCase):
    def test_random_duplicates_negative_and_cross_shard_gather_exact(self):
        with tempfile.TemporaryDirectory() as root:
            a=np.arange(259*3,dtype=np.float32).reshape(259,3);w=Writer(root,'a',(3,),np.float32)
            for i in range(0,len(a),128):w.append(a[i:i+128])
            d=w.finish();rows=np.array([128,0,258,128,-1,127,1])
            np.testing.assert_array_equal(d[rows],a[rows]);np.testing.assert_array_equal(d[4:257:7],a[4:257:7])
            np.testing.assert_array_equal(DiskArray.concat([d,d])[np.array([259,258,260])],np.concatenate([a,a])[[259,258,260]])
            with self.assertRaises(IndexError):d[259]
            d.close()
    def test_gae_same_across_storage_boundaries_and_different_episodes(self):
        r=np.linspace(-.2,.2,259,dtype=np.float32);v=np.linspace(.4,-.2,259,dtype=np.float32);dt=np.ones(259,np.float32);term=np.zeros(259,bool);term[-1]=True
        full=gae(r,v,dt,term,np)
        # Explicit independent backward recurrence; no artificial terminal at128.
        expected=np.empty(259,np.float64);carry=0.
        for i in range(258,-1,-1):
            c=0. if i==258 else 1.;delta=float(r[i])+.9995*c*(float(v[i+1]) if i<258 else 0.)-float(v[i]);carry=delta+.9995*.995*c*carry;expected[i]=carry
        np.testing.assert_array_equal(full[0],expected)
        term[127]=True
        with self.assertRaises(ValueError):gae(r,v,dt,term,np)


class CacheTests(unittest.TestCase):
    def test_exact_cpu_cache_and_cuda_recomputation_with_unchanged_eight_fifty_scope(self):
        import torch
        from encoded_tech import CachedFeatureRewardPolicy
        torch.set_num_threads(1);model=CachedFeatureRewardPolicy(tokens=4,width=12,depth=1,heads=3,blueprint_buckets=32).eval()
        n=129
        arrays=dict(features=np.zeros((n,4,24),np.float32),blueprints=np.zeros((n,4),np.int64),present=np.ones((n,4),bool),actor_types=np.tile(np.array([1,2,2,2],np.int64),(n,1)),scalar=np.zeros((n,16),np.float32),construction_actor=np.tile(np.array([False,True,False,False]),(n,1)),reserved_actor=np.zeros((n,4),bool),retreat_actor=np.ones((n,4),bool),opcode_index=np.ones(n,np.int64),actor=np.ones(n,np.int64))
        arrays['old_log_probability']=np.empty(n,np.float32);arrays['value']=np.empty(n,np.float32)
        with torch.inference_mode():
            for i in range(n):
                b={k:torch.as_tensor(v[i:i+1]) for k,v in arrays.items() if k not in ('old_log_probability','value')}
                action={k:b[k] for k in ('opcode_index','actor','construction_actor','reserved_actor','retreat_actor')}
                cx,ck=model.encode(b);o=model.evaluate_encoded(cx,ck,b['present'],b['actor_types'],action)
                arrays['old_log_probability'][i]=float(o['log_probability'][0]);arrays['value'][i]=float(o['value'][0])
        sp=importlib.util.spec_from_file_location('old_cache',T/'learner/reward_tech_v4/cache_tech.py');old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
        cx0,ck0,p0=old.canonical_cache(arrays,model,np,torch,lambda:None,lambda r:None)
        with tempfile.TemporaryDirectory() as root:
            cx,ck,p=cache(arrays,model,torch,lambda:None,lambda r:None,root)
            self.assertEqual(p['context_candidates_sha256'],p0['context_candidates_sha256'])
            np.testing.assert_array_equal(cx[:],cx0);np.testing.assert_array_equal(ck[:],ck0)
            self.assertTrue(torch.cuda.is_available(),'actual CUDA required for probability test')
            gpu=CachedFeatureRewardPolicy(**model.config).eval().to('cuda');gpu.load_state_dict(model.state_dict())
            rows=np.array([128,0,128,127])
            action={k:torch.as_tensor(arrays[k][rows],device='cuda') for k in ('opcode_index','actor','construction_actor','reserved_actor','retreat_actor')}
            o=gpu.evaluate_encoded(torch.as_tensor(cx[rows],device='cuda'),torch.as_tensor(ck[rows],device='cuda'),torch.as_tensor(arrays['present'][rows],device='cuda'),torch.as_tensor(arrays['actor_types'][rows],device='cuda'),action)
            self.assertLess(float((o['log_probability']-torch.as_tensor(arrays['old_log_probability'][rows],device='cuda')).abs().max()),.005)
            train=[k for k,p in gpu.named_parameters() if p.requires_grad]
            self.assertEqual(len(train),8)
            self.assertTrue(all(p.grad is None for p in gpu.parameters() if not p.requires_grad))
            cx.close();ck.close();arrays['old_log_probability'][0]+=1.
            with tempfile.TemporaryDirectory() as bad:
                with self.assertRaises(ValueError):cache(arrays,model,torch,lambda:None,lambda r:None,bad)


if __name__=='__main__':unittest.main(verbosity=2)
