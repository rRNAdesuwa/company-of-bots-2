import unittest
import torch
from .alignment import REQUIRED_DOMAINS
from .role_strategy_moe_v1 import RoleContext,RoleStrategyConfig,StrategicMemory,MemorySession
from .sparse_experts_v1 import routing_loss


class Checks(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(52)

    def test_unit_permutation_equivariance_and_real_sparse_gradients(self):
        m=RoleContext(8,RoleStrategyConfig(unit_experts=4,global_experts=4,hidden=16,shared_hidden=8)).eval()
        prefix=1+len(REQUIRED_DOMAINS);x=torch.randn(1,prefix+7,8);permutation=torch.randperm(7)
        a=m(x);b=m(torch.cat((x[:,:prefix],x[:,prefix:][:,permutation]),dim=1))
        torch.testing.assert_close(a[:,:prefix],b[:,:prefix],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(a[:,prefix:][:,permutation],b[:,prefix:],rtol=1e-5,atol=1e-6)
        m.train();out=m(x);(out.square().mean()+routing_loss(m)).backward()
        self.assertTrue(all(p.requires_grad for p in m.parameters()))
        self.assertEqual(int(m.layers[0].unit_experts.last_counts.sum()),14)
        self.assertGreater(float(m.layers[0].unit_experts.router.weight.grad.abs().sum()),0.)

    def test_causal_memory_uses_history_and_has_no_implicit_state(self):
        m=StrategicMemory(8);g=torch.randn(8);u=torch.randn(5,8)
        a,_,state=m(g,u);b,_,_=m(g,u,state,1.)
        self.assertFalse(torch.allclose(a,b))
        c,_,_=m(g,u);torch.testing.assert_close(a,c,atol=0,rtol=0)
        b.sum().backward();self.assertIsNotNone(m.cell.weight_hh.grad)
        with self.assertRaises(ValueError):m(g,u,state,-1.)

    def test_episode_reset_and_chronology(self):
        m=MemorySession();a,delta=m.before('first',10,1.);self.assertIsNone(a)
        m.commit(10,torch.ones(8),1.);state,delta=m.before('first',11,2.)
        self.assertEqual(delta,1.);self.assertTrue(torch.equal(state,torch.ones(8)))
        with self.assertRaises(ValueError):m.before('first',10,1.)
        state,delta=m.before('second',0,0.);self.assertIsNone(state);self.assertIsNone(delta)

if __name__=='__main__':unittest.main()
