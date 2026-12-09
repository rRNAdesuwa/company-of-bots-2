import unittest
import torch
from .grouped_sparse_experts_v1 import GroupedExperts
from .sparse_experts_v1 import MoEConfig,routing_loss


class Checks(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(17)

    def test_reference_backward_and_padding(self):
        for n in (1,7,53):
            m=GroupedExperts(8,MoEConfig(experts=16,top_k=2,hidden=13))
            x=torch.randn(n,8);actual=m(x);p=m.router(x).softmax(-1);v,ids=p.topk(2,-1);v=v/v.sum(-1,keepdim=True)
            expected=torch.stack([sum((torch.nn.functional.gelu(x[i]@m.up[ids[i,j]]+m.up_bias[ids[i,j],0])@m.down[ids[i,j]]+m.down_bias[ids[i,j],0])*v[i,j] for j in range(2)) for i in range(n)])
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
            (actual.square().mean()+routing_loss(m)).backward()
            self.assertLess(m.last_padded_assignments,2*n*2+1)
            self.assertGreater(float(m.router.weight.grad.abs().sum()),0.)
            for expert in range(16):
                if expert not in ids.flatten().tolist():self.assertEqual(float(m.up.grad[expert].abs().sum()),0.)

if __name__=='__main__':unittest.main()
