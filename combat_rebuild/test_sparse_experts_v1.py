import io
import unittest
import torch
from .sparse_experts_v1 import SparseExperts,ObservationExperts,SparseContext,MoEConfig,routing_loss,clear_routing_losses


class Checks(unittest.TestCase):
    def setUp(self):torch.manual_seed(4);torch.set_num_threads(2)

    def test_sparse_output_matches_reference_and_routes_exactly_k(self):
        m=SparseExperts(8,MoEConfig(experts=4,top_k=2,hidden=12)).eval();x=torch.randn(11,8)
        actual=m(x);p=m.router(x).softmax(-1);values,ids=p.topk(2,dim=-1);values=values/values.sum(-1,keepdim=True)
        expected=torch.stack([sum(m.experts[int(ids[i,k])](x[i])*values[i,k] for k in range(2)) for i in range(len(x))])
        torch.testing.assert_close(actual,expected)
        self.assertEqual(int(m.last_counts.sum()),22)

    def test_unselected_experts_not_executed_and_receive_no_gradient(self):
        m=SparseExperts(8,MoEConfig(experts=8,top_k=2,hidden=12));calls=[]
        for i,e in enumerate(m.experts):e.register_forward_hook(lambda _,a,b,i=i:calls.append(i))
        y=m(torch.randn(1,8));(y.square().mean()+routing_loss(m)).backward()
        self.assertEqual(len(calls),2);self.assertGreater(float(m.router.weight.grad.abs().sum()),0)
        for i,e in enumerate(m.experts):
            self.assertEqual(any(p.grad is not None for p in e.parameters()),i in calls)
        clear_routing_losses(m);self.assertFalse(m.pending_losses)

    def test_checkpoint_reload_exact_and_all_parameters_trainable(self):
        config=MoEConfig(experts=4,top_k=2,hidden=16)
        m=SparseContext(8,config).eval();x=torch.randn(1,19,8);a=m(x)
        buffer=io.BytesIO();torch.save(m.state_dict(),buffer);buffer.seek(0)
        n=SparseContext(8,config).eval();n.load_state_dict(torch.load(buffer,weights_only=True))
        torch.testing.assert_close(a,n(x),rtol=0,atol=0)
        self.assertTrue(all(p.requires_grad for p in m.parameters()))

    def test_empty_tokens_and_invalid_geometry(self):
        m=SparseExperts(8,MoEConfig());self.assertEqual(m(torch.empty(0,8)).shape,(0,8))
        with self.assertRaises(ValueError):SparseExperts(8,MoEConfig(experts=2,top_k=3))

    def test_observation_dispatch_matches_reference_and_sparse_gradients(self):
        m=ObservationExperts(8,MoEConfig(experts=8,top_k=2,hidden=12));x=torch.randn(1,11,8)
        actual=m(x);p=m.router(x.mean(1)).softmax(-1);v,ids=p.topk(2,-1);v=v/v.sum(-1,keepdim=True)
        expected=sum((torch.nn.functional.gelu(x@m.up[int(ids[0,j])]+m.up_bias[int(ids[0,j])])@m.down[int(ids[0,j])]+m.down_bias[int(ids[0,j])])*v[0,j] for j in range(2))
        torch.testing.assert_close(actual,expected)
        (actual.square().mean()+routing_loss(m)).backward()
        self.assertGreater(float(m.router.weight.grad.abs().sum()),0)
        for i in range(8):self.assertEqual(bool(m.up.grad[i].abs().sum()),i in ids[0].tolist())
        self.assertEqual(int(m.last_counts.sum()),2)

if __name__=='__main__':unittest.main()
