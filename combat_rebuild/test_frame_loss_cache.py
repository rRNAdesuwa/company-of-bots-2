import copy
import unittest
import torch
from unittest.mock import patch
from .test_information_selector import SeparateInformation
from .policy_information_v1 import encode_inputs
from .learning_query_v2 import loss
from .frame_loss_cache import FrameLossCache


class DifferentiableFrameCache(unittest.TestCase):
    def test_all_parameter_gradients_match_repeated_encodes(self):
        SeparateInformation.setUpClass()
        helper = SeparateInformation()
        _, obs, contract, selector, model, terrain = helper.setup_models()
        other_selector, other_model = copy.deepcopy(selector), copy.deepcopy(model)
        x, px = encode_inputs(contract, selector, obs, terrain)
        ox, opx = encode_inputs(other_model.contract, other_selector, obs, terrain)
        decisions = [dict(opcode=48, actor_id=50001, argument_symbol="abilities:294",
                          target_kind="position", position=[v, 0., 2.], queued=False) for v in (1., 7.)]
        expected = sum(loss(model, x, px, d)[0] for d in decisions) / 2
        expected.backward()
        with patch.object(other_model, "encode", wraps=other_model.encode) as encoded:
            cache = FrameLossCache(other_model, ox, opx)
            actual = sum(cache.loss(d)[0] for d in decisions) / 2
            self.assertEqual(encoded.call_count, 1)
        actual.backward()
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))
        for first, second in ((model, other_model), (selector, other_selector)):
            for (name, p), (name2, q) in zip(first.named_parameters(), second.named_parameters()):
                self.assertEqual(name, name2)
                self.assertEqual(p.grad is None, q.grad is None, name)
                if p.grad is not None:
                    self.assertTrue(torch.allclose(p.grad, q.grad, atol=2e-5, rtol=2e-5), name)
        with self.assertRaises(AssertionError):
            cache.encode(dict(ox))


if __name__ == "__main__":
    unittest.main()
