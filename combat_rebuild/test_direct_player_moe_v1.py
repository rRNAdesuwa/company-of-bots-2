"""Engineering boundaries only; these tests make no RTS ability claim."""
import copy
import unittest
import numpy as np
import torch
from . import test_contract as fixtures
from .test_query_input import fixture
from .direct_player_moe_v1 import CombatPolicy, EncoderContract, player_view
from .sparse_experts_v1 import MoEConfig, clear_routing_losses, routing_loss
from .learning_supervision_v5 import loss


class DirectPlayerMoE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.FullActionContract.setUpClass()
        torch.set_num_threads(2)

    def source(self):
        frame = fixture()
        frame['schema'] = 'compact_admitted_facts_v1'
        frame.setdefault('observer_row_sha256', 'fixture-only')
        frame.setdefault('input_complete', False)
        return frame

    def test_information_not_silently_dropped_or_filled(self):
        frame = self.source(); original = copy.deepcopy(frame)
        view = player_view(frame, fixtures.FullActionContract.cat)
        self.assertEqual(frame, original)
        self.assertEqual(len(view['facts']), len(frame['facts']))
        self.assertEqual(view['input_complete'], frame['input_complete'])
        for a, b in zip(frame['facts'], view['facts']):
            self.assertEqual(a['value'], b['value'])
            self.assertEqual(a['knowledge'], b['knowledge'])

    def test_all_heads_trainable_without_query_or_se_modules(self):
        source = self.source()
        second = copy.deepcopy(source['bindings']['candidates'][0])
        second.update(subject='squad:50002', runtime_id=50002, position=[30., 40.])
        source['bindings']['candidates'].append(second)
        source['bindings']['static_blueprints']['squad:50002'] = copy.deepcopy(
            source['bindings']['static_blueprints'].get('squad:50001', {}))
        view = player_view(source, fixtures.FullActionContract.cat)
        contract = EncoderContract(fixtures.FullActionContract.cat)
        contract.fit_facts(view['facts'])
        model = CombatPolicy(contract, 32, MoEConfig(experts=4, top_k=2, hidden=64, layers=1))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertFalse(any(n.startswith(('query_', 'content_se', 'information')) for n, _ in model.named_parameters()))
        terrain = dict(features=np.zeros((2, 24), dtype=np.float32))
        x = contract.encode(view, terrain); px = contract.public_tensors()
        decision = dict(opcode=48, actor_id=50001, argument_symbol='abilities:294',
                        target_kind='position', position=[1., 0., 2.], queued=False)
        clear_routing_losses(model)
        task, _ = loss(model, x, px, decision)
        (task + routing_loss(model)).backward()
        for module in (model.actor_query, model.opcode, model.argument_query,
                       model.option_name, model.ground, model.context.layers[0].moe.router):
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in module.parameters()))

    def test_rejects_basic_query_observation_as_complete_source(self):
        frame = self.source(); frame['schema'] = 'player_basic_view_explicit_queries_v1'
        with self.assertRaises(ValueError):
            player_view(frame, fixtures.FullActionContract.cat)


if __name__ == '__main__':
    unittest.main()
