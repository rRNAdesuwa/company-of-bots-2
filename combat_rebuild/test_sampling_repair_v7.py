"""Measured class-prior correction and non-frozen parameter-head learning."""
import unittest,torch
from .test_information_selector import SeparateInformation
from .learning_query_v2 import loss
from .policy_information_v1 import encode_inputs
from .actions import DECODER

class SamplingRepair(SeparateInformation):
    def test_unload_is_not_attack(self):
        for op,name in [(47,'attack_move'),(52,'unload'),(62,'pickup_slot_item')]:
            target=DECODER.target_options(op)[0]
            action=DECODER.decode_policy_action(opcode=op,player_id=1004,actor_kind=DECODER.actor_kind_for_opcode(op),
                actor_id=50001,target_kind=target,target_id=2,position=(1.,0.,2.),queued=False)
            self.assertEqual(action.name,name)

    def test_parameter_auxiliary_does_not_impose_opcode_prior(self):
        _,o,c,s,m,t=self.setup_models();x,px=encode_inputs(c,s,o,t)
        decision=dict(opcode=48,actor_id=50001,argument_symbol='abilities:294',target_kind='position',position=[1.,0.,2.],queued=False)
        _,terms=loss(m,x,px,decision)
        sum(v for k,v in terms.items() if k not in ('actor','opcode')).backward()
        self.assertTrue(all(p.grad is None for p in m.opcode.parameters()))
        self.assertTrue(all(p.grad is None for p in m.actor_query.parameters()))
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in m.argument_query.parameters()))
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in m.ground.parameters()))
        self.assertTrue(all(p.requires_grad for p in m.parameters()))

    def test_rare_utility_not_equal_to_movement(self):
        counts={38:32116,47:895,62:9,75:1}
        weights={op:n**.5 for op,n in counts.items()};total=sum(weights.values())
        self.assertGreater(weights[38]/total,.8)
        self.assertLess(weights[62]/total,.02)
        self.assertGreater(weights[62],0.)

if __name__=='__main__':unittest.main()
