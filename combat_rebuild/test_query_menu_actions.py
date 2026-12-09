"""Query disclosure is independent of whether an option can be selected."""
import copy,unittest
import numpy as np
import torch
from . import test_contract as fixtures
from .test_query_input import fixture
from .query_input_v2 import QuerySession,Request
from .query_curriculum_v4 import trajectory
from .policy_query_v3 import EncoderContract,CombatPolicy,argument_mask
from .policy import actor_mask
from .learning_query_v2 import loss

class MenuActions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.FullActionContract.setUpClass();torch.set_num_threads(2)
    def setup_inputs(self):
        q=QuerySession(fixtures.FullActionContract.cat);q.advance(fixture(),episode='qa')
        c=EncoderContract(q.catalogue);terrain={'features':np.zeros((2,24),dtype=np.float32)}
        return q,c,terrain
    def test_menu_enables_skill_without_encyclopedia(self):
        q,c,t=self.setup_inputs();o=q.observation();c.fit_facts(o['facts']);x=c.encode(o,t)
        self.assertFalse(bool(actor_mask(x,48)[0]))
        q.answer(Request('skills','squad:50001'));o=q.observation();c.fit_facts(o['facts']);x=c.encode(o,t)
        self.assertFalse(o['queried_public']);self.assertTrue(bool(actor_mask(x,48)[0]))
        self.assertTrue(bool(argument_mask(c,x,48,0)[c.symbol_index['abilities:294']]))
        self.assertGreater(int(argument_mask(c,x,48,0).sum()),1)
    def test_unrequested_rules_not_encoded(self):
        q,c,t=self.setup_inputs();q.answer(Request('skills','squad:50001'));o=q.observation();c.fit_facts(o['facts'])
        m=CombatPolicy(c,32);px=c.public_tensors(observation=o)
        self.assertEqual(int(px['revealed'].sum()),0)
        self.assertTrue(torch.equal(m.public(px),m.option_name.weight))
    def test_argument_choice_receives_gradient_without_prefilled_answer(self):
        q,c,t=self.setup_inputs();q.answer(Request('skills','squad:50001'));o=q.observation();c.fit_facts(o['facts'])
        x=c.encode(o,t);px=c.public_tensors(observation=o);m=CombatPolicy(c,32)
        d=dict(opcode=48,actor_id=50001,argument_symbol='abilities:294',target_kind='position',position=[1.,0.,2.],queued=False)
        _,terms=loss(m,x,px,d);terms['argument'].backward()
        self.assertGreater(float(m.argument_query.weight.grad.norm()),0.)
        self.assertGreater(float(m.option_name.weight.grad.norm()),0.)
    def test_curriculum_does_not_reveal_demonstrated_argument(self):
        q,c,t=self.setup_inputs();row=dict(game='qa',index=2,ordinal=3,
            decision=dict(opcode=48,actor_id=50001,argument_symbol='abilities:294'))
        other=copy.deepcopy(row);other['decision']['argument_symbol']='abilities:291';other['ordinal']=999
        self.assertEqual(trajectory(row,q.frame,q.catalogue),trajectory(other,q.frame,q.catalogue))

if __name__=='__main__':unittest.main()
