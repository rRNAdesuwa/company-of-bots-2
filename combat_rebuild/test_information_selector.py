"""Disclosure, independent optimization and information-gate boundaries."""
import copy,unittest
import numpy as np
import torch
from . import test_contract as fixtures
from .test_query_input import fixture
from .query_input_v2 import QuerySession,Request
from .information_selector_v1 import InformationSelector,relevant_requests
from .policy_information_v1 import EncoderContract,CombatPolicy,encode_inputs,verify_parameter_separation,basic_observation
from .learning_query_v2 import loss

class SeparateInformation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.FullActionContract.setUpClass();torch.set_num_threads(2)
    def setup_models(self):
        q=QuerySession(fixtures.FullActionContract.cat);q.advance(fixture(),episode='qa')
        q.answer(Request('skills','squad:50001'));o=q.observation();c=EncoderContract(q.catalogue);c.fit_facts(o['facts'])
        selector=InformationSelector(c.symbols,sorted(c.catalogue.data['entries']),content_width=32)
        combat=CombatPolicy(c,32);t={'features':np.zeros((2,24),dtype=np.float32)}
        return q,o,c,selector,combat,t
    def test_no_shared_parameters_and_no_frozen_action_heads(self):
        _,_,_,selector,combat,_=self.setup_models()
        self.assertTrue(verify_parameter_separation(selector,combat))
        self.assertFalse(hasattr(combat,'query_gate'))
    def test_query_gradient_does_not_train_combat(self):
        q,_,_,selector,combat,_=self.setup_models();q.begin_decision()
        rows=[dict(decision=dict(opcode=48,actor_id=50001,argument_symbol='abilities:294'))]
        total,_=selector.relevance_loss(q.observation(),rows);total.backward()
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in selector.rank.parameters()))
        self.assertTrue(all(p.grad is None for p in combat.parameters()))
    def test_multiple_information_needs_are_not_exclusive(self):
        _,o,_,_,_,_=self.setup_models()
        rows=[dict(decision=dict(opcode=48,actor_id=50001,argument_symbol='abilities:294')),
              dict(decision=dict(opcode=45,actor_id=50001,argument_symbol='upgrade:407'))]
        positive=relevant_requests(rows,o)
        self.assertIn(Request('skills','squad:50001'),positive)
        self.assertIn(Request('technology','squad:50001'),positive)
    def test_unqueried_values_do_not_change_selector_or_basic_input(self):
        q,_,_,selector,_,_=self.setup_models()
        a=QuerySession(q.catalogue);a.advance(fixture(),episode='qa')
        frame=fixture()
        for f in frame['facts']:
            if f['domain'] in ('unit_health','unit_members','abilities_upgrades'):f['value']='SECRET-MUTATION'
        b=QuerySession(q.catalogue);b.advance(frame,episode='qa')
        self.assertEqual(a.observation(),b.observation())
        ta,tb=selector.tensors(a.observation()),selector.tensors(b.observation())
        self.assertTrue(torch.equal(selector.scores(ta),selector.scores(tb)))
        self.assertEqual(basic_observation(a.observation()),basic_observation(b.observation()))
    def test_fresh_queries_are_masked_and_history_can_be_refreshed(self):
        q,o,_,s,_,_=self.setup_models();t=s.tensors(o)
        index=t['requests'].index(Request('skills','squad:50001'));self.assertFalse(bool(t['valid'][index]))
        frame=copy.deepcopy(q.frame);frame['completed_tick']+=1;q.advance(frame,episode='qa');q.begin_decision()
        self.assertTrue(bool(s.tensors(q.observation())['valid'][index]))
    def test_combat_loss_trains_se_gate_and_skill_parameters(self):
        _,o,c,s,m,t=self.setup_models();x,px=encode_inputs(c,s,o,t)
        d=dict(opcode=48,actor_id=50001,argument_symbol='abilities:294',target_kind='position',position=[1.,0.,2.],queued=False)
        total,_=loss(m,x,px,d);total.backward()
        for module in (s.content_se,m.argument_query,m.option_name,m.opcode,m.ground):
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in module.parameters()))
        self.assertTrue(all(p.grad is None for p in s.rank.parameters()))
    def test_zero_gate_preserves_basic_encoding(self):
        _,o,c,s,m,t=self.setup_models();x,_=encode_inputs(c,s,o,t)
        s.gates=lambda basic,acquired:torch.zeros_like(basic)
        g,a=m.encode(x);bg,ba=m.ungated(x['_basic'])
        self.assertTrue(torch.equal(g,bg));self.assertTrue(torch.equal(a,ba))
    def test_exhausted_budget_has_finite_differentiable_zero_loss(self):
        q,_,_,s,_,_=self.setup_models()
        q.answer(Request('unit_details','squad:50001'));q.answer(Request('catalogue','abilities:294'))
        total,_=s.relevance_loss(q.observation(),[])
        self.assertTrue(torch.isfinite(total));self.assertEqual(float(total.detach()),0.);total.backward()

if __name__=='__main__':unittest.main()
