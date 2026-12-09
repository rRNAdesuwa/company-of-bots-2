"""Disclosure, age, visibility, identity and trainable query contract tests."""
import copy
import unittest
import numpy as np
import torch
from .query_input import QuerySession, Request, fact
from .policy_query import EncoderContract, CombatPolicy
from .learning_query import acquisition_loss, choose_query
from .test_contract import FullActionContract


def fixture():
    c = FullActionContract(); c.cat = FullActionContract.cat
    f = c.frame(); f['bindings'].update(menus=[], production_blueprints={}, ui_identities={})
    f['bindings']['candidates'][0]['position'] = [1., 2.]
    f['bindings']['static_blueprints']['squad:50001']['blueprint_subject']='blueprint:'+c.cat.symbols['sbps:108']
    f['facts'] += [fact('unit_identity_body','squad:50001','blueprint','conscript_squad_mp'),
                   fact('unit_status','squad:50001','under_attack',True),
                   fact('unit_health','squad:59999','health_fraction',.91),
                   fact('abilities_upgrades','unbound_menu','cooldown',13)]
    return f


class Queries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FullActionContract.setUpClass()

    def session(self):
        q=QuerySession(FullActionContract.cat); q.advance(fixture(),episode='qa-game'); return q

    def test_basic_does_not_disclose_details_or_metadata(self):
        q=self.session(); o=q.observation()
        self.assertFalse(any(f['domain']=='unit_health' for f in o['facts']))
        self.assertFalse(any('cooldown' in f['field'] for f in o['facts']))
        self.assertFalse(o['queried_public']); self.assertFalse(o['bindings']['menus'])
        self.assertNotIn('receipt',o)
        self.assertTrue(any(f['field']=='under_attack' for f in o['facts']))

    def test_query_reveals_only_requested_visible_unit(self):
        q=self.session(); response=q.answer(Request('unit_details','squad:50001'))
        self.assertTrue(any(f['field']=='health_fraction' for f in response['facts']))
        self.assertFalse(any(f['subject']=='squad:59999' for f in q.observation()['facts']))
        with self.assertRaises(ValueError):q.answer(Request('unit_details','squad:59999'))

    def test_cached_health_is_history_after_tick_advances(self):
        q=self.session(); q.answer(Request('unit_details','squad:50001'))
        next_frame=copy.deepcopy(q.frame); next_frame['completed_tick']+=1
        q.advance(next_frame,episode='qa-game')
        hp=[f for f in q.observation()['facts'] if f['domain']=='unit_health']
        self.assertTrue(hp); self.assertTrue(all(f['knowledge']=='last_seen' for f in hp))
        self.assertTrue(all(f['query_age_ticks']==1 for f in hp))
        with self.assertRaises(ValueError):q.advance(fixture(),episode='qa-game')
        with self.assertRaises(ValueError):q.advance(next_frame,episode='different-game')

    def test_queries_bounded_and_static_rules_are_explicit(self):
        q=self.session()
        for _ in range(3):r=q.answer(Request('catalogue','abilities:294'))
        self.assertTrue(r['repeated_unchanged']); self.assertIn('abilities:294',q.observation()['queried_public'])
        self.assertFalse(r['current_availability_inferred_from_static_rules'])
        with self.assertRaises(ValueError):q.answer(Request('unit_details','squad:50001'))

    def test_encoder_cannot_bypass_queries_and_new_heads_have_gradients(self):
        torch.manual_seed(19);torch.set_num_threads(2)
        q=self.session();contract=EncoderContract(q.catalogue);o=q.observation();contract.fit_facts(o['facts'])
        o['bindings']['candidates'].append(dict(subject='map_point:1',kind='point',runtime_id=1,
                                              position=[3.,4.],known_relation='public_point'))
        terrain={'features':np.zeros((2,24),dtype=np.float32)}
        with self.assertRaises(AssertionError):contract.encode(q.frame,terrain)
        with self.assertRaises(ValueError):contract.public_tensors()
        x=contract.encode(o,terrain);model=CombatPolicy(contract,32)
        px=contract.public_tensors(observation=o)
        self.assertEqual(torch.count_nonzero(model.public(px)).item(),0)
        for request in (Request('unit_details','squad:50001'),Request('catalogue','abilities:294')):
            loss,_=acquisition_loss(model,x,request);loss.backward()
        for name in ('query_gate','query_kind','query_target','query_symbols'):
            self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in getattr(model,name).parameters()),name)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        x['queries_remaining']=0
        self.assertIsNone(choose_query(model,x)[0])


if __name__=='__main__':unittest.main()
