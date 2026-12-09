"""Current-versus-remembered facts and normal technology menu regression."""
import copy,unittest
import numpy as np
import torch
from .test_query_input import fixture
from .test_contract import FullActionContract
from .query_input_v2 import QuerySession,Request,fact
from .policy_query_v2 import EncoderContract


class QueryCorrections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):FullActionContract.setUpClass()
    def test_technology_includes_bound_upgrade_reason(self):
        f=fixture();f['facts'].append(fact('abilities_upgrades','squad:50001','menu:upgrade.reasonUnavailable','Need fuel'))
        q=QuerySession(FullActionContract.cat);q.advance(f,episode='qa')
        self.assertFalse(any(x['value']=='Need fuel' for x in q.observation()['facts']))
        answer=q.answer(Request('technology','squad:50001'))
        self.assertTrue(any(x['value']=='Need fuel' for x in answer['facts']))
    def test_stale_numeric_memory_remains_known_but_not_current(self):
        q=QuerySession(FullActionContract.cat);f=fixture();q.advance(f,episode='qa')
        q.answer(Request('unit_details','squad:50001'))
        f=copy.deepcopy(f);f['completed_tick']+=8;q.advance(f,episode='qa')
        c=EncoderContract(q.catalogue);o=q.observation();c.fit_facts(o['facts'])
        x=c.encode(o,{'features':np.zeros((2,24),dtype=np.float32)})
        self.assertEqual(x['current_actor'][0,1].item(),0.)
        memory=x['queried_numeric_memory'][0,:5]
        self.assertEqual(memory[0].item(),1.)
        self.assertEqual(memory[1].item(),1.)
        self.assertEqual(memory[2].item(),0.)
        self.assertGreater(memory[3].item(),0.)
    def test_public_options_are_information_not_just_masks(self):
        q=QuerySession(FullActionContract.cat);q.advance(fixture(),episode='qa')
        q.answer(Request('skills','squad:50001'))
        f=next(f for f in q.observation()['facts'] if f['field']=='queried_options/ability')
        self.assertIn('abilities:294',f['value'])

    def test_lost_visible_unit_remains_history_not_a_current_pointer(self):
        f=fixture();f['bindings']['candidates'].append(dict(subject='squad:50009',kind='squad',runtime_id=50009,
                known_relation='visible_foreign',position=[6.,9.],blueprint='visible_type'))
        f['facts'].append(fact('unit_identity_body','squad:50009','position.x',6.))
        q=QuerySession(FullActionContract.cat);q.advance(f,episode='qa')
        current=fixture();current['completed_tick']+=8;q.advance(current,episode='qa')
        o=q.observation();last=[x for x in o['facts'] if x['subject']=='squad:50009' and x['field']=='position.x']
        self.assertEqual(last[0]['knowledge'],'last_seen')
        self.assertNotIn('squad:50009',[c['subject'] for c in o['bindings']['candidates']])
        self.assertNotIn(Request('unit_details','squad:50009'),q.requests())

    def test_retrieval_context_is_bounded(self):
        q=QuerySession(FullActionContract.cat);q.advance(fixture(),episode='qa')
        names=[r for r in q.requests() if r.kind=='catalogue'][:10]
        for r in names:q.begin_decision();q.answer(r)
        self.assertEqual(len(q.memory),8)
        self.assertEqual(q.evicted_responses,2)


if __name__=='__main__':unittest.main()
