"""Boundary tests and a small synthetic learnability regression, not game data."""
import copy, unittest
import torch
from . import test_information_selector as previous_tests
from .information_selector_v2 import InformationSelector, needed_request, relevant_requests
from .query_input_v2 import QuerySession, Request
from .test_query_input import fixture

class Hierarchical(previous_tests.SeparateInformation):
    def setup_models(self):
        q,o,c,_,combat,t=super().setup_models()
        selector=InformationSelector(c.symbols,sorted(c.catalogue.data['entries']),content_width=32)
        return q,o,c,selector,combat,t

    def test_basic_movement_is_not_forced_to_query_details(self):
        self.assertIsNone(needed_request(dict(opcode=38,actor_id=50001)))
        self.assertEqual(needed_request(dict(opcode=48,actor_id=50001)),Request('skills','squad:50001'))

    def test_target_count_does_not_change_kind_logits(self):
        q,_,_,s,_,_=self.setup_models()
        t=s.tensors(q.observation());k,_=s.hierarchical_scores(t)
        # Duplicate valid pointer entries, keeping the same actual basic view.
        # Kind probabilities must not grow merely because one kind has more IDs.
        indices=[i for i,r in enumerate(t['requests']) if r.kind=='unit_details']*20
        changed=dict(t);changed['requests']=t['requests']+[t['requests'][i] for i in indices]
        for name in ('actor','kind','type','relation','blueprint','name','memory','valid'):
            changed[name]=torch.cat((t[name],t[name][indices]))
        other,_=s.hierarchical_scores(changed)
        self.assertTrue(torch.equal(k,other))

    def test_one_frame_can_learn_skill_then_technology_then_stop(self):
        _,_,c,s,_,_=self.setup_models();torch.manual_seed(773)
        s=InformationSelector(c.symbols,sorted(c.catalogue.data['entries']),content_width=32)
        desired={Request('skills','squad:50001'),Request('technology','squad:50001')}
        cases=[]
        for history in ([],[Request('skills','squad:50001')],[Request('technology','squad:50001')],list(desired)):
            q=QuerySession(c.catalogue);q.advance(fixture(),episode='synthetic-only')
            for request in history:q.answer(request)
            cases.append((q,s.tensors(q.observation())))
        opt=torch.optim.Adam(s.parameters(),lr=.01)
        for _ in range(60):
            opt.zero_grad()
            value=sum(s.relevance_loss_encoded(t,desired)[0] for q,t in cases)/len(cases)
            value.backward();opt.step()
        q=cases[0][0];got=[]
        for _ in range(3):
            request,_=s.choose(q.observation())
            if request is None:break
            got.append(request);q.answer(request)
        self.assertEqual(set(got),desired)
        self.assertEqual(len(got),2)

if __name__=='__main__':unittest.main()
