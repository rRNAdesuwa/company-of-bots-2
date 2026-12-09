import torch
from .test_information_selector_v2 import Hierarchical
from .information_selector_v3 import InformationSelector

class Contextual(Hierarchical):
    def setup_models(self):
        q,o,c,_,combat,t=super().setup_models()
        return q,o,c,InformationSelector(c.symbols,sorted(c.catalogue.data['entries']),content_width=32),combat,t

    def test_target_count_does_not_change_kind_logits(self):
        q,_,_,s,_,_=self.setup_models();t=s.tensors(q.observation());k,_=s.hierarchical_scores(t)
        indices=[i for i,r in enumerate(t['requests']) if r.kind=='unit_details']*20
        changed=dict(t);changed['requests']=t['requests']+[t['requests'][i] for i in indices]
        for name in ('actor','kind','type','relation','blueprint','name','memory','valid'):
            changed[name]=torch.cat((t[name],t[name][indices]))
        other,_=s.hierarchical_scores(changed)
        # Different matrix batch sizes can change the last FP32 rounding bit.
        torch.testing.assert_close(k,other,rtol=1e-6,atol=1e-6)

    def test_kind_choice_receives_actor_event_gradient(self):
        q,_,_,s,_,_=self.setup_models();t=s.tensors(q.observation())
        t['actor'].requires_grad_(True);kind,_=s.hierarchical_scores(t)
        kind[0].backward()
        self.assertGreater(float(t['actor'].grad.abs().sum()),0.)
