"""Contract tests only. Synthetic evidence cannot certify native capture."""
import copy
import unittest
import numpy as np
from .human_accessible_input_v65 import SCHEMA,REQUIRED_DOMAINS,admit,compile_facts

class InputContractTests(unittest.TestCase):
    def snapshot(self):
        coverage={d:dict(status='incomplete',missing_fields=['native_binding'],evidence='synthetic') for d in REQUIRED_DOMAINS}
        facts=[]
        for field,value,domain,precision in [('health',.75,'unit_health','display_fraction'),
                ('remaining_models',3,'unit_members','display_integer'),
                ('description','近卫，剩余三人','unit_identity_body','display_text')]:
            facts.append(dict(domain=domain,subject='own_squad:1',field=field,value=value,
                unit=None,precision=precision,access='normal_selection',knowledge='current',
                observed_at=10.,evidence='synthetic'))
        return dict(schema=SCHEMA,episode='test',observer=1,facts=facts,coverage=coverage)

    def admit(self,s,verifier=lambda r,s:True):
        return admit(s,episode='test',observer=1,decision_time=11.,verify_evidence=verifier)

    def test_selectable_not_currently_open_is_included_without_pixels(self):
        f,r=self.admit(self.snapshot())
        self.assertEqual([v['value'] for v in f[:2]],[.75,3])
        self.assertFalse(r['input_complete'])
        self.assertFalse(r['formal_training_allowed'])
        self.assertNotIn('evidence',f[0])

    def test_missing_future_hidden_and_unverified_are_rejected(self):
        changes=[lambda s:s.update(rgb=[1,2,3]),
                 lambda s:s['facts'][0].update(observed_at=12),
                 lambda s:s['facts'][0].update(knowledge='unknown'),
                 lambda s:s['facts'][1].update(value=3.2),
                 lambda s:s['facts'][0].update(access='last_seen'),
                 lambda s:s['coverage'].pop('unit_health')]
        for change in changes:
            s=self.snapshot();change(s)
            with self.subTest(s=s),self.assertRaises(ValueError):self.admit(s)
        with self.assertRaises(ValueError):self.admit(self.snapshot(),lambda r,s:False)

    def test_false_complete_and_conflicting_facts_rejected(self):
        s=self.snapshot();s['coverage']['terrain_cover'].update(status='verified',missing_fields=[])
        with self.assertRaises(ValueError):self.admit(s)
        s=self.snapshot();s['facts'].append(copy.deepcopy(s['facts'][0]))
        with self.assertRaises(ValueError):self.admit(s)

    def test_history_keeps_age_and_unknown_cannot_guess(self):
        s=self.snapshot();s['facts'][0].update(access='last_seen',knowledge='last_seen',observed_at=5.)
        f,_=self.admit(s);self.assertEqual(f[0]['age_seconds'],6.)
        self.assertEqual(f[0]['knowledge'],'last_seen')

    def test_unit_values_and_text_reach_distinct_unpooled_tokens(self):
        s=self.snapshot();f,_=self.admit(s);a,ra=compile_facts(f)
        s['facts'][1]['value']=2;s['facts'][2]['value']='近卫，剩余二人'
        f,_=self.admit(s);b,rb=compile_facts(f)
        for domain in ('unit_members','unit_identity_body'):
            self.assertFalse(np.array_equal(a[domain]['features'],b[domain]['features']))
        self.assertEqual(ra['dropped_tokens'],0)
        self.assertEqual(ra['cache_stage'],'before_trainable_SE')
        self.assertFalse(ra['production_connected'])
        self.assertEqual(a['unit_health']['object_ranges'].tolist(),[[0,len(a['unit_health']['features'])]])

if __name__=='__main__':unittest.main()
