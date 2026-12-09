"""Contract tests; fixtures are not demonstration or training examples."""
import unittest
import torch
from .policy_v2 import EncoderContract,CombatPolicy
from .learning_v2 import target_kind_mask


class EncodingAndSkillContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(19);cls.contract=EncoderContract()

    def test_field_value_pairing_survives_pool(self):
        c=self.contract
        c.fields.fit('economy_population/manpower/');c.fields.fit('economy_population/fuel/')
        def facts(mp,fuel):
            return [dict(domain='economy_population',subject='own_hud',field=k,value=v,
                knowledge='current',age_seconds=0) for k,v in [('manpower',mp),('fuel',fuel)]]
        model=CombatPolicy(c,32).eval()
        with torch.no_grad():
            a=model.facts(c.tensors(facts(375,6))).mean(0)
            b=model.facts(c.tensors(facts(6,375))).mean(0)
        self.assertGreater(float((a-b).abs().max()),1e-5)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_authored_skill_target_routes(self):
        self.assertEqual(target_kind_mask(self.contract,48,'abilities:294','cpu').tolist(),[False,True,False,False])
        self.assertEqual(target_kind_mask(self.contract,48,'abilities:306','cpu').tolist(),[False,False,False,True])
        self.assertEqual(target_kind_mask(self.contract,48,'abilities:314','cpu').tolist(),[False,False,True,True])


if __name__=='__main__':unittest.main()
