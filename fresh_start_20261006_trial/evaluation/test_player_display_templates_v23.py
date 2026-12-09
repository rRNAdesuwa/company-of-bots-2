"""Display strings are scoped by causal references and verified language."""
import json
import unittest
from .player_display_templates_v23 import descriptions,catalog


class DisplayTemplateTests(unittest.TestCase):
    def test_display_templates_enter_neural_domain_and_hidden_units_do_not(self):
        import copy
        from .test_player_view_v23 import row,neural_bytes
        from .player_view_v23 import PlayerView
        r=row();aux=r['own_auxiliary']
        def project(x):
            return PlayerView(map_name='across_the_rhine_2v2',observer=aux['observer_player_id'],
                episode_token=aux['resource_callback_token'],display_language='english').project(x)
        v=project(r);self.assertTrue(v['public_display_templates'])
        other=copy.deepcopy(r)
        other['entities'].append(dict(id=99999999,owner_id=1001,blueprint='grenadier_squad_mp',
            x=999,y=99,z=999,health=100,health_max=100))
        self.assertEqual(neural_bytes(v),neural_bytes(project(other)))
        before=neural_bytes(v)
        v['public_display_templates'][0]['display'][0]['localized_template']='changed actual public description'
        self.assertNotEqual(before,neural_bytes(v))

    def test_only_admitted_references_and_no_mechanics(self):
        bp='sbps/races/soviet/soldiers/conscript_squad/base_conscript_squad_mp.rgd'
        output=descriptions({'own_ui_status':[{'blueprint':bp}]},language='english')
        self.assertEqual([r['blueprint'] for r in output],[bp])
        text=json.dumps(output)
        self.assertIn('Conscript Infantry Squad',text)
        for forbidden in ('source_sha256','localization_id','health_max','weapon_bag','cost','ui_binding_path'):
            self.assertNotIn('"'+forbidden+'"',text)
        changed=descriptions({'own_ui_status':[{'blueprint':bp}],
            'coverage':{'hidden_debug_ignored':'grenadier_squad_mp'}},language='english')
        self.assertEqual(output,changed)

    def test_unknown_locale_and_missing_templates_not_fabricated(self):
        self.assertEqual(descriptions({'blueprint':'conscript_squad_mp'},language=None),[])
        with self.assertRaisesRegex(ValueError,'locale not audited'):
            descriptions({},language='other')
        self.assertEqual(descriptions({'blueprint':'unseen_or_ambiguous_unit'},language='english'),[])
        for row in catalog()['blueprints'].values():
            for item in row['display_templates']:
                if item.get('localization_resolved') is False:self.assertIsNone(item['localized_template'])


if __name__=='__main__':unittest.main()
