import copy
import json
from pathlib import Path
import tempfile
import unittest

from .human_static_mechanics_v66 import SCHEMA, StaticMechanicsCatalogue, _references, _stats, sha


class StaticMechanicsTests(unittest.TestCase):
    def test_base_body_does_not_claim_current_health_or_armour(self):
        row = dict(blueprint='ebps/races/soviet/soldier.rgd', rules={
            'health_ext': {'hitpoints': 80., 'armor': 1., 'rear_armor': 1.},
            'moving_ext': {'speed_max': 3., 'hidden_goal': [1, 2]},
            'cost_ext': {'time_cost': {'cost': {'manpower': 42.5}}}})
        fields = {s['field']: s['value'] for s in _stats(row)}
        self.assertEqual(fields['base.health_ext.hitpoints'], 80.)
        self.assertEqual(fields['base.health_ext.armor'], 1.)
        self.assertEqual(fields['base.cost_ext.time_cost.cost.manpower'], 42.5)
        self.assertTrue(all(f.startswith('base.') for f in fields))
        self.assertNotIn('base.moving_ext.hidden_goal', fields)

    def test_loadout_is_base_members_and_weapons_are_options(self):
        squad = dict(blueprint='sbps/races/soviet/squad.rgd', rules={
            'squad_loadout_ext': {'unit_list': {'#unknown_slot': {'num': 4., 'type': 'soldier'}}}})
        self.assertEqual(_stats(squad)[0]['value'], 'soldier')
        self.assertEqual(_stats(squad)[1]['value'], 4.)
        self.assertEqual(_references(squad)[0]['kind'], 'loadout_entity')
        entity = dict(blueprint='ebps/races/soviet/soldier.rgd', rules={
            'combat_ext': {'hardpoints': {'hardpoint': {'weapon_table': {
                'weapon': {'weapon': 'rifle'}, 'weapon@2': {'weapon': 'flamethrower'}}}}}})
        refs = _references(entity)
        self.assertEqual(len(refs), 2)
        self.assertTrue(all(r['kind'] == 'blueprint_weapon_option_not_current_equipment' for r in refs))

    def test_catalogue_binds_known_blueprints_and_rejects_fact_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source.rgd'; source.write_bytes(b'fixture source')
            bp = 'ebps/races/soviet/soldier.rgd'
            row = dict(blueprint=bp, rules={'health_ext': {'hitpoints': 80.}})
            entry = dict(blueprint=bp, source_file=str(source), source_sha256=sha(source),
                         stats=_stats(row), references=[])
            path = root / 'catalogue.json'
            path.write_text(json.dumps(dict(schema=SCHEMA, dynamic_state=False, entries={bp: entry})), encoding='utf8')
            catalog = StaticMechanicsCatalogue(path, expected_sha256=sha(path))
            facts, report = catalog.facts_for(iter(['soldier', 'missing']))
            self.assertEqual(report['requested_unresolved'], ['missing'])
            self.assertEqual(len(facts), 2)
            identity = next(f for f in facts if f['field'] == 'base.blueprint_identity')
            self.assertEqual(identity['value'], bp)
            self.assertTrue(catalog.verify_fact(identity))
            self.assertFalse(catalog.verify_fact(dict(identity, value='ebps/another.rgd')))
            self.assertEqual(catalog.resolve('races/soviet/soldier'), bp)
            self.assertIsNone(catalog.resolve('races/other/soldier'))
            fact = next(f for f in facts if f['field'] == 'base.health_ext.hitpoints')
            self.assertEqual(fact['subject'], 'blueprint:' + bp)
            self.assertEqual(fact['knowledge'], 'public_static')
            self.assertTrue(catalog.verify_fact(fact))
            for changes in (dict(value=800.), dict(subject='squad:7'), dict(knowledge='current'),
                            dict(domain='unit_health'), dict(field='current_health')):
                self.assertFalse(catalog.verify_fact(dict(fact, **changes)))

    def test_source_change_is_detected_before_producing_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source.rgd'; source.write_bytes(b'original')
            bp = 'ebps/unit.rgd'; path = root / 'catalogue.json'
            path.write_text(json.dumps(dict(schema=SCHEMA, dynamic_state=False, entries={bp: dict(
                source_file=str(source), source_sha256=sha(source), stats=[], references=[])})), encoding='utf8')
            catalog = StaticMechanicsCatalogue(path, expected_sha256=sha(path))
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                catalog.facts_for([bp])


if __name__ == '__main__':
    unittest.main()
