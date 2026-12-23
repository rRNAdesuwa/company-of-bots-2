"""Offline tests only. Nothing below launches CoH2 or writes outside the module."""
import unittest
import json
from unittest.mock import patch

import acceptance as a
import build
import catalog
import probe_commander as probe
from sga import HERE, EVIDENCE


class CommanderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trees=catalog.verify()['trees']

    def check_event(self,tag,key):
        return a.positive(a.read(tag),key,self.trees[key])

    def test_guard(self):
        self.assertEqual(probe.protected(),a.GUARD)

    def test_busy_refuses_launch(self):
        with patch('subprocess.run') as ps:
            ps.return_value.returncode=0
            ps.return_value.stdout=b'1\n'
            with self.assertRaisesRegex(ValueError,'game running'):
                probe.no_games()

    def test_marker_budget(self):
        self.assertEqual([v['cp'] for v in self.trees.values()],[2,2,8,0,7,0,8,0,5,4])
        self.assertEqual([v['server'] for v in self.trees.values()],[5575]*5+[6117]*5)
        self.assertEqual([v['pop'] for v in self.trees.values()],[9,9,0,14,0,12,13,3,0,0])
        self.assertEqual(self.trees['S3']['target'],'tp_squad')
        self.assertEqual(self.trees['G5']['marker'],'vehicle_repair_german')

    def test_mask_and_roundtrip(self):
        for phase in 'AB':
            arc=probe.verified_archive(phase)
            self.assertEqual(len(arc.index),3)
            win=arc.read('game/winconditions/'+build.NAME[phase]+'.win').decode()
            self.assertIn('permitted_categories = skin_pack + vehicle_decal + fatality\n',win)
            self.assertNotIn('intel_bulletin',win)
            self.assertNotIn('commander',win)
            self.assertFalse(any(k.startswith('attrib/') for k in arc.index))

    def test_pack_and_selection_are_independent(self):
        for phase,tag in [('A','194036'),('B','194055')]:
            result=a.native_check(tag,phase)
            self.assertTrue(result['scanned'])
            self.assertFalse(result['selected'])

    def test_billing_and_research_scope(self):
        scripts={p.name:p.read_text('utf8') for p in HERE.glob('*.scar')}
        combined='\n'.join(scripts.values())
        self.assertEqual(combined.count('Player_CompleteUpgrade('),1)
        self.assertIn('Player_CompleteUpgrade(p,up)',scripts['pair.scar'])
        self.assertNotIn('Player_AddResource',scripts['pair.scar'])
        import re
        self.assertCountEqual(re.findall(r'Player_AddResource\((.*?)\)',combined),
                ['p,RT_Manpower,-v[1]', 'p,RT_Fuel,-v[2]', 'p,RT_Munition,-a.cost','p,RT_Munition,-80'])
        self.assertEqual(combined.count('Entity_AddAbility('),1)
        self.assertIn('Entity_AddAbility(h,ab)',scripts['mark.scar'])
        self.assertIn('BP_GetAbilityBlueprint("mark_vehicle")', scripts['mark.scar'])
        for term in ('Player_SetResource','CreateAndSpawn','Command_SetCommander','AI_SetDifficulty',
                     'Player_AddAbility','Squad_CompleteUpgrade','Modify_Ability'):
            self.assertNotIn(term,combined)

    def test_effects_on_own_seat(self):
        for tag,key in [('191714','S1'),('191714','S2'),('194348','S4'),('194608','S5'),
                        ('194225','G1'),('193900','G3'),('193900','G4'),('193900','G5')]:
            with self.subTest(key=key):
                self.assertEqual(self.check_event(tag,key)['seat'],'host')

    def test_no_receipt_only_pass(self):
        d=a.read('194348')
        for variant in ('missing','wrong owner','duplicate','no queue','free'):
            with self.subTest(variant=variant):
                bad=d.copy()
                rows=bad['events']=d['events'].copy()
                unit=next(l for l in rows if ' UNIT ' in l and 'sid=50031 ' in l)
                if variant=='missing':
                    rows.remove(unit)
                elif variant=='wrong owner':
                    rows[rows.index(unit)]=unit.replace('owner=1003','owner=1001')
                elif variant=='duplicate':
                    rows.append(unit)
                elif variant=='no queue':
                    rows.remove(next(l for l in rows if ' QUEUE key=S4 ' in l))
                else:
                    s=next(l for l in rows if ' RETURN key=S4 ' in l)
                    rows[rows.index(s)]=s.replace('mp=40.534','mp=420.534')
                with self.assertRaises(ValueError):
                    a.positive(bad,'S4',self.trees['S4'])

    def test_no_missing_cooldown_or_effect(self):
        for key,tag,keyword in [('S1','191714','elapsed=36 '),('G5','193900','COMPLETE caster=s50012'),
                                ('S5','194608','item=true')]:
            d=a.read(tag)
            d['events']=[s for s in d['events'] if keyword.strip() not in s]
            with self.assertRaises((ValueError,IndexError,StopIteration)):
                a.positive(d,key,self.trees[key])

    def test_refusal_checks_cost_and_owner(self):
        for tag,key,reason in [('191714','S1','cp'),('191324','S1','mp'),('191714','G5','mu'),
                               ('191714','S1','cooldown'),('193052','S2','full'),('192856','S1','pop')]:
            with self.subTest(reason=reason):
                d=a.read(tag)
                case=a.negative(d,key,reason,self.trees[key])
                self.assertLess(max(map(abs,case['income_residual'].values())),.04)
                s=next(l for l in d['events'] if f'CHECK key={key} ' in l and 'reason='+reason in l)
                d['events'][d['events'].index(s)]=s.replace('mp=','mp=1')
                with self.assertRaises(ValueError):
                    a.negative(d,key,reason,self.trees[key])

    def test_cpu_replay_and_payment(self):
        d=a.read('194225')
        auto=a.cpu_callins(d,self.trees)
        self.assertEqual([c['paid_estimate'] for c in auto['events']],[360,360,360,340])
        d['dual']=True
        with self.assertRaises(ValueError):
            a.cpu_callins(d,self.trees)

    def test_gun_distinguishes_construction_and_barrage(self):
        d=a.read('194951')
        gun=a.gun_check(d,self.trees['G2'])
        self.assertEqual(gun['pop_change'],13)
        self.assertFalse(gun['native_billed'])
        self.assertTrue(gun['after_completion_error'])
        self.assertEqual(gun['barrage_executions'],[])
        d['events']=[s for s in d['events'] if ' SCAR_GUN_COST ' not in s]
        with self.assertRaises(ValueError):
            a.gun_check(d,self.trees['G2'])

    def test_a_replay_keeps_stock_pick(self):
        r=a.clean_watch(a.read('195158'))
        self.assertEqual(r['replay']['status'],'decoded')
        self.assertEqual(r['replay']['picks'],[{'tick':10,'cpu':2253}])
        self.assertFalse(r['stock_category_disabled'])
        self.assertEqual(r['replay']['ability_commands'],{})

    def test_unresolved_cases_not_counted(self):
        for tag,key in [('194348','S3'),('193052','G2')]:
            with self.assertRaises(ValueError):
                self.check_event(tag,key)

    def test_local_pack_inventory(self):
        scan=json.loads((EVIDENCE/'subscriptions.json').read_text('utf8'))
        self.assertEqual(len(scan),25)
        self.assertEqual(scan['2143957436']['tables']['upgrade'],70)
        self.assertEqual(scan['536957797']['masks'],{'skin_pack+vehicle_decal+fatality':9})


if __name__=='__main__':
    unittest.main()
