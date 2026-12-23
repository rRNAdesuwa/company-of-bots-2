"""Regression tests operate exclusively on verified, isolated evidence."""
import copy
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import closure as c
import mines
import probe_commander as probe
from sga import HERE


def mutate(d, event, field, replacement, index=0):
    data = copy.deepcopy(d)
    matches = [i for i,x in enumerate(data['events']) if event in x]
    i = matches[index]
    row = data['events'][i]
    if field is None:
        del data['events'][i]
    else:
        changed = re.sub(r'(?<!\S)'+field+r'=[^ ]*',field+'='+replacement,row)
        assert changed != row, row
        data['events'][i] = changed
    return data


class Closure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trees = c.verify()['trees']
        cls.cycle = c.old.read(c.CYCLE)
        cls.focus = c.old.read(c.FOCUS)
        cls.gun = c.old.read(c.GUN)
        cls.fair = [c.old.read(t) for t in c.FAIR]
        cls.sov, cls.ost = [c.old.read(t) for t in c.MINES]

    def fails(self, fn, *args):
        with self.assertRaises((ValueError, StopIteration, KeyError, IndexError)):
            fn(*args)

    def test_mine_rules(self):
        spec = mines.verify()
        self.assertEqual(len(spec['verified']),13)
        self.assertEqual(spec['blast_radius'],8)
        self.assertEqual(spec['field']['replace_count'],4)
        self.assertEqual([v[2] for v in spec['spec'].values()],[30,65,50,15])

    def test_mines(self):
        sov = c.mine_check(self.sov)
        german = c.mine_check(self.ost)
        self.assertEqual(sov['explosion']['hp'][1], 0)
        self.assertEqual(sum(x['paid'] for x in german['field']),60)
        self.assertEqual(german['teller'][0]['paid'],50)

    def test_mines_require_real_products_and_movement(self):
        for data,event,field,value in [
            (self.sov,' BUILT kind=tm35','net','0'),
            (self.sov,' OBJECT kind=tm35','owner','0'),
            (self.ost,' FIELD_LIVE','total','3'),
            (self.ost,' OBJECT kind=field bp=mine_field_mine_mp','owner','0'),
            (self.ost,' RELEASE kind=teller','move','0'),
            (self.sov,' RELEASE kind=demo',None,None),
            (self.sov,' ABORT_CHECK kind=demo','net','65'),
            (self.ost,' ABORT_CHECK kind=field','absent','false'),
            (self.ost,' BUILT kind=field','idle','false')]:
            self.fails(c.mine_check,mutate(data,event,field,value,-1))

    def test_blind_or_unsafe_blast_rejected(self):
        unsafe=copy.deepcopy(self.sov)
        unsafe['events']=[x for x in unsafe['events'] if 'reason=friendly' not in x]
        self.fails(c.mine_check,unsafe)
        for event,field,value in [('reason=no_target',None,None),
                                   (' DETONATE ','dist','9'),(' DETONATE ','friendly12','true'),
                                   (' BLAST ','hp','500'),(' BLAST ','valid','true'),
                                   (' EXECUTED caster=',None,None)]:
            self.fails(c.mine_check,mutate(self.sov,event,field,value,-1))

    def test_refusal_and_payment_guards(self):
        for d in (self.sov,self.ost):
            for event,field,value in [('reason=ammo','diff','1'),('reason=pending','reason','other'),
                                      ('reason=overlap','reason','other'),(' MINE_COST ','price','0'),
                                      (' BUILT ','mu','1000'),(' SITE_DENY kind=', 'reason','range')]:
                bad = mutate(d,event,field,value)
                if 'SITE_DENY' in event:
                    bad['events']=[x for x in bad['events'] if ' SITE_DENY ' not in x]
                self.fails(c.mine_check,bad)

    def test_suppression_and_combat(self):
        for d in [self.sov,self.ost]:
            self.fails(c.mine_check,mutate(d, 'suppressed=true',None,None))
            self.fails(c.mine_check,mutate(d, 'reason=unsafe','mu','0'))

    def test_cancellation_and_barrage(self):
        result=c.gun_check(self.gun)
        self.assertEqual(result['refund'],[400,50])
        self.assertGreater(result['available'], result['complete'])
        for event,field,value in [(' CANCEL ','progress','1'),(' CANCEL_RETURN ','mp','0'),
                                  (' CANCEL_GONE ','fuel_delta','0'),(' REFUNDED ','extra','400,50'),
                                  (' SCAR_GUN_COST ','mp','0'), (' BARRAGE ','sid','1'),
                                  (' bp=howitzer_105mm_barrage_ability_mp',None,None)]:
            self.fails(c.gun_check,mutate(self.gun,event,field,value,-1))
        d = copy.deepcopy(self.gun)
        d['events'] = [x.replace('marker=true','marker=false') for x in d['events']]
        self.fails(c.gun_check,d)

    def test_repair_cycle(self):
        for key in ('S5','G5'):
            tree = self.trees[key]
            outcome = c.repair_check(self.cycle,key,tree)
            self.assertGreaterEqual(outcome['casts'][1]['time']-outcome['casts'][0]['time'],60)
            for event,field,value in [(' GATE_BLOCK ','reason','other'),(' COOLDOWN ','safe','false'),
                                      (' COOLDOWN ','mu','12'),(' RETRY_RESULT ','mu','0'),
                                      (' PAID ','mu','0'),(' HEALED ','hp','1'),(' PAY ','eid','1')]:
                self.fails(c.repair_check,mutate(self.cycle,event+'key='+key,field,value,-1),key,tree)

    def test_mark(self):
        self.assertEqual(len(c.mark_check(self.focus,self.cycle)['casts']),3)
        for event,field,value in [(' PRE_CP ','mu','1'),(' NO_TARGET ',None,None),
                                  (' MARK_EVENT ','target','99'),(' MARK_PAID ','mu','0'),
                                  (' MARK_CHECK ','net','0'),(' MARK_RETRY ','mu','20'),
                                  (' MARK_SEND ','visible','false'),
                                  ('bp=il-2_sturmovik_mark_vehicle_squad_mp','owner','0')]:
            self.fails(c.mark_check,mutate(self.focus,event,field,value),self.cycle)
        self.fails(c.mark_check,self.focus,mutate(self.cycle,'MARK_DENY reason=mu','mu','80'))

    def test_fair_replay(self):
        for sample in self.fair:
            c.fair_check(sample,self.trees)
            for bad in ('strike','partial','unauthorized','takeover'):
                data = copy.deepcopy(sample)
                if bad=='strike': data['replay']['ability_commands']['3472']=14
                if bad=='partial': data['replay']['status']='partial'
                if bad=='unauthorized': data=mutate(data,' STATE ','upgrades','kv2_unlock,',-1)
                if bad=='takeover': data['dual']=True
                self.fails(c.fair_check,data,self.trees)
        self.fails(c.fair_check,mutate(self.fair[0],'stage=after','price','85.5'),self.trees)

    def test_exit_required(self):
        bad=copy.deepcopy(self.cycle)
        bad['finish']['RelicCoH2.exe']=1
        self.fails(c.mark_check,self.focus,bad)

    def test_field_target_payment_and_queue(self):
        battle = self.fair[-1]
        mark = c.fair_check(battle,self.trees)['mark']
        self.assertAlmostEqual(mark['net'],80,places=3)
        self.assertTrue(any('sid='+mark['aircraft']+' ' in x and 'queue=-1' in x
                            for x in battle['events'] if ' VEHICLE ' in x))
        self.assertIn('Squad_HasProductionQueue(s) and Squad_GetProductionQueueSize(s)',
                      (HERE/'vehicles.scar').read_text('utf8'))
        for event,k,v in [(' MARK_PAID ','mu','600'),(' MARK_CHECK ','mu','600'),
                          (' MARK_EVENT ','target','1'),(' MARK_SEND ','visible','false')]:
            self.fails(c.fair_check,mutate(battle,event,k,v),self.trees)

    def test_accounting_on_refusal(self):
        for tag in [' PRE_CP ', ' MARK_RETRY ', ' NO_TARGET ']:
            self.fails(c.mark_check,mutate(self.focus,tag,'mu','180'),self.cycle)
        self.fails(c.mark_check,self.focus,mutate(self.cycle,'MARK_DENY reason=mu','mu','69'))

    def test_native_toggle_is_distinct_from_the_gate(self):
        for key,bad in [('S5','false'),('G5','true')]:
            denied=mutate(self.cycle,' COOLDOWN key='+key,'can',bad)
            denied=mutate(denied,' GATE_BLOCK key='+key,'engine',bad)
            self.fails(c.repair_check,denied,key,self.trees[key])

    def test_entry_and_archive(self):
        check=c.entry_check()
        self.assertEqual(check['config_selectors'],[])
        self.assertFalse(check['player_squad_overload'])
        for item in check['packages'].values():
            self.assertTrue(item['scanned'])
            self.assertFalse(item['custom_active'])

    def test_atomic_check_uses_only_supplied_session(self):
        for rec,expected in [(self.sov,{'tm35','demo','explosion'}),(self.ost,{'teller','field'}),
                             (self.gun,{'G2'}),(self.cycle,{'S3','S5','G5'}),(self.focus,{'S3'})]:
            with patch.object(c.old,'read',side_effect=AssertionError('unexpected other session')):
                self.assertEqual(set(c.atomic_check(rec)),expected)
                partial = copy.deepcopy(rec)
                partial['events'] = partial['events'][:10]
                self.fails(c.atomic_check,partial)

    def test_incomplete_runs_cannot_certify_effects(self):
        for tag in ('201144','202002','202349','202819'):
            capture=c.old.read(tag)
            self.assertFalse(capture.get('failure'))
            self.fails(c.atomic_check,capture)

    def test_process_check_before_launch(self):
        with patch('subprocess.run') as ps:
            for count in (b'1',b'2',b'',b'unknown'):
                ps.return_value.returncode=0
                ps.return_value.stdout=count
                self.fails(probe.no_games)

    def test_composition(self):
        import u_roster
        import tempfile
        for plan,host,mode,marker in [('cycle','soviet','bridgeB','function CMbattle(now)'),
                                      ('battery','german','bridgeB','local nextWave={}'),
                                      ('mines','soviet','bridgeA','function CMmineStep(now)'),
                                      ('focus','soviet','bridgeB','local function focus(')]:
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                file=Path(tmp)/'probe.scar'
                d=u_roster.make('cm',(host,'soviet' if host=='german' else 'german'),'across_the_rhine_2v2',55756117)
                probe.compose(file,d,2000,mode,True,plan)
                s=file.read_text('utf8')
                self.assertIn(marker,s)
                self.assertEqual('local function repair(p,s,c,now)' in s,plan in ('cycle','focus'))
                self.assertEqual(s.count('AI_Enable('),1)
                for bad in ('SetHealth','SetPosition(','Player_SetResource(','CreateAndSpawn','InstantUpgrade('):
                    self.assertNotIn(bad,s)
                self.fails(probe.compose,file,d,2000,mode,False,plan)


if __name__=='__main__':
    unittest.main()
