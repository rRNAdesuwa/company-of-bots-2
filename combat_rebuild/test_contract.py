"""Synthetic unit fixtures only: these are never demonstration records."""
import struct
import unittest
from .compact import W
from .actions import CANONICAL as C,DECODER as D,OPS,demonstrated_parameters
from .catalogue import ArmyCatalogue
from .alignment import admit_label,REQUIRED_DOMAINS
from ai_collect_data_v84 import load_wire_parser


def wire(op,kind,actor,payload,sub,owner=1004):
    b=bytearray(12);b[0]=op;b[3]=owner-1000;b[6:10]=((kind<<28)|actor).to_bytes(4,'big')
    b[10]=sub;b[11]=len(payload);b.extend(payload)
    return dict(ordinal=0,tick=101,player_id=owner-1000,cmd_type=op,cmd_sub_id=sub,
                subject_kind=kind,subject_id=actor,raw_command_hex=b.hex())


class FullActionContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat=ArmyCatalogue();validate,cls.no_target,_=load_wire_parser(W);cls.validate=staticmethod(validate)

    def test_every_calibrated_family_and_variant_compiles(self):
        from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import normalize_blueprint_paths
        context=C.ActionContext(3,1004,frozenset({50001,50003}),frozenset({1}),frozenset({50002}),frozenset({2}),
            normalize_blueprint_paths(self.cat.symbols))
        names=set()
        for op in OPS:
            for target in D.target_options(op):
                variants=('move','reverse','move_facing','reverse_facing') if op==38 and target=='position' else ('move',)
                for movement in variants:
                    with self.subTest(op=op,target=target,movement=movement):
                        ak=D.actor_kind_for_opcode(op); actor={'entity':1,'squad':50001,'player':1004}[ak]
                        symbol={3:'sbps:108',5:'sbps:108',13:'abilities:294',15:'upgrade:2031776',
                            45:'upgrade:385',46:'sbps:108',48:'abilities:291',79:'ebps:1622',
                            86:'abilities:294',89:'upgrade:2031776'}.get(op)
                        direction=0 if op==79 or movement in ('move_facing','reverse_facing') else None
                        action=D.decode_policy_action(opcode=op,player_id=1004,actor_kind=ak,actor_id=actor,
                            target_kind=target,target_id={'entity':2,'squad':50003 if op==49 else 50002}.get(target),
                            position=(1.,0.,2.) if target=='position' else None,blueprint_symbol=symbol,
                            direction_bin=direction,movement_variant=movement,queue_index=1 if op in (5,46) else None,
                            count=3 if op==44 else 1,queued=False)
                        C.compile_action(action,context);names.add(action.name)
        self.assertIn('construct',names);self.assertIn('entity_upgrade',names)
        self.assertIn('entity_ability_position',names);self.assertIn('squad_ability_entity',names)
        self.assertEqual(len(OPS),25)

    def frame(self):
        bp=self.cat.symbols['abilities:294']
        actor=self.cat.symbols['sbps:108']
        facts=[dict(domain='economy_population',subject='own_hud',field=k,value=100,knowledge='current') for k in ('manpower','munition','fuel')]
        facts.append(dict(domain='unit_health',subject='squad:50001',field='health_fraction',value=1.,knowledge='current'))
        facts.append(dict(domain='unit_members',subject='squad:50001',field='remaining_models',value=6,knowledge='current'))
        return dict(index=0,completed_tick=100,input_complete=True,facts=facts,
            admission=dict(coverage_statuses={k:'verified' for k in REQUIRED_DOMAINS}),bindings=dict(candidates=[
            dict(subject='squad:50001',kind='squad',runtime_id=50001,known_relation='own',blueprint=actor)],
            static_blueprints={'squad:50001':dict(canonical_blueprint=actor)}))

    def skill_command(self):
        return wire(48,2,50001,b'\x01'+struct.pack('<I',294)+b'\x00\x02'+struct.pack('<fff',3,0,4),0x23)

    def test_binding_never_promotes_last_seen_or_missing_visibility(self):
        from .bindings import augment
        from .compact import canonical
        import hashlib
        row=dict(sample_completed_world_ticks=100,own_auxiliary=dict(visible_squads=[dict(id=50002,visible_entity_ids=[])]))
        f=self.frame();f['observer_row_sha256']=hashlib.sha256(canonical(row)).hexdigest()
        f['facts'].append(dict(domain='world_visibility_events',subject='squad:50002',field='knowledge_scope',
            value='currently_visible_foreign',knowledge='last_seen'))
        with self.assertRaisesRegex(ValueError,'current visibility'):augment(f,row)

    def test_molotov_label_is_not_excluded_as_nonproduction(self):
        f=self.frame();result=admit_label(self.skill_command(),[f],f,owner=1004,
            validate=self.validate,no_target=self.no_target,catalogue=self.cat)
        self.assertTrue(result['eligible'],result)
        self.assertEqual(result['decision']['argument_symbol'],'abilities:294')
        self.assertEqual(result['decision']['position'],[3.,0.,4.])

    def test_future_and_missing_actor_evidence_rejected(self):
        f=self.frame();cmd=self.skill_command();cmd['tick']=100
        r=admit_label(cmd,[f],None,owner=1004,validate=self.validate,no_target=self.no_target,catalogue=self.cat)
        self.assertFalse(r['eligible']);self.assertIn('no_strictly_prior_input',r['reasons'])
        f['facts']=[x for x in f['facts'] if x['domain']!='unit_health']
        r=admit_label(self.skill_command(),[f],f,owner=1004,validate=self.validate,no_target=self.no_target,catalogue=self.cat)
        self.assertIn('actor_current_health_missing',r['reasons'])

    def test_unrelated_unknown_menu_is_retained_without_global_complete_claim(self):
        f=self.frame();f['input_complete']=False;f['admission']['coverage_statuses']['selection_tooltips']='incomplete'
        r=admit_label(self.skill_command(),[f],f,owner=1004,validate=self.validate,no_target=self.no_target,catalogue=self.cat)
        self.assertTrue(r['eligible'],r);self.assertIs(r['global_input_complete'],False)

    def test_unknown_count_not_invented(self):
        with self.assertRaisesRegex(ValueError,'count unknown'):
            demonstrated_parameters(dict(opcode=44,actor_id=50001,parameters=dict(target_kind='none')))

    def test_public_skill_rules_and_distinct_caster(self):
        cat=self.cat;normal=cat.data['entries'][cat.symbols['abilities:294']]['authored_rules']['ability_bag']
        self.assertEqual(normal['cost']['munition'],20.)
        self.assertEqual(normal['range'],20.);self.assertEqual(normal['recharge_time'],30.)
        self.assertEqual(normal['requirements']['required_player_upgrade']['upgrade_name'],'hq_grenade_package_mp')
        squad=cat.symbols['sbps:108']; soldier=next(p for p in cat.members[squad] if p.endswith('/conscript_soldier_mp.rgd'))
        self.assertTrue(cat.permits(soldier,'ability','abilities:294'))
        self.assertTrue(cat.permits(squad,'ability','abilities:12741858'))
        self.assertTrue(cat.permits(squad,'ability','abilities:294'))
        self.assertIn(soldier,cat.inherited_abilities[(squad,'abilities:294')])


if __name__=='__main__':unittest.main()
