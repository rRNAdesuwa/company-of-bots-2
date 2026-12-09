"""Bounded, explicitly scripted paid-action diagnostic. Never a model test.

Uses normal resources, one AI-disabled player and the existing easy-AI test
backend. Demonstrations are collected separately in standard-v-standard games.
"""
from .compact import W,write_json,encode
from .actions import bind
from .catalogue import ArmyCatalogue
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import json
import os
import time
import traceback
from .backend import open_match
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import submit,verify_roles
from fresh_start_20261006_trial.evaluation.native_match_bc_v2_sampling import fresh_observer

OUT=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/human_input_v68/diagnostics/combat_rebuild_20261016/paid_transport_probe')


def run(output=OUT):
    assert not output.exists(),'fresh diagnostic only'
    output.mkdir(parents=True); cat=ArmyCatalogue(); b=None; report=dict(started=time.time(),pid=os.getpid(),
        scripted_transport_diagnostic=True,learned_policy=False,training_sample=False,
        synthetic_resource_grants=False,formal_test_game=False,budget_seconds_after_start=180,
        actions=[],effect_evidence={})
    args=SimpleNamespace(speed=16,lane=1,output=output,
        native_ready=W/'fresh_start_20261006_trial/native_model_ui_candidate_v110/DIAGNOSTIC_NATIVE.json',
        diagnostic=True,release_receipt=None,commander_mode='ordinary_available',collection_only=False,
        takeover_candidate=False,takeover_dev=False,
        collector='fresh_start_20261006_trial.evaluation.human_native_collector_model_v112:create_collector')
    try:
        with open_match(args) as b:
            channel=b['attachment']['channel']; observer=fresh_observer(b['adapter'],b['session'],expected_token=channel.expected_session_token)
            roles=verify_roles(observer.players); report['actual_players']=observer.players
            assert roles==b['roles']; own=next(p for p in observer.players if p['player_id']==roles['model_player_id'])
            assert own['ai_enabled'] is False and own['human'] is True
            collector=b['source_factory']; start=time.monotonic();sent={};initial_squads=None;initial_entities=None
            def send(key,decision,row):
                action,context,transport=bind(decision,row,roles,cat.symbols)
                ack=submit(channel,action,context)
                event=dict(key=key,at=time.time(),prior_tick=row['sample_completed_world_ticks'],action=asdict(action),
                    transport=transport,ack=ack,prior_resources=row['own_auxiliary']['resources'],effect_verified=False)
                report['actions'].append(event);sent[key]=event
                write_json(output/'PROGRESS.json',report)
            while time.monotonic()-start<180:
                row=collector.sample(); aux=row['own_auxiliary']; domains=aux['player_information']['domains']
                production=domains['own_production'];tech=domains['own_technology'];res=aux['resources']
                with (output/'CALLBACKS.jsonl').open('ab') as f:f.write(encode(row)+b'\n')
                if initial_squads is None:
                    initial_squads={s['id'] for s in production['squads']};initial_entities={e['id'] for e in row['entities']}
                buildings=domains['player_view_v23']['own_buildings']
                hq=next(x['actor_id'] for x in buildings if x['blueprint']=='hq_mp')
                proposals=[x for x in tech['proposals'] if x.get('legal') is True and x['blueprint']=='weapon_support_center_mp']
                if 'build' not in sent and proposals:
                    p=proposals[0];send('build',dict(opcode=79,actor_id=p['actor_id'],target_kind='position',
                        position=[p['position'][0],0.,p['position'][1]],direction_bin=0,queued=False,argument_symbol='ebps:1622'),row)
                    continue
                if 'conscript' not in sent and res['manpower']>=240:
                    send('conscript',dict(opcode=3,actor_id=hq,target_kind='none',argument_symbol='sbps:108',queued=False),row);continue
                if 'research' not in sent and res['manpower']>=150 and res['fuel']>=15:
                    send('research',dict(opcode=15,actor_id=hq,target_kind='none',argument_symbol='upgrade:2031776',queued=False),row);continue
                conscripts=[s for s in production['squads'] if s['blueprint']=='conscript_squad_mp' and s['id'] not in initial_squads]
                if conscripts:report['effect_evidence']['new_conscript_squad']=[s['id'] for s in conscripts]
                built=[e for e in row['entities'] if e['id'] not in initial_entities and 'weapon_support_center_mp' in e.get('blueprint','')]
                if built:report['effect_evidence']['new_technology_building']=[e['id'] for e in built]
                # Actual normal queues expose research progress; retain the exact
                # subsequent row rather than equating ACK with an unlock.
                for building in buildings:
                    if 'hq_grenade_package_mp' in json.dumps(building.get('queue',[])):
                        report['effect_evidence']['research_queue']=building
                cands=[p for p in production['candidates'] if p['symbol']=='sbps:112']
                if 'maxim' not in sent and cands and res['manpower']>=260:
                    send('maxim',dict(opcode=3,actor_id=cands[0]['actor_id'],target_kind='none',argument_symbol='sbps:112',queued=False),row);continue
                maxim=[s for s in production['squads'] if s['blueprint']=='maxim_heavy_machine_gun_squad_mp' and s['id'] not in initial_squads]
                if maxim:report['effect_evidence']['new_maxim_squad']=[s['id'] for s in maxim]
                if 'molotov' not in sent and 'research' in sent and conscripts and res['munition']>=20:
                    # Allow actual research time; this is not a trained decision.
                    if row['sample_completed_world_ticks']-sent['research']['prior_tick']>8*40:
                        members=next(s['entity_ids'] for s in aux['squads'] if s['id']==conscripts[0]['id'])
                        actor=next((e for e in row['entities'] if e['id'] in members and 'conscript_soldier' in e.get('blueprint','')),None)
                        if actor:
                            x=actor.get('x');z=actor.get('z')
                            assert x is not None and z is not None
                            available=channel.checked('FULL_SQUAD_ABILITY_AVAILABLE',player_index=roles['model_player_index'],
                                squad_id=conscripts[0]['id'],blueprint='conscript_molotov_cocktail_mp')
                            report['molotov_squad_availability']=asdict(available)
                            assert 'has_ability=1' in available.message,'real squad Molotov capability not confirmed'
                            send('molotov',dict(opcode=48,actor_id=conscripts[0]['id'],target_kind='position',
                                position=[x+6.,0.,z+6.],argument_symbol='abilities:294',queued=False),row);continue
                if 'molotov' in sent and res['munition']<sent['molotov']['prior_resources']['munition']-15:
                    report['effect_evidence']['molotov_munitions_deducted']=dict(before=sent['molotov']['prior_resources']['munition'],after=res['munition'],
                        callback_tick=row['sample_completed_world_ticks'],damage_to_enemy_not_proved=True)
                report['latest_game_time']=aux['game_time']; report['updated']=time.time()
                write_json(output/'PROGRESS.json',report)
                if 'molotov_munitions_deducted' in report['effect_evidence'] and 'new_conscript_squad' in report['effect_evidence'] and 'new_technology_building' in report['effect_evidence']:
                    report['bounded_mechanism_checks_passed']=True;break
                time.sleep(.3)
            report.setdefault('bounded_mechanism_checks_passed',False)
    except BaseException as e:
        report.update(failure=type(e).__name__+': '+str(e),traceback=traceback.format_exc());raise
    finally:
        if b is not None:report['cleanup']=b['cleanup']
        report['finished']=time.time();write_json(output/'RESULT.json',report)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)
