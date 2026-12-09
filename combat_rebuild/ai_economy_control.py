"""Bounded diagnostic: unchanged standard AI, no local-player switch or selection.

This is not full-input training data and never supplies tactical commands.
"""
from . import ai_runtime as runtime
from .compact import write_json,encode,W
from types import SimpleNamespace
import json,os,time

class Complete(Exception):pass

def run():
    runtime.ROOT=runtime.DATA/'diagnostics/combat_rebuild_20261016/no_selection_control'
    out=runtime.ROOT/'lane_06/episode_001';assert not out.exists()
    native=json.loads((runtime.CODE/'native_live_ui_candidate_v102/DIAGNOSTIC_NATIVE.json').read_bytes())
    report=dict(pid=os.getpid(),started=time.time(),diagnostic_only=True,training_sample=False,
        local_player_switch=False,ordinary_selection=False,tactical_commands=0,requested_speed=16)
    b=None;seen_buildings=set();seen_squads=set();last_game=-100
    try:
        with runtime.open_ai_match(SimpleNamespace(output=out,speed=16,lane=6,candidate=native)) as b:
            report['roles']=b['roles'];start=time.monotonic()
            while time.monotonic()-start<420:
                result=b['poll'](.5);row=b['sampler'].last_completed_state_row
                if row:
                    aux=row['own_auxiliary'];d=aux['player_information']['domains'];game=aux['game_time']
                    seen_buildings.update(x['blueprint'] for x in d['player_view_v23']['own_buildings'])
                    seen_squads.update(x['blueprint'] for x in d['own_production']['squads'])
                    report.update(game_seconds=game,buildings=sorted(seen_buildings),squads=sorted(seen_squads),
                        resources=aux['resources'],updated=time.time())
                    if game-last_game>=10:
                        with (out/'CONTROL_CALLBACKS.jsonl').open('ab') as stream:stream.write(encode(row)+b'\n')
                        last_game=game;write_json(out/'PROGRESS.json',report)
                    tech=seen_buildings.intersection({'barracks_mp','weapon_support_center_mp','tank_building_mp','tank_depot_mp'})
                    if tech:report['technology_observed']=sorted(tech);raise Complete('technology building observed')
                    if game>=1200:raise Complete('20 game minute diagnostic boundary')
                if result.terminal:report['natural_terminal']=True;break
            else:raise Complete('bounded wall time diagnostic boundary')
    except Complete as e:report['diagnostic_boundary']=str(e)
    finally:
        if b:report['cleanup']=b['cleanup']
        report['finished']=time.time();write_json(out/'RESULT.json',report)

if __name__=='__main__':run()
