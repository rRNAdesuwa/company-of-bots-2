"""Causal player-view projection; a successor candidate, not a V21 patch.

Only an authenticated controlled-player ACK, exact visible entities, public
map assets and this episode's prior observations may contribute. Diagnostic
world state, battle counters, enemy inventory and arbitrary new fields cannot.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from .controlled_resources import validate_binding
from .player_display_v23 import profile, world_entity, selectable_entity

SCHEMA = 'causal_player_view_v23'
NATIVE_SCHEMA = 'native_player_view_v23'
MAP_NAMES = {'across_the_rhine_2v2', '4p_across_the_rhine', 'scenarios/mp/4p_across_the_rhine',
             r'DATA:scenarios\mp\4p_across_the_rhine\4p_across_the_rhine'}
T = Path(__file__).resolve().parents[1]
WS = T.parent
POINTS = T/'audit/PUBLIC_MAP_POINTS_ACROSS_RHINE_V2_1791225787057557100.json'
POINT_SHA = '83ff87ebb1e9bfac257bf52f2261fdbe6715c1d891d0e218c28f7e7e0367bc9b'
SCENE = WS/'audit/player_view_20261011/INITIAL_RENDER_SCENE.json'
INITIAL_ENTITIES = WS/'audit/player_view_20261011/INITIAL_ENTITY_RENDER_CANDIDATE.json'
INITIAL_ENTITIES_SHA = 'b591341fe2b8e2f0c5cafd70287eabf96f3ff37c0ca51e44c3fb6e60f5d643d2'


def require(value, why):
    if not value: raise ValueError(why)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def number(value):
    return type(value) in (int,float) and math.isfinite(value)


def take(record, names):
    """Explicit allowlist; future fields do not silently enter the network."""
    return {key:copy.deepcopy(record[key]) for key in names if key in record}


ENTITY_FIELDS = ('id','blueprint','kind','owner_id','x','y','z','is_building','is_vehicle','is_infantry')
OWN_STATUS = ('id','blueprint','ui_health_fraction','veterancy_rank',
              'cover_level','suppressed','pinned','retreating','reinforcing','moving',
              'attacking','under_attack','has_active_command','active_command','has_destination',
              'destination','heading','in_building','in_vehicle','hold_entity_id','hold_squad_id',
              'holder',
              'camouflaged','upgrading','queue','idle')
# Internal slot items can include dummy weapons and invisible implementation
# effects. An archive icon or a getter request is not a display permission.
# Conditional XP/cooldown/weapon/critical/temperature/cost/notification fields
# enter through the ordinary RGB backbuffer until their actual UI gates and
# displayed values have been independently bound. Do not pre-authorize future
# native fields merely because an OWN object exposes a similarly named getter.
# The unpacked portrait has a separate rankVisible gate. Until that native UI
# gate is read back, foreign rank enters only if it is actually rendered in RGB.
ENEMY_STATUS = ('id','blueprint','ui_health_fraction')
QUEUE_FIELDS = ('index','blueprint','kind','progress')
ABILITY_FIELDS = ('blueprint','visible','enabled','available','cost','cooldown_remaining',
                  'cooldown_total','active','requirements_displayed')


class MapKnowledge:
    def __init__(self, map_name):
        require(map_name in MAP_NAMES, 'map-specific public knowledge not proved for this map')
        raw=POINTS.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==POINT_SHA, 'public point catalog changed')
        catalog=json.loads(raw)
        require(catalog['map']=='4p_across_the_rhine' and len(catalog['points'])==21, 'public map point identity')
        self.points=[]
        for p in catalog['points']:
            require(p.get('runtime_entity_id') is None and not p.get('current_ownership_available'), 'static point asserts current state')
            self.points.append(dict(key='map_point:'+str(p['catalog_ordinal']),kind=p['kind'],
                position=[p['map_x'],p['map_y']],knowledge='public_static_map',runtime_entity_id=None,
                current_owner_id=None,current_ownership_available=False))
        scene=json.loads(SCENE.read_bytes())
        require(scene['map']=='4p_across_the_rhine' and scene['schema']=='authored_initial_render_scene_v1','static scene identity')
        self.scenery=[]
        for node in scene['render_nodes']:
            if not node['policy_admissible']:continue
            require(node['knowledge']=='authored_initial_scene' and node['runtime_entity_id'] is None
                    and node['current_dynamic_state_available'] is False, 'scene current-state leak')
            self.scenery.append(take(node,('catalog_key','asset','transform','position','knowledge')))
        initial_raw=INITIAL_ENTITIES.read_bytes()
        require(hashlib.sha256(initial_raw).hexdigest()==INITIAL_ENTITIES_SHA,'initial environment display catalog changed')
        initial=json.loads(initial_raw)
        require(initial['map']=='4p_across_the_rhine','initial environment map identity')
        for node in initial['initial_environment']:
            require(node['knowledge']=='authored_initial_scene' and node['runtime_entity_id'] is None
                    and node['current_dynamic_state_available'] is False,'initial environment asserts current state')
            require(world_entity(node),'initial invisible helper admitted')
            self.scenery.append(take(node,('catalog_key','blueprint','asset','position','knowledge')))
        self.identity=dict(map='4p_across_the_rhine',points_sha256=POINT_SHA,
            initial_scene_sha256=hashlib.sha256(SCENE.read_bytes()).hexdigest(),
            initial_environment_sha256=INITIAL_ENTITIES_SHA)
        from .player_terrain_v23 import load
        self.terrain=load()[0]


def _queues(rows):
    return [take(q,QUEUE_FIELDS) for q in rows]


def _statuses(native, own_ids, enemy_ids):
    own=[];visible=[]
    for r in native.get('own_squads',[]):
        require(r['id'] in own_ids,'foreign squad in own UI status')
        v=take(r,OWN_STATUS)
        if 'holder' in v:
            holder=v['holder'];kind=holder.get('kind')
            require((kind=='building' and v.get('in_building') is True) or
                    (kind=='vehicle' and v.get('in_vehicle') is True),'holder without own occupancy')
            require(isinstance(holder.get('position'),list) and len(holder['position'])==2
                    and all(number(n) for n in holder['position']),'invalid own holder position')
            require(world_entity(holder),'invisible own holder not player world information')
            v['holder']=take(holder,('kind','blueprint','position'))
        for field in ('ui_health_fraction',):
            if field in v:require(number(v[field]) and 0<=v[field]<=1,'invalid UI health bar')
        if 'queue' in v:v['queue']=_queues(v['queue'])
        own.append(v)
    for r in native.get('visible_foreign_squads',[]):
        require(r['id'] in enemy_ids,'nonvisible enemy UI status')
        # Enemy XP progress, command/destination, queue, abilities and inventory
        # are intentionally not readable through this route.
        v=take(r,ENEMY_STATUS)
        if 'ui_health_fraction' in v:require(number(v['ui_health_fraction']) and 0<=v['ui_health_fraction']<=1,'invalid foreign UI health bar')
        visible.append(v)
    return own,visible


def player_entities(row,statuses):
    """OWN roster knowledge does not expose individual hidden garrison poses."""
    held={}
    members={s['id']:s['entity_ids'] for s in row['own_auxiliary']['squads']}
    for status in statuses:
        if status.get('in_building') is not True and status.get('in_vehicle') is not True:continue
        require(status['id'] in members and 'holder' in status,'own holder geometry unavailable')
        pos=status['holder']['position']
        for entity_id in members[status['id']]:held[entity_id]=pos
    output=[]
    for entity in row.get('entities',[]):
        if entity['id'] in held:
            entity=dict(entity);entity['x'],entity['z']=held[entity['id']]
            entity.pop('y',None)
            entity['position_knowledge']='known_own_holder_not_individual_pose'
        output.append(entity)
    return output


class PlayerView:
    def __init__(self, *, map_name, observer, episode_token, display_language=None):
        require(type(observer) is int and observer>0 and bool(episode_token),'episode identity required')
        self.map=MapKnowledge(map_name)
        self.observer=observer;self.token=episode_token
        require(display_language in (None,'english'),'unaudited player display language')
        self.display_language=display_language
        self.previous_tick=-1;self.previous_game=-1.;self.memory={}

    def project(self,row):
        aux=row.get('own_auxiliary');validate_binding(aux,self.observer)
        require(aux['resource_callback_token']==self.token,'player-view episode token mismatch')
        tick,complete=row.get('world_ticks'),row.get('sample_completed_world_ticks')
        require(type(tick) is int and type(complete) is int and complete>=tick>self.previous_tick,'noncausal/repeated player-view frame')
        game=aux['game_time'];require(number(game) and game>=self.previous_game,'player-view clock regression')
        visible_ids=set(aux['visible_entity_ids'])
        own_squads={s['id'] for s in aux['squads']}
        own_members={i for s in aux['squads'] for i in s['entity_ids']}
        foreign_squads={s['id'] for s in aux['visible_squads']}
        info=aux['player_information'];domains=info['domains']
        native=domains.get('player_view_v23',{})
        if native:
            require(native.get('schema')==NATIVE_SCHEMA and native.get('observer_player_id')==self.observer
                    and native.get('game_time')==game,'native UI domain binding')
        statuses,enemy_statuses=_statuses(native,own_squads,foreign_squads)
        current=[]
        minimap=[]
        for e in player_entities(row,statuses):
            require(type(e.get('id')) is int,'untyped current entity')
            own=e.get('owner_id')==self.observer or e['id'] in own_members
            if not own and e['id'] not in visible_ids:continue
            display=profile(e.get('blueprint'))
            # Map-only markers carry an icon and position, never an actor,
            # health bar, production queue or an invisible world object.
            if display['minimap_icon'] and not display['world_render']:
                minimap.append(dict(take(e,('id','blueprint','x','y','z')),
                    owner_relation='own' if own else 'visible_foreign',knowledge='minimap_icon'))
            if not display['world_render']:continue
            # Raw absolute environment HP includes unselectable trees/fences.
            # Being in render visibility does not make those engine values UI.
            # Health enters only through the verified native UI-bar getter.
            v=take(e,ENTITY_FIELDS);v['knowledge']='own_current' if own else 'exact_visible_current'
            if 'position_knowledge' in e:v['position_knowledge']=e['position_knowledge']
            current.append(v)
            if not own:self.memory[e['id']]=dict(observed=v,observed_at_game_time=game,observed_at_tick=tick)
        hud=dict(resources=copy.deepcopy(aux['resources']),income_rates=copy.deepcopy(aux['resource_income_rates']),
            population=take(aux['resource_population'],('available','used','cap')),game_time=game,
            public_vp=take(domains.get('public_vp',{}),('available','own_team_available','own_team_id','teams')))
        prod=domains.get('own_production',{})
        own_production=dict(available=prod.get('available',False),
            queues=[take(q,('actor_id','producer_blueprint','queue_size','building_progress')) for q in prod.get('queues',[])
                    if selectable_entity(dict(blueprint=q.get('producer_blueprint')))])
        # The old candidates contain nominal archive prices and necessary-
        # condition diagnostics, not proved current HUD modified prices.
        # New native UI readback is the only source of costs/availability.
        commander=take(prod.get('commander') or {},('command_points','blueprint',
            'activation_observed','guards_unlocked','hm120_unlocked','t34_85_unlocked','upgrades'))
        technology=domains.get('own_technology',{})
        own_technology=dict(available=technology.get('available',False),
            buildings=[take(b,('id','blueprint','position','progress','complete')) for b in technology.get('buildings',[])
                       if selectable_entity(b)],
            proposals=[take(p,('actor_id','blueprint','position','direction','legal')) for p in technology.get('proposals',[])])
        # All of these roots are controlled-player authenticated. Native battle
        # reward statistics and global observer diagnostics are NOT copied.
        positions={s['id']:s['position'] for s in aux['squads']}
        for status in statuses:
            if status.get('holder'):
                pos=status['holder']['position'];positions[status['id']]=[pos[0],None,pos[1]]
            status['position']=copy.deepcopy(positions[status['id']])
        for check in native.get('observed_position_checks',[]):
            old=self.memory.get(check.get('entity_id'))
            if old is None:continue
            prior=old['observed'];pos=check.get('position')
            require(check.get('observation')=='visible_location_without_exact_entity' and
                    check.get('death_proved') is False,'invalid empty-location inference')
            require(check.get('checked_at_game_time')==game and
                    number(check.get('observed_at_game_time')) and
                    check['observed_at_game_time']<=game and
                    isinstance(pos,list) and len(pos)==2 and
                    all(number(n) for n in pos),'noncausal empty-location check')
            # The native observer may have delivered additional callbacks
            # between model decisions. Do not adopt a location that this
            # projector never observed; keep its previous memory unknown.
            if (check['observed_at_game_time']!=old['observed_at_game_time'] or
                max(abs(pos[0]-prior['x']),abs(pos[1]-prior['z']))>.01):continue
            require(check['entity_id'] not in visible_ids,'empty-location check contradicts exact visibility')
            old.update(location_confirmation='visible_without_exact_entity',location_checked_at_game_time=game)
        past=[dict(entity_id=i,**copy.deepcopy(v),age_game_seconds=game-v['observed_at_game_time'],
                   knowledge='last_seen_not_current',current_state_available=False)
              for i,v in sorted(self.memory.items()) if i not in visible_ids]
        public_points=copy.deepcopy(self.map.points)
        by_key={p['key']:p for p in public_points}
        for p in native.get('public_points',[]):
            require(p['key'] in by_key,'unproved static point binding')
            old=by_key[p['key']]
            require(p['kind']==old['kind'] and len(p['position'])==2 and
                    max(abs(a-b) for a,b in zip(p['position'],old['position']))<=.5,'public point coordinate/type mismatch')
            require(p.get('current_ownership_available') is True and p.get('ownership_visibility')=='public_multiplayer_territory',
                    'point owner not public UI evidence')
            old.update(take(p,('runtime_entity_id','current_owner_id','current_team_id','current_ownership_available','sector_id')))
            if type(p.get('own_supply_available')) is bool:
                old['own_supply_available']=p['own_supply_available']
            if p.get('capture_progress_visible') is True:
                require(number(p.get('capture_progress')) and -1<=p['capture_progress']<=1,'capture progress UI range')
                old.update(capture_progress_visible=True,capture_progress=p['capture_progress'])
            else:
                old.update(capture_progress_visible=False,capture_progress=None)
        own_production['items']=[take(q,('actor_id','blueprint','queue','queue_size','ui_health_fraction'))
                                for q in native.get('own_buildings',[]) if selectable_entity(q)]
        own_production['menu']=[]  # current modified menu values: RGB only
        result=dict(schema=SCHEMA,observer_player_id=self.observer,episode_token=self.token,world_ticks=tick,
            completed_world_ticks=complete,game_time=game,map_identity=self.map.identity,
            public_map_points=public_points,initial_scenery=self.map.scenery,
            public_terrain=self.map.terrain,
            own_hud=hud,own_production=own_production,own_commander=commander,own_technology=own_technology,
            own_squads=[dict(take(s,('id','has_destination','destination')),position=copy.deepcopy(positions[s['id']]),
                member_count=len(s['entity_ids'])) for s in aux['squads']],
            own_ui_status=statuses,visible_ui_status=enemy_statuses,
            current_entities=current,minimap_markers=minimap,last_seen=past,
            visible_events=[],  # no unverified engine event feed; RGB only
            coverage=dict(native_ui_extension_available=bool(native),static_points=len(public_points),
                static_points_dropped=0,initial_scenery=len(self.map.scenery),
                all_player_visible_information_certified=False,
                unverified_domains=['conditional_unselected_UI','ability_cooldown_UI',
                    'weather_temperature_UI','unit_kill_counter_UI','event_UI','buildings_initial_runtime_render_binding']))
        from .player_display_templates_v23 import descriptions
        result['public_display_templates']=descriptions(result,language=self.display_language)
        self.previous_tick=tick;self.previous_game=game
        canonical(result)  # reject nonfinite or unserializable observations
        return result


def policy_domains(view):
    """The neural observation excludes provenance/control identifiers and QA."""
    require(view['schema']==SCHEMA,'player-view schema')
    return {k:view[k] for k in ('public_map_points','initial_scenery','public_terrain','own_hud','own_production','own_commander',
        'own_technology','own_squads','own_ui_status','visible_ui_status','current_entities','minimap_markers','last_seen','visible_events','public_display_templates')}


def require_complete_player_view_release(report):
    """No permissive fallback that silently calls a partial adapter complete."""
    for key in ('all_required_render_domains_native_verified','all_admitted_fields_enter_neural_input',
                'hidden_state_mutation_invariant','public_state_mutation_changes_input',
                'no_critical_map_truncation','canonical_cpu_live_parity','cached_cuda_ppo_parity',
                'all_old_model_adam_rng_claims_preserved','bounded_native_model_proof','cleanup_complete',
                'source_pin_closure_verified'):
        require(report.get(key) is True,'player-view release gate not proved: '+key)
    require(not report.get('unverified_domains'),'player-view release still has unverified render domains')
