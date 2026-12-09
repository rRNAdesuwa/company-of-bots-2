"""Untruncated, typed neural facts from the allowlisted causal player view.

World IDs, sequence/request tokens, source hashes and observer diagnostics are
binding metadata, never numerical features. Large scenes are processed in
chunks; they cannot evict public objectives or currently controlled actors.
"""
from __future__ import annotations
import hashlib
import math
import numpy as np
from .player_view_v23 import SCHEMA, canonical, digest, require, policy_domains

STATIC_DOMAINS=('public_map_points_static','initial_scenery','public_height_static','public_regions_static')
DOMAINS=('public_map_points_static','initial_scenery','public_height_static','public_regions_static','public_map_points_current','own_hud',
    'own_production','own_commander','own_technology','own_squads','own_ui_status',
    'visible_ui_status','current_entities','minimap_markers','last_seen','visible_events','public_display_templates')
BINDING_FIELDS={'id','entity_id','entity_ids','actor_id','owner_id','runtime_entity_id',
    'catalog_key','key','current_owner_id','current_team_id','sector_id','observed_at_tick',
    'hold_entity_id','hold_squad_id'}
_static_compiled={}


def relation(player,own,teams):
    if player is None:return 'neutral_or_unknown'
    if player==own:return 'own'
    return 'ally' if teams.get(player)==teams.get(own) and player in teams and own in teams else 'foreign'


def admitted_domains(view):
    require(view['schema']==SCHEMA,'causal view schema')
    data=policy_domains(view)
    # Team numbers are arbitrary session identifiers. Encode public tickets
    # relative to own team, never the implementation's numeric team IDs.
    own= view['observer_player_id'];vp=data['own_hud']['public_vp'];ownteam=vp.get('own_team_id')
    hud={k:v for k,v in data['own_hud'].items() if k!='public_vp'}
    hud['public_vp']=[dict(relation='own_team' if t.get('team_id')==ownteam else 'opposing_team',
        available=t.get('available',False),tickets=t.get('tickets')) for t in vp.get('teams',[])]
    static_points=[];current_points=[]
    for p in data['public_map_points']:
        static_points.append(dict(kind=p['kind'],position=p['position']))
        team=p.get('current_team_id')
        current_points.append(dict(kind=p['kind'],position=p['position'],
            ownership_available=p['current_ownership_available'],
            own_supply_available=p.get('own_supply_available'),
            capture_progress_visible=p.get('capture_progress_visible',False),
            capture_progress=p.get('capture_progress') if p.get('capture_progress_visible') else None,
            ownership=('unknown' if not p['current_ownership_available'] else 'neutral' if team is None
                else 'own_team' if team==ownteam else 'opposing_team')))
    entities=[]
    for e in data['current_entities']:
        r={k:v for k,v in e.items() if k not in BINDING_FIELDS}
        r['owner_relation']='own' if e.get('owner_id')==own else 'neutral' if e.get('owner_id') is None else 'foreign'
        entities.append(r)
    result=dict(data,public_map_points_static=static_points,public_map_points_current=current_points,
        own_hud=hud,current_entities=entities)
    result.pop('public_map_points')
    return result


def leaves(value,path=()):
    if isinstance(value,dict):
        for key in sorted(value):
            if key in BINDING_FIELDS:continue
            yield from leaves(value[key],(*path,key))
    elif isinstance(value,(list,tuple)):
        # No arbitrary limit. List length itself is player-visible only after
        # the causal projector has admitted the domain.
        yield (*path,'count'),len(value)
        for i,item in enumerate(value):yield from leaves(item,(*path,'item',str(i)))
    else:yield path,value


def feature(path,value):
    name='/'.join(path)
    h=hashlib.sha256(name.encode()).digest()
    f=np.zeros(24,np.float32)
    # A deterministic field identity is included in continuous channels as
    # well as its bucket, so embedding bucket collisions do not alias fields.
    f[8:24]=[(b-127.5)/127.5 for b in h[:16]]
    if value is None:f[2]=1
    elif type(value) is bool:f[3]=1;f[0]=float(value)
    elif type(value) in (int,float):
        require(math.isfinite(value),'nonfinite player fact')
        f[4]=1;f[0]=math.copysign(math.log1p(abs(value)),value)
    elif isinstance(value,str):
        f[5]=1
        v=hashlib.sha256(value.encode()).digest()
        # Field and categorical value jointly identify the symbol. Never use
        # source/episode hashes; these are semantic UI/asset strings only.
        f[1]=len(value)/128
        f[6]=int.from_bytes(v[:3],'little')/16777215
        f[7]=int.from_bytes(v[3:6],'little')/16777215
        h=hashlib.sha256((name+'='+value).encode()).digest()
    else:raise ValueError('unsupported player fact type '+str(type(value)))
    bp=1+int.from_bytes(h[:4],'little')%65535
    return f,bp


def compile_view(view):
    domains=admitted_domains(view);result={};receipts={}
    for domain in DOMAINS:
        if domain in ('public_height_static','public_regions_static'):
            from .player_terrain_v23 import load
            identity,encoded=load()
            require(domains['public_terrain']==identity,'terrain view/native proof binding')
            result[domain],receipts[domain]=encoded[domain]
            continue
        cache_key=(domain,digest(domains[domain])) if domain in STATIC_DOMAINS else None
        if cache_key in _static_compiled:
            result[domain],receipts[domain]=_static_compiled[cache_key]
            continue
        facts=list(leaves(domains[domain],(domain,)))
        encoded=[feature(path,value) for path,value in facts]
        features=np.stack([v[0] for v in encoded]) if encoded else np.empty((0,24),np.float32)
        blueprints=np.asarray([v[1] for v in encoded],np.int64)
        result[domain]=dict(features=features,blueprints=blueprints)
        receipts[domain]=dict(admitted_leaf_count=len(facts),encoded_leaf_count=len(features),
            dropped_leaf_count=0,semantic_sha256=digest(facts),
            neural_bytes_sha256=hashlib.sha256(features.tobytes()+blueprints.tobytes()).hexdigest())
        if cache_key is not None:
            features.flags.writeable=False;blueprints.flags.writeable=False
            if len(_static_compiled)>=8:_static_compiled.pop(next(iter(_static_compiled)))
            _static_compiled[cache_key]=(result[domain],receipts[domain])
    return result,dict(schema='player_view_neural_fact_receipt_v23',domains=receipts,
        all_admitted_leaves_encoded=True,source_binding_identifiers_not_features=True,
        all_player_visible_information_certified=False)
