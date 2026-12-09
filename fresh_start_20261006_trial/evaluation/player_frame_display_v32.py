"""Display identity frame successor; public objectives retain reserved slots."""
import copy
import importlib.util
from pathlib import Path
import zlib
import numpy as np
from .controlled_resources import validate_binding
from .player_view_v23 import require,player_entities
from .player_display_v23 import world_entity

SOURCE=Path(__file__).resolve().parents[2]/'fresh_start_20261004/learner/prepare.py'
_prepare=None


def encode_frame(row,owner,tokens,*,view):
    global _prepare
    validate_binding(row['own_auxiliary'],owner)
    if _prepare is None:
        spec=importlib.util.spec_from_file_location('player_frame_v23_retained_prepare',SOURCE)
        _prepare=importlib.util.module_from_spec(spec);spec.loader.exec_module(_prepare)
    # Filter before the retained encoder computes OWN centre/counts, sorting
    # and truncation. A post-encoding mask would still leak helper geometry.
    rendered=dict(row,entities=[e for e in player_entities(row,view['own_ui_status']) if world_entity(e)])
    # Filter by the original authenticated display permission first. Only
    # then replace names before retained sorting, truncation and blueprint
    # buckets. Opaque action keys remain bound to original runtime IDs.
    from .player_display_identity_v32 import identity
    rendered=dict(rendered,entities=[dict(e,blueprint=identity(e.get('blueprint')))
                                     for e in rendered['entities']])
    frame=_prepare.encode_frame(rendered,owner,tokens,alignment_revision=_prepare.STRICT_ALIGNMENT)
    require(frame is not None,'player-view completed frame unavailable')
    frame=copy.deepcopy(frame)
    # Absolute raw engine HP, especially unselectable environment HP, is not
    # UI evidence. The native UI-bar domain supplies admitted health below.
    frame['features'][:,7:9]=0
    frame['scalar'][14:16]=0  # callback latency/overflow diagnostics are not HUD
    statuses={('squad',s['id']):s for s in view['own_ui_status']+view['visible_ui_status']}
    statuses.update({('entity',e['actor_id']):e for e in view['own_production']['items']})
    for i,key in enumerate(frame['keys']):
        status=statuses.get(tuple(key),{})
        if status.get('ui_health_fraction') is not None:
            frame['features'][i,7:9]=(status['ui_health_fraction'],1)
    points=[p for p in view['public_map_points'] if p['runtime_entity_id'] is not None]
    ids={p['runtime_entity_id'] for p in points}
    require(len(ids)==len(points),'duplicate public runtime identity')
    # Already present public points are moved into this dedicated block too.
    keep=[i for i,key in enumerate(frame['keys']) if not (key[0]=='entity' and key[1] in ids)]
    capacity=tokens-len(points)
    require(capacity>0,'public objective capacity')
    # Evict scenery first, never a proved-own controlled actor.
    require(all(frame['actor_types'][i]<0 for i in keep[capacity:]),'public-map reserve would evict an OWN actor')
    keep=keep[:capacity]
    keys=[frame['keys'][i] for i in keep]
    for name in ('features','blueprints','present','actor_types'):
        old=frame[name].copy();frame[name].fill(-1 if name=='actor_types' else 0)
        frame[name][:len(keep)]=old[keep]
    for p in points:
        i=len(keys);keys.append(('entity',p['runtime_entity_id']))
        f=frame['features'][i];f[:2]=np.asarray(p['position'])/256;f[3]=1
        f[4]=p.get('current_owner_id')==owner
        # Public enemy territory is not an exact-visible attack target.
        f[6]=0
        f[15:18]=(p['kind']=='victory',p['kind']=='fuel',p['kind']=='munition')
        frame['blueprints'][i]=1+zlib.crc32(('public_map_point/'+p['kind']).encode())%65535
        frame['present'][i]=True
    frame['keys']=keys
    frame['public_point_bindings']={p['runtime_entity_id']:p for p in points}
    frame['player_view']=view
    frame['public_map_action_coverage']=dict(catalog_points=21,native_bound_points=len(points),
        bound_victory_points=sum(p['kind']=='victory' for p in points),native_bound_points_dropped=0)
    return frame
