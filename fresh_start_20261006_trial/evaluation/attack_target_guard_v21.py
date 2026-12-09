"""Independent raw-frame ownership guard before normal direct-attack transport."""
from .controlled_resources import require


def verify_attack_target(prediction, frame, row, roles):
    require(prediction['opcode']==43,'direct attack guard opcode')
    kind,index=prediction['target_kind'],prediction['target']
    require(kind in (2,3) and type(index) is int and 0<=index<len(frame['keys']) and bool(frame['present'][index]),'direct attack pointer shape/type')
    key=tuple(frame['keys'][index]);actor=tuple(frame['keys'][prediction['actor']])
    require(key[0]==('squad' if kind==3 else 'entity') and key!=actor,'direct attack target kind or self')
    owner,enemy=roles['model_player_id'],roles['enemy_player_id']
    require(owner!=enemy and roles['model_team']!=roles['enemy_team'],'direct attack actual enemy roles')
    aux=row['own_auxiliary'];ident=int(key[1])
    if kind==3:
        require(ident not in {s['id'] for s in aux['squads']},'direct attack OWN squad')
        matches=[s for s in aux['visible_squads'] if s['id']==ident]
        require(len(matches)==1 and matches[0]['owner_id']==enemy and bool(matches[0]['visible_entity_ids']),'direct attack squad not exact visible enemy')
    else:
        matches=[e for e in row['entities'] if e['id']==ident]
        require(len(matches)==1 and matches[0]['owner_id']==enemy and matches[0]['visible'] is True
                and ident in aux['visible_entity_ids'],'direct attack entity not exact visible enemy')
    require(frame['sample']==row['world_ticks'] and frame['complete']==row['sample_completed_world_ticks'],'direct attack frame binding')
    return dict(schema='native_frame_enemy_attack_v21',target_key=list(key),actor_key=list(actor),
                actual_target_owner=enemy,actual_model_owner=owner,world_ticks=row['world_ticks'],
                sample_completed_world_ticks=row['sample_completed_world_ticks'],exact_visible=True,self_or_friendly=False)
