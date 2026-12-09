"""Public-map capture binding; all attacks retain the exact-visible guard."""
from dataclasses import replace
from . import predicted_commands_recovery_v21 as inherited
from . import predicted_commands_tech_v4 as typed
from .controlled_resources import validate_binding
from .player_view_v23 import require

submit=inherited.submit


def bind_prediction(prediction,frame,row,roles,vocabularies,blueprint_paths):
    if prediction['opcode']!=42:
        return inherited.bind_prediction(prediction,frame,row,roles,vocabularies,blueprint_paths)
    validate_binding(row['own_auxiliary'],roles['model_player_id'])
    require(prediction['target_kind']==2,'capture must target entity')
    index=prediction['target'];actor=prediction['actor']
    require(type(index)is int and 0<=index<len(frame['keys']) and bool(frame['present'][index]),'capture target index')
    key=tuple(frame['keys'][index]);point=frame.get('public_point_bindings',{}).get(key[1])
    require(key[0]=='entity' and point is not None,'capture target is not a public strategic point')
    native=row['own_auxiliary']['player_information']['domains']['player_view_v23']['public_points']
    require(any(p['runtime_entity_id']==key[1] and p['position']==point['position'] and p['kind']==point['kind'] for p in native),
        'public capture target lacks same-frame native binding')
    require(type(actor)is int and 0<=actor<len(frame['keys']) and frame['actor_types'][actor]==2,'capture OWN actor')
    canonical,decoder=typed.protocol();context=typed.context_for(row,roles,blueprint_paths)
    # Extend only this capture compilation with an explicitly public point.
    # This context cannot escape to attack/garrison or another command route.
    capture_context=replace(context,visible_entities=context.visible_entities|frozenset([key[1]]))
    action=decoder.decode_policy_action(opcode=42,player_id=context.player_id,actor_kind='squad',
        actor_id=frame['keys'][actor][1],target_kind='entity',target_id=key[1],queued=bool(prediction['queue']),
        count=1,movement_variant='move')
    command,fields=canonical.compile_action(action,capture_context)
    return action,capture_context,dict(opcode=42,transport=command,fields=fields,
        public_point=point,exact_visible_enemy_required_for_attack=True,native_effect_verified=False)
