"""Bind sampled production categories to building or commander-call-in transport.

The sampled PPO opcode stays 3; commander production categories resolve to the
existing player-ability position route with explicit native observation proof.
"""
import math
from . import predicted_commands_tech_v4 as base
from .controlled_resources import require
from .production_recovery_v1 import observation
from .attack_target_guard_v21 import verify_attack_target

submit = base.submit
verify_roles = base.verify_roles


def bind_prediction(prediction, frame, row, roles, vocabularies, blueprint_paths):
    if prediction['opcode'] != 3:
        audit=verify_attack_target(prediction,frame,row,roles) if prediction['opcode']==43 else None
        action,context,bound=base.bind_prediction(prediction,frame,row,roles,vocabularies,blueprint_paths)
        return action,context,dict(bound,attack_target_audit=audit) if audit is not None else bound
    candidate=frame.get('production_selected')
    require(isinstance(candidate,dict),'production selection evidence missing')
    domain=observation(row,roles['model_player_id'])
    require(candidate in domain['candidates'],'production candidate not in same native completed frame')
    actor=prediction['actor']
    require(type(actor) is int and 0<=actor<len(frame['keys']) and bool(frame['present'][actor])
            and frame['actor_types'][actor]==1
            and tuple(frame['keys'][actor])==('entity',candidate['actor_id']), 'production actor binding')
    require(vocabularies['production'].get(candidate['symbol'])==prediction['production'], 'production symbol differs from sampled category')
    if candidate['kind']=='building':
        action,context,bound=base.bind_prediction(prediction,frame,row,roles,vocabularies,blueprint_paths)
        return action,context,dict(bound,production_candidate=candidate,
                                   sampled_opcode=3,resolved_opcode=3,production_probability_trained=True)
    require(candidate['kind']=='callin','unknown production route')
    canonical,decoder=base.protocol()
    context=base.context_for(row,roles,blueprint_paths)
    symbol=candidate['ability_symbol']
    require(symbol in context.blueprint_paths and symbol.startswith('abilities:'),'call-in blueprint binding')
    position=candidate['position']
    require(isinstance(position,list) and len(position)==2 and all(type(x) in (int,float) and math.isfinite(x) for x in position), 'call-in position binding')
    action=decoder.decode_policy_action(opcode=86,player_id=context.player_id,
        actor_kind='player',actor_id=context.player_id,target_kind='position',
        position=(float(position[0]),0.,float(position[1])),blueprint_symbol=symbol,
        queued=False,count=1,movement_variant='move')
    command,fields=canonical.compile_action(action,context)
    return action,context,dict(opcode=86,sampled_opcode=3,resolved_opcode=86,transport=command,fields=fields,
        production_candidate=candidate,production_probability_trained=True,
        deterministic_transport_resolution=True,native_effect_verified=False)
