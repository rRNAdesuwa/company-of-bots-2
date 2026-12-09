"""All calibrated typed actions, with learned parameters and explicit unknowns.

No tactical choice or fixed technology order is made in this module. The engine
still decides actual execution; an ACK alone does not prove the action's effect.
"""
import math
from fresh_start_20261006_trial.evaluation.predicted_commands_tech_v4 import protocol, context_for

CANONICAL, DECODER = protocol()
OPS = DECODER.POLICY_OPCODES
KINDS = ('none','position','entity','squad')
ARGUMENTS = {3:'sbps', 5:('sbps','upgrade'), 13:'abilities', 15:'upgrade',
             45:'upgrade', 46:('sbps','upgrade'), 48:'abilities', 79:'ebps',
             86:'abilities', 89:'upgrade'}
MOVEMENT = ('move','reverse','move_facing','reverse_facing')
REQUIRED_CORE = {'produce','construct','entity_upgrade','squad_upgrade', 'player_upgrade',
                 'attack_move','attack_entity','attack_squad','capture','reinforce','retreat',
                 'squad_ability_position','squad_ability_entity','squad_ability_squad',
                 'squad_ability_none','entity_ability_position','player_ability_position'}

def bind(decision, row, roles, blueprint_paths):
    """Compile an explicit actor/target/argument decision; never substitute it."""
    context = context_for(row, roles, blueprint_paths)
    op = decision['opcode']
    if type(op) is not int or op not in OPS: raise ValueError('unknown opcode')
    actor_kind = DECODER.actor_kind_for_opcode(op)
    actor = decision['actor_id']
    if type(actor) is not int: raise ValueError('actor identity must be integer')
    target_kind = decision['target_kind']
    if target_kind not in DECODER.target_options(op): raise ValueError('target type not supported')
    symbol = decision.get('argument_symbol')
    if op in ARGUMENTS:
        kinds = ARGUMENTS[op]; kinds = (kinds,) if isinstance(kinds,str) else kinds
        if not isinstance(symbol,str) or symbol.split(':')[0] not in kinds:
            raise ValueError('argument namespace missing or wrong')
    elif symbol is not None: raise ValueError('unexpected blueprint argument')
    pos = decision.get('position')
    if target_kind == 'position':
        if not isinstance(pos,(tuple,list)) or len(pos) != 3 or not all(math.isfinite(float(v)) for v in pos):
            raise ValueError('missing finite world position')
    elif pos is not None: raise ValueError('unexpected world position')
    # The direction, queue index, reverse variant and reinforcement count are
    # supplied explicitly. Missing required values are never completed by rules.
    if op == 38 and 'movement_variant' not in decision: raise ValueError('missing movement variant')
    if op == 44 and 'count' not in decision: raise ValueError('missing reinforcement count')
    if op in (5,46) and 'queue_index' not in decision: raise ValueError('missing queue index')
    if 'queued' not in decision or type(decision['queued']) is not bool: raise ValueError('missing queue semantics')
    action = DECODER.decode_policy_action(opcode=op,player_id=context.player_id,actor_kind=actor_kind,
        actor_id=actor,target_kind=target_kind,target_id=decision.get('target_id'),position=pos,
        blueprint_symbol=symbol,direction_bin=decision.get('direction_bin'),queued=decision['queued'],
        count=decision.get('count',1),queue_index=decision.get('queue_index'),
        movement_variant=decision.get('movement_variant','move'))
    transport, fields = CANONICAL.compile_action(action,context)
    return action, context, dict(transport=transport,fields=fields,opcode=op,effect_verified=False)

def demonstrated_parameters(label):
    """Use only calibrated replay fields; retain unsupported parameters as errors."""
    p = label['parameters']; op = label['opcode']; kind = p['target_kind']
    if op not in OPS or kind not in DECODER.target_options(op): raise ValueError('unregistered typed replay variant')
    d = dict(opcode=op,actor_id=label['actor_id'],target_kind=kind,
             argument_symbol=p.get('argument_symbol'),target_id=p.get('target_id'),position=p.get('target_position'))
    no_queue = op in (3,5,11,15,39,44,45,46,86,89)
    if no_queue: d['queued'] = False  # This native route has no queue modifier.
    elif p.get('queue_modifier_calibrated') and type(p.get('queued')) is bool: d['queued']=p['queued']
    else: raise ValueError('queue parameter unknown')
    if op == 38:
        if kind == 'squad': d['movement_variant']='move'
        elif not p.get('movement_modifier_calibrated'): raise ValueError('movement variant unknown')
        else: d['movement_variant']=MOVEMENT[2*int(p['movement_direction_present'])+int(p['movement_reverse'])]
    direction = p.get('direction_point'); position = p.get('target_position')
    if direction is not None:
        if position is None: raise ValueError('direction lacks source position')
        dx,dz=direction[0]-position[0],direction[2]-position[2]
        if math.hypot(dx,dz)<1e-6: raise ValueError('direction degenerate')
        d['direction_bin']=int((math.atan2(dz,dx)%(2*math.pi))/(2*math.pi)*32)%32
    if op == 79:
        if 'direction_bin' not in d: raise ValueError('construction facing unknown')
        builders=p.get('builder_squad_ids',[])
        if builders != [label['actor_id']]: raise ValueError('multi-builder group needs group decoder')
    if op == 44:
        # Replay decoder has not yet proved the requested count. Do not invent 1.
        if type(p.get('count')) is not int: raise ValueError('reinforcement count unknown')
        d['count']=p['count']
    if op in (5,46):
        if type(p.get('queue_index')) is not int: raise ValueError('queue index unknown')
        d['queue_index']=p['queue_index']
    return d
