"""Native terminal validation for an explicitly enabled human-origin AI owner.

Reuse every existing PID/token/clock/pending/winner check in a function-local
copy. The controlled-player module and all of its other consumers stay strict.
"""
from types import FunctionType

from . import human_terminal_boundary_v79 as original
from .collection_resources_v84 import CaptureContext

require = original.require


def collection_roles_equal(players, baseline, roles, context):
    require(isinstance(context, CaptureContext) and context.phase == 'collecting'
            and context.enable_ack_sequence > 0 and context.enable_after_tick >= 0,
            'collection terminal lacks explicit native-AI activation context')
    require(roles['model_player_id'] == context.owner and roles['model_player_index'] == context.player_index,
            'collection terminal owner differs from initial context')
    old = {p['player_id']:p for p in baseline}; current = {p['player_id']:p for p in players}
    expected = {roles['model_player_id'], roles['enemy_player_id']}
    require(len(players) == len(baseline) == 2 and set(old) == set(current) == expected,
            'collection terminal real two-player roster changed')
    require(all(current[key].get(field) == old[key].get(field)
                for key in old for field in original.IDENTITY_FIELDS), 'collection terminal roster identity changed')
    own = current[context.owner]; enemy = current[roles['enemy_player_id']]
    require(own.get('index') == context.player_index and own.get('race') == 'soviet'
            and own.get('human') is True and own.get('ai_is_ai_player') is False
            and own.get('ai_enabled') is True and own.get('embedded_observer_sanitized') is not True
            and own.get('team_zero_based') == roles['model_team']-1,
            'collection terminal actual human-origin AI owner changed')
    require(enemy.get('human') is False and enemy.get('ai_is_ai_player') is True
            and enemy.get('ai_enabled') is True and enemy.get('difficulty_applied') is True
            and enemy.get('ai_difficulty') == 0 and enemy.get('embedded_observer_sanitized') is not True
            and enemy.get('team_zero_based') == roles['enemy_team']-1
            and roles['model_team'] != roles['enemy_team'], 'collection terminal ordinary enemy role changed')


def boundary_verifier(context):
    function = original.verify_controlled_boundary
    def roles_equal(players, baseline, roles):
        return collection_roles_equal(players, baseline, roles, context)
    scoped = FunctionType(function.__code__, dict(function.__globals__, _roles_equal=roles_equal),
                          function.__name__, function.__defaults__, function.__closure__)
    scoped.__kwdefaults__ = function.__kwdefaults__
    def verify(**kwargs):
        require(kwargs['session'].pid == context.pid and kwargs['token'] == context.episode
                and kwargs['session'].create_time == context.create_time,
                'collection terminal native lifetime differs from activation context')
        require(kwargs['native_tick'] >= context.enable_after_tick, 'collection terminal predates AI activation')
        result = scoped(**kwargs)
        result['schema'] = 'human_origin_native_ai_terminal_boundary_v84'
        result.pop('controlled_owner_role_adaptation')
        result['collection_owner_role_adaptation'] = True
        result['actual_role_flags_rewritten'] = False
        result['activation_ack_sequence'] = context.enable_ack_sequence
        return result
    return verify


def resolve_terminal(bound, poll=None, boundary=None, stop_event=None):
    require(stop_event is not None, 'collection terminal requires caller stop event')
    context = bound.get('collection_context')
    require(isinstance(context, CaptureContext), 'explicit collection context required')
    baseline = bound.get('collection_initial_observer')
    require(baseline is not None and baseline.token == context.episode,
            'collection terminal requires the real post-enable observer baseline')
    collection_roles_equal(baseline.players, baseline.players, bound['roles'], context)
    function = original.resolve_terminal
    scoped = FunctionType(function.__code__, dict(function.__globals__,
        verify_controlled_boundary=boundary_verifier(context)), function.__name__,
        function.__defaults__, function.__closure__)
    scoped.__kwdefaults__ = function.__kwdefaults__
    result, observer, receipt = scoped(adapter=bound['adapter'], session=bound['session'],
        request=bound['request'], episode=1, stop_event=stop_event,
        sampler=bound['attachment']['sampler'], token=context.episode, roles=bound['roles'],
        initial_observer=baseline, poll=poll, boundary=boundary)
    receipt['schema'] = 'human_origin_native_ai_terminal_resolution_v84'
    receipt['collection_only'] = True
    receipt['actual_role_flags_rewritten'] = False
    return result, observer, receipt
