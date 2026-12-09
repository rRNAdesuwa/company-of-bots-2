"""Read one current bootstrap-bound role receipt; never launch or restart."""
from __future__ import annotations


def initial_roles(adapter, session, bootstrap):
    from .native_match_bc_v2_sampling import fresh_observer
    from .predicted_commands_bc_v2 import verify_roles

    expected = adapter._observer_token(adapter._state(session))
    accepted = bootstrap.accepted
    receipt = accepted.get('session_observer') if isinstance(accepted, dict) else None
    if (not isinstance(expected, str) or not expected or not isinstance(receipt, dict)
            or receipt.get('token') != expected):
        raise RuntimeError('bootstrap role receipt token differs from original current episode')
    observer = fresh_observer(adapter, session, expected_token=expected)
    if adapter._observer_token(adapter._state(session)) != expected:
        raise RuntimeError('current episode changed during initial role receipt read')
    return verify_roles(observer.players)
