"""Recoverable resource waits for continuous Standard-AI collection."""
from .collection_storage_policy_v20261026 import (
    MIN_FREE, START_FREE, INFLIGHT_RESERVE_PER_GAME, LANES,
)

MIN_AVAILABLE_RAM = 12 * 1024**3


def resource_gate(free_bytes, available_ram_bytes, active_games):
    if active_games < 0:
        raise ValueError('active game count must be nonnegative')
    required_free = max(
        MIN_FREE + INFLIGHT_RESERVE_PER_GAME * (active_games + 1),
        START_FREE if active_games == 0 else 0,
    )
    disk_wait = free_bytes < required_free
    memory_wait = available_ram_bytes <= MIN_AVAILABLE_RAM
    slots_full = active_games >= LANES
    return dict(
        can_launch=not (disk_wait or memory_wait or slots_full),
        waiting_for_disk=disk_wait,
        waiting_for_memory=memory_wait,
        slots_full=slots_full,
        required_free_bytes=required_free,
        required_available_ram_bytes=MIN_AVAILABLE_RAM,
        automatically_rechecked=True,
    )


def validate_capacity_handoff(state, closure, *, authorization, stop_present):
    """Release only the observed capacity latch, never a user/failure stop."""
    if authorization.get('user_authorized_resume_if_capacity') is not True:
        raise ValueError('capacity resume authorization missing')
    if stop_present:
        raise ValueError('explicit stop is preserved')
    if state.get('capture_closed') is not True:
        raise ValueError('handoff is not the observed closed state')
    if state.get('raw_jobs') or state.get('offline_jobs'):
        raise ValueError('capacity handoff requires no active jobs')
    if state.get('blocked_lanes'):
        raise ValueError('unresolved blocked lanes are preserved')
    if any(key.startswith('conversion:') for key in state.get('failed', {})):
        raise ValueError('conversion failure cannot be reopened as capacity wait')
    if closure.get('reason') != 'capacity_or_conversion_boundary':
        raise ValueError('closure is not the observed capacity boundary')
    total = len(state.get('completed_games', {}))
    if total != state.get('natural_games') or total != closure.get('natural_games'):
        raise ValueError('natural-game accounting differs')
    if set(closure.get('games', {})) != set(state.get('completed_games', {})):
        raise ValueError('sealed game keys differ')
    if not set(state.get('converted', {})).issubset(state['completed_games']):
        raise ValueError('converted game keys differ')
    return True
