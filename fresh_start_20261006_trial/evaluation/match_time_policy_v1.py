"""Explicit unlimited production matches; finite budgets belong to diagnostics."""
import math


def validate_match_budget(seconds, *, diagnostic_only):
    if type(diagnostic_only) is not bool:
        raise ValueError('typed diagnostic exclusion required')
    if not diagnostic_only:
        if seconds is not None:
            raise ValueError('production match time limits are prohibited')
        return None
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError('diagnostic match requires a finite positive budget <=3600')
    return seconds


def check_match_lifetime(started, now, seconds, stop_event):
    if seconds is not None and now - started >= seconds:
        raise ValueError('finite diagnostic match budget expired')
    if stop_event.is_set():
        raise ValueError('root stopped reward match')


def observation_deadline_expired(deadline, now):
    return deadline is not None and now >= deadline
