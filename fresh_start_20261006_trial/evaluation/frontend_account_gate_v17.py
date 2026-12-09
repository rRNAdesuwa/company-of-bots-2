"""Read-only pre-skirmish account response gate; OWN roster proof stays mandatory.

Login and server ItemPrices log events are observable readiness signals, not a
claim that inventory or loadout contents are complete. We wait before the retail
Game_StartSkirmish captures its player loadout, then retain V16's native roster
selection and activation guard. No game/account state is written by this gate.
"""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import psutil
import time

LIMIT = 4 * 1024 * 1024
PREFIX = 4096
LOGIN = 'RelicLinkListener::OnAccountEvent - AET_Login - Result [0]'
PRICES = 'Some of the ItemPrices received from the server were removed.'
LOGOUTS = ('AET_PlatformLogout', 'AET_Logout', 'AET_Login - Result [-')


def snapshot_log(path):
    path = Path(path)
    try:
        with path.open('rb') as stream:
            prefix = stream.read(PREFIX)
        return dict(size=path.stat().st_size, prefix_size=len(prefix),
                    prefix_sha256=hashlib.sha256(prefix).hexdigest())
    except FileNotFoundError:
        return None


def current_generation(raw, baseline):
    if baseline and baseline['prefix_size']:
        n = baseline['prefix_size']
        if len(raw) >= baseline['size'] and hashlib.sha256(raw[:n]).hexdigest() == baseline['prefix_sha256']:
            return raw[baseline['size']:], 'append_after_prelaunch_snapshot'
    return raw, 'new_or_rewritten_log'


def inspect_log(raw, baseline, create_time, userdata):
    current, generation = current_generation(raw, baseline)
    text = current.decode('utf-8', errors='replace')
    expected = 'COH2BATTLE started at ' + datetime.fromtimestamp(create_time).strftime('%Y-%m-%d %H:%M')
    if expected not in text:
        return dict(ready=False, reason='current_process_start_header_absent', generation=generation)
    # If an append contains multiple launches, only the most recent header counts.
    text = text[text.rfind('COH2BATTLE started at '):]
    if not text.startswith(expected):
        return dict(ready=False, reason='latest_header_is_another_lifetime', generation=generation)
    normalized = text.replace('\\', '/').lower()
    if '-userdir ' + str(userdata).replace('\\', '/').lower() not in normalized:
        return dict(ready=False, reason='userdata_binding_absent', generation=generation)
    login = prices = None
    for index, line in enumerate(text.splitlines()):
        if any(marker in line for marker in LOGOUTS):
            login = prices = None
        if LOGIN in line:
            login, prices = (index, line), None
        if PRICES in line and login is not None:
            prices = index, line
    ready = login is not None and prices is not None
    return dict(ready=ready, reason='login_then_server_price_response' if ready else 'awaiting_post_login_server_response',
                generation=generation, login=login, server_price_response=prices)


def wait_account_response(adapter, session, output, baseline, *, minimum_seconds=30, timeout_seconds=120):
    if not 0 <= minimum_seconds <= 60 or not minimum_seconds <= timeout_seconds <= 120:
        raise ValueError('invalid bounded frontend account wait')
    state = adapter._state(session)
    expected_ct = state.create_time
    expected_exe = Path(state.executable).resolve()
    path = adapter.configuration.user_data_root / 'warnings.log'
    started = time.monotonic()
    stable_since = None
    signature = None
    points = []
    last = dict(ready=False, reason='no_log')
    raw = b''
    while time.monotonic() - started < timeout_seconds:
        proc = psutil.Process(session.pid)
        if abs(proc.create_time() - expected_ct) > .00001 or Path(proc.exe()).resolve() != expected_exe:
            raise RuntimeError('frontend account gate native lifetime changed')
        try:
            with path.open('rb') as stream:
                raw = stream.read(LIMIT + 1)
            if len(raw) > LIMIT:
                raise RuntimeError('frontend account gate log exceeded bounded read')
            if path.stat().st_mtime >= expected_ct:
                last = inspect_log(raw, baseline, expected_ct, adapter.configuration.user_data_root)
            else:
                last = dict(ready=False, reason='stale_log_mtime')
        except FileNotFoundError:
            last = dict(ready=False, reason='no_log')
        sig = json.dumps(last, sort_keys=True)
        if sig != signature:
            points.append(dict(elapsed=time.monotonic() - started, observed=last))
            signature = sig
            stable_since = time.monotonic() if last['ready'] else None
        elapsed = time.monotonic() - started
        if last['ready'] and elapsed >= minimum_seconds and stable_since is not None and time.monotonic() - stable_since >= 2:
            output = Path(output)
            captured = output / 'FRONTEND_ACCOUNT_SYNC_WARNINGS.log'
            with captured.open('xb') as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
            result = dict(schema='frontend_account_response_gate_v17', verified_at=time.time(), pid=session.pid, create_time=expected_ct,
                          exe=str(expected_exe), userdata=str(adapter.configuration.user_data_root),
                          prelaunch_log_snapshot=baseline, elapsed_wall_seconds=elapsed,
                          minimum_seconds=minimum_seconds, timeout_seconds=timeout_seconds,
                          observed=last, changes=points, warnings_path=str(captured),
                          warnings_sha256=hashlib.sha256(raw).hexdigest(),
                          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          inventory_or_roster_completeness_proved=False,
                          actual_in_game_OWN_activation_still_required=True,
                          game_or_account_state_written=False)
            target = output / 'FRONTEND_ACCOUNT_SYNC_VERIFIED.json'
            with target.open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2); stream.flush(); os.fsync(stream.fileno())
            return dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                        pre_skirmish_account_response_observed=True)
        time.sleep(.25)
    output = Path(output)
    with (output / 'FRONTEND_ACCOUNT_SYNC_FAILED.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(schema='frontend_account_response_gate_failed_v17', pid=session.pid,
                       create_time=expected_ct, last=last, changes=points, elapsed=time.monotonic()-started,
                       no_skirmish_or_sampling_started=True), stream, indent=2)
    raise RuntimeError('Frontend account synchronization not observed before bounded startup deadline; training refused')
