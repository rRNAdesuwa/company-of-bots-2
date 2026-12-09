"""Verify actual native speed receipts; keep SCAR baseline and wall rate separate."""
import hashlib
import json
from pathlib import Path


def validate_requested_speed(value):
    if type(value) not in (int, float) or value not in (1, 8, 16):
        raise ValueError('native requested speed must be 1, 8 or 16')
    return int(value)


def speed_is_verified(observation, requested_speed):
    requested_speed = validate_requested_speed(requested_speed)
    return bool(observation and observation.get('requested_native_speed') == requested_speed
                and observation.get('native_setting_verified') is True
                and observation.get('game_time_monotonic') is True)


def verify_native_speed(output, pid, first, last, *, requested_speed=16):
    requested_speed = validate_requested_speed(requested_speed)
    path = Path(output) / 'control_receipts.jsonl'
    result = dict(verified=False, path=str(path), mechanism='native_clock_hook',
                  scar_expected_multiplier=1, requested_native_multiplier=requested_speed)
    if first is None or last is None or not path.is_file():
        return result
    raw = path.read_bytes(); result['sha256'] = hashlib.sha256(raw).hexdigest()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    controls = [r for r in records if r.get('request', {}).get('cmd') == 'speed'
                and r.get('at', float('inf')) <= last['wall']]
    before = [i for i,r in enumerate(controls) if r['at'] <= first['wall']]
    if not before:
        return result
    controls = controls[before[-1]:]
    def valid(record):
        request, ack = record['request'], record.get('ack', {})
        return (request.get('value') == requested_speed and ack.get('pid') == pid
                and ack.get('cmd') == 'speed' and ack.get('applied') is True
                and ack.get('protocol') == 'native-control-receipt-v2'
                and bool(request.get('control_receipt_token'))
                and request['control_receipt_token'] == ack.get('token'))
    result.update(verified=all(valid(r) for r in controls), matched_controls=controls)
    return result
