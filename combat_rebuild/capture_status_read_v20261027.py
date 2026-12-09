"""Retry temporary Windows status-file sharing errors without assuming idle."""
import json
import math
import time
from pathlib import Path


def read_capture_status(path, *, attempts=8, reader=None, sleeper=time.sleep,
                        monotonic=time.monotonic, now=time.time):
    path = Path(path)
    reader = reader or Path.read_bytes
    began = monotonic()
    last = None
    for attempt in range(1, attempts + 1):
        try:
            value = json.loads(reader(path))
            if not isinstance(value, dict):
                raise ValueError('capture status must be an object')
            if (type(value.get('pid')) is not int or value['pid'] <= 0
                    or type(value.get('capture_closed')) is not bool
                    or not isinstance(value.get('raw_jobs'), dict)):
                raise ValueError('capture status identity/state fields missing')
            for key in ('create_time', 'updated'):
                if (type(value.get(key)) not in (int, float)
                        or not math.isfinite(value[key]) or value[key] <= 0):
                    raise ValueError('capture status clock missing: ' + key)
            if not -5 <= now() - value['updated'] <= 120:
                raise ValueError('capture status is stale or future dated')
            return value, dict(available=True, attempts=attempt,
                               elapsed=monotonic()-began, recovered_error=last)
        except (PermissionError, FileNotFoundError) as error:
            last = type(error).__name__ + ': ' + str(error)
            if attempt < attempts:
                sleeper(min(.05 * 2 ** (attempt-1), .5))
        except (ValueError, UnicodeError) as error:
            last = type(error).__name__ + ': ' + str(error)
            break
    return None, dict(available=False, attempts=attempt,
                      elapsed=monotonic()-began, error=last,
                      dispatch_blocked_until_real_status_read=True)
