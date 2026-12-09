"""Neural display identity, separate from opaque action and archive binding."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
CATALOG = Path(__file__).resolve().parents[2] / 'audit/player_view_20261011/PLAYER_DISPLAY_IDENTITIES_V32.json'
CATALOG_SHA = '65540cbdf0b4f959e20446feef53999aa6173dfe1b32fc9109a2bc3a8a8039f1'


@lru_cache(maxsize=1)
def catalog():
    raw = CATALOG.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CATALOG_SHA:
        raise ValueError('player display identity catalog differs')
    return json.loads(raw)


def identity(blueprint):
    data = catalog()
    if not isinstance(blueprint, str):
        return data['unknown_identity']
    key = blueprint.replace('\\', '/').lower()
    if key.startswith('player_display:'):
        if key == data['unknown_identity'] or key in data['identities'].values():
            return key
        raise ValueError('unbound player display identity')
    full = key if key.endswith('.rgd') else key + '.rgd'
    if full in data['identities']:
        return data['identities'][full]
    return data['unambiguous_short_names'].get(Path(key).stem, data['unknown_identity'])


def canonicalize(value):
    if isinstance(value, dict):
        return {k: identity(v) if k in ('blueprint', 'producer_blueprint') else canonicalize(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [canonicalize(v) for v in value]
    return value
