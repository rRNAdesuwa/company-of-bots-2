"""Static display permissions. Ownership never implies render visibility."""
from pathlib import Path
import hashlib
import json

SOURCE=Path(__file__).resolve().parents[2]/'audit/player_view_20261011/UI_DISPLAY_BLUEPRINTS.json'
SOURCE_SHA='97bb3494c619b84356f152a24665fbdd56a7b5b16a016780b8aea70af81ab79d'
_profiles=None


def profile(blueprint):
    global _profiles
    if _profiles is None:
        raw=SOURCE.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('display permission source changed')
        _profiles=json.loads(raw)['profiles']
    name=str(blueprint).replace('\\','/').lower()
    key=Path(name).stem
    rows=_profiles.get(key,[])
    full=[r for r in rows if r['blueprint'].removesuffix('.rgd')==name.removesuffix('.rgd')]
    if full:rows=full
    if not rows:return dict(known=False,world_render=False,minimap_icon=False,selectable=False)
    fields=('world_render','minimap_icon','selectable')
    # Unknown/ambiguous permissions fail closed, never an implicit allow.
    if any(len({r[k] for r in rows})!=1 for k in fields):
        return dict(known=False,world_render=False,minimap_icon=False,selectable=False)
    return dict(known=True,**{k:rows[0][k] for k in fields})


def world_entity(entity):return profile(entity.get('blueprint'))['world_render']


def selectable_entity(entity):return profile(entity.get('blueprint'))['selectable']
