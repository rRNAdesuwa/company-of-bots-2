"""Soft production preferences from the current callback-bound OWN census.

These weights change exploration, never engine availability or native costs.
Only current surviving squads count; producer queues expose no unit identity.
Enemy information is restricted to exact currently visible vehicle entities.
"""
from collections import Counter
import math

from .controlled_resources import require
from .production_recovery_v1 import observation, UNITS

STRATEGY = "own_composition_weighted_mixture_v20"
EXPLORATION = .25


def role_weights(counts, game_time, visible_vehicles=0):
    n = lambda symbol: counts.get(UNITS[symbol][0], 0)
    eng, cons, guard = n('sbps:104'), n('sbps:108'), n('sbps:139')
    hm, mortar = n('sbps:114'), n('sbps:116')
    line = cons + guard + n('sbps:141')
    armor = sum(n(s) for s in ('sbps:178','sbps:182','sbps:184','sbps:180','sbps:186'))
    weights = {s: 1. for s in UNITS}
    weights['sbps:104'] = 2. if eng == 0 else .5 if eng == 1 else .015 / (eng-1)
    weights['sbps:108'] = 2. if line < 3 else .7 if cons < 4 else .06 / (cons-3)
    weights['sbps:139'] = 3. if guard == 0 else 1.5 if guard == 1 else .03 / (guard-1)
    weights['sbps:114'] = (2. if mortar == 0 else .7) if hm == 0 else .015 / hm
    weights['sbps:116'] = .7 if hm+mortar == 0 else .02 / (hm+mortar)
    weights['sbps:112'] = (.8 if line >= 3 else .25) if n('sbps:112') == 0 else .03 / n('sbps:112')
    weights['sbps:176'] = (2. if visible_vehicles else .6 if game_time >= 300 and line >= 3 else .1) if n('sbps:176') == 0 else (.1 if visible_vehicles >= 2 else .025 / n('sbps:176'))
    t85 = n('sbps:186')
    weights['sbps:186'] = (3. if line >= 3 else 1.) if t85 == 0 else 1.5 if t85 == 1 else .05 / (t85-1)
    weights['sbps:184'] = .7 if armor == 0 else .1 / armor
    weights['sbps:180'] = (.8 if visible_vehicles else .35) if n('sbps:180') == 0 else .03 / n('sbps:180')
    weights['sbps:182'] = 1. if armor == 0 and game_time < 1200 else .1 / max(1,n('sbps:182'))
    weights['sbps:178'] = .5 if n('sbps:178') == 0 else .05 / n('sbps:178')
    weights['sbps:159'] = (.7 if hm+mortar and armor else .2) if n('sbps:159') == 0 else .02 / n('sbps:159')
    for symbol in ('sbps:170','sbps:172'):
        weights[symbol] = .25 if n(symbol) == 0 else .02 / n(symbol)
    weights['sbps:141'] = 1. if line < 3 else .15 / max(1,n('sbps:141'))
    return weights


def production_weights(row, vocabularies):
    owner = row['own_auxiliary']['observer_player_id']
    domain = observation(row, owner)
    # Missing production remains masked out. Do not infer an army from hidden data.
    if domain.get('available') is not True:
        return [1.] * len(vocabularies['production']), dict(strategy=STRATEGY, exploration=EXPLORATION, available=False)
    census = domain.get('squads')
    require(isinstance(census,list), 'OWN army census unavailable')
    seen = set(); counts = Counter()
    for squad in census:
        ident, blueprint = squad.get('id'), squad.get('blueprint')
        require(type(ident) is int and ident > 0 and ident not in seen and isinstance(blueprint,str) and bool(blueprint), 'OWN army census identity')
        seen.add(ident); counts[blueprint] += 1
    clock = domain['game_time']
    require(type(clock) in (float,int) and math.isfinite(clock) and clock >= 0, 'OWN army clock')
    quality = row.get('visibility',{})
    require(quality.get('observer_player_id') == owner and quality.get('frame_exact_evidence') is True and quality.get('usable') is True, 'army visible frame quality')
    visible = {e['id'] for e in row.get('entities',[]) if e.get('kind') == 'vehicle' and e.get('owner_id') not in (None,owner) and e.get('visible') is True}
    weights = role_weights(counts,clock,len(visible))
    vocabulary = vocabularies['production']
    require(sorted(vocabulary.values()) == list(range(len(vocabulary))), 'army production vocabulary')
    result = [1.] * len(vocabulary)
    for symbol,index in vocabulary.items():
        result[index] = weights.get(symbol,1.)
    return result, dict(strategy=STRATEGY,exploration=EXPLORATION,available=True,game_time=clock,
                        own_counts=dict(counts),visible_vehicle_entities=len(visible),
                        queue_unit_identity_known=False,soft_weights=weights,
                        support_unchanged=True,no_resource_unit_or_cp_write=True)
