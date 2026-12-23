"""Derive compact moving/static small-arms priors from local multiplayer bags."""
import json,re
from functools import lru_cache
from pathlib import Path
from safety import RULES

def mean(d):
    return (d['min']+d['max'])*.5

def rate(w,x,moving):
    move=w['moving']
    if moving and move['disable_moving_firing']:
        return 0.
    burst,aim,cd,r=w['burst'],w['aim'],w['cooldown'],w['reload']
    t=mean(burst['duration'])*burst['duration_multiplier'][x] if burst['can_burst'] else 0
    if moving: t*=move['burst_multiplier']
    shots=1+t*mean(burst['rate_of_fire'])*burst['rate_of_fire_multiplier'][x]
    damage=mean(w['damage'])*w['accuracy'][x]*shots*(move['accuracy_multiplier'] if moving else 1.)
    cycle=t+mean(aim['fire_aim_time'])*aim['aim_time_multiplier'][x]+w['fire']['wind_down']+w['fire']['wind_up']
    cycle+=mean(cd['duration'])*cd['duration_multiplier'][x]*(move['cooldown_multiplier'] if moving else 1.)
    cycle+=mean(r['duration'])*r['duration_multiplier'][x]/max(1.,mean(r['frequency']))
    return damage/max(.15,cycle)

@lru_cache(1)
def priors():
    table={}
    with RULES.open('rb') as stream:
        for raw in stream:
            if not raw.startswith(b'{"blueprint":"weapon/') or b'/small_arms/' not in raw[:180]:
                continue
            row=json.loads(raw)
            name=Path(row['blueprint']).stem
            if not re.fullmatch(r'[\w-]+_mp',name): continue
            w=row['rules']['weapon_bag']
            d=w['range']['distance']
            xs=('near','mid','far')
            if not (0<=d['near']<d['mid']<d['far'] and w['range']['max']>0): continue
            table[name]=[d[x] for x in xs]+[w['range']['max']]+[round(rate(w,x,m),4) for m in (False,True) for x in xs]
    assert {'eg_pioneer_mp40_smg_mp','mosin_nagant_rifle_conscript_mp'}<=table.keys()
    return 'local profiles={'+',\n'.join('["'+k+'"]={'+','.join(map(str,v))+'}' for k,v in sorted(table.items()))+'}\n'
