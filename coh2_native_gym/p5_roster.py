"""RosterV1 is a request, never evidence of the actors created by the game."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import random
from pathlib import Path

import smoke_gym as gym
from promoter_coh2.lobby import MAP_CATALOG

ROOT = Path(__file__).resolve().parent
ALLIES = ('soviet', 'aef', 'british')
AXIS = ('german', 'west_german')
HOSTS = ('soviet', 'german')
CODES = dict(zip(ALLIES+AXIS, 'SABGW'))
ALIASES = dict(usf='aef', american='aef', okw='west_german')
OPPONENTS = {'soviet': ('german','west_german'), 'german': ('soviet','aef','british')}
OLD = ('across_the_rhine_2v2','arnhem_checkpoint','crossing_in_the_woods','angoville',
       'crossroads','caen','bayeux','novgorod_outskirts')
TRAIN = {
    1: ('arnhem_checkpoint','crossing_in_the_woods','angoville','crossroads','caen','mill_road','lost_glider','vilshanka'),
    2: ('across_the_rhine_2v2','crossing_in_the_woods_2v2','fields_of_winnekendonk_2v2'),
    3: ('across_the_rhine_3v3','angermuende_3v3','fields_of_winnekendonk_3v3','hill_400_3v3'),
    4: ('angermuende_4v4','hill_400_4v4','redball_express','road_to_arnhem','whiteball_express')}
HOLD = {1: ('nexus','ploiesti_outskirts','rechnaya_pereprava'), 2: ('rothe_erde_station',),
        3: ('rzhev_3v3',), 4: ('essen_steelworks','sittard')}
MAPS = list(dict.fromkeys(OLD+sum(TRAIN.values(),())+sum(HOLD.values(),())))
SOFT = {1:600,2:600,3:900,4:1200}
CAP = {1:4,2:4,3:3,4:2}


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def hashed(data):
    return sha256(data if isinstance(data,bytes) else json.dumps(data, sort_keys=True, separators=(',',':'),
                                                               allow_nan=False).encode()).hexdigest()


def seed_for(*items):
    return int(hashed(items)[:15],16) or 1


def canon(name):
    return ALIASES.get(name,name)


def make(episode, races, map_id, seed, *, holdout=False):
    races = tuple(map(canon,races))
    n = len(races)//2
    need(n in TRAIN and len(races)==2*n and races[0] in HOSTS, 'single human host, 2N slots')
    host = races[0]
    same, other = (ALLIES,AXIS) if host in ALLIES else (AXIS,ALLIES)
    need(all(r in (same,other)[i%2] for i,r in enumerate(races)), 'empty or wrong-side slot')
    legacy = n==1 and races[1]==OPPONENTS[host][0]
    pool = OLD if legacy else (HOLD if holdout else TRAIN)[n]
    need(map_id in pool and not (legacy and holdout), 'map pool mismatch')
    m = MAP_CATALOG[map_id]
    need(m.slots>=2*n and (legacy or m.slots==2*n), 'map capacity')
    need(isinstance(episode,str) and episode and type(seed) is int and seed>=0, 'episode or seed')
    slots = [dict(index=i, controller='human' if not i else 'expert', team=i%2, race=r, difficulty=3 if i else 0)
             for i,r in enumerate(races)]
    slots.extend(dict(index=i,controller='closed') for i in range(2*n,8))
    d = dict(schema='RosterV1',episode_id=episode,host=host,controlled_slot=0,slots=slots,
             active_per_team=n,map_id=map_id,scenario=m.scenario,capacity=m.slots,legacy=legacy,
             vp=500,fog='standard',resources='standard',positions='fixed',holdout=holdout,
             roster_seed=seed,map_seed=seed_for(seed,'map'),policy_seed=seed_for(seed,'policy'))
    return dict(d,digest=hashed(d))


def sample(episode, host, n, seed, *, opponent=None, holdout=False, map_id=None):
    need(n in TRAIN and host in HOSTS,'host/size')
    rng = random.Random(seed)
    same,other = (ALLIES,AXIS) if host in ALLIES else (AXIS,ALLIES)
    if n==1:
        races = [host, canon(opponent) if opponent else rng.choice(other)]
    else:
        need(not opponent, 'team modes sample every computer slot')
        races = [host]+[rng.choice((same,other)[i%2]) for i in range(1,2*n)]
    pool = OLD if n==1 and races[1]==OPPONENTS[host][0] else (HOLD if holdout else TRAIN)[n]
    return make(episode,races,map_id or random.Random(seed_for(seed,'map')).choice(pool),seed,holdout=holdout)


def validate(d):
    races = tuple(s['race'] for s in d['slots'] if s['controller']!='closed')
    expected = make(d['episode_id'],races,d['map_id'],d['roster_seed'],holdout=d['holdout'])
    need(hashed(expected)==hashed(d), 'RosterV1 fields/digest mismatch')
    return races


def request(d,hard):
    races = validate(d)
    req = gym.build_1v1_request(d['map_id'],d['host'],3,episode_timeout=hard)
    if not d['legacy']:
        slots = [gym.SlotConfiguration(i+1,'training_agent' if not i else 'computer',1+i%2,
                 'usf' if r=='aef' else r, 'expert' if i else 'standard') for i,r in enumerate(races)]
        req = replace(req,lobby=replace(req.lobby,slots=slots+[gym.SlotConfiguration(i) for i in range(len(slots)+1,9)]))
    need(not req.lobby.validate() and not req.runtime.save_replays and not req.runtime.export_replays_to_playback,
         'invalid lobby or replay configuration')
    return req


def bind(d, players):
    expected = Counter((i%2,r,i==0) for i,r in enumerate(validate(d)))
    observed, groups = Counter(), {'own':[], 'ally':[], 'enemy':[]}
    ids = {}
    for p in players:
        pid,t,h = p['player_id'],p['team_zero_based'],p['human']
        race = canon(p['race'])
        need(type(pid) is int and pid>0 and pid not in ids and type(h) is bool and t in (0,1)
             and p['ai_is_ai_player'] is (not h) and p['ai_enabled'] is (not h)
             and p['ai_difficulty']==(0 if h else 3) and p['difficulty_applied'] is True
             and p['population_cap_applied'] is True and p['population_cap']==100
             and p['embedded_observer_sanitized'] is False,'player identity, AI or pop mismatch')
        observed[t,race,h] += 1
        ids[pid] = (t,race,h)
        groups['own' if h else 'enemy' if t else 'ally'].append(pid)
    need(expected==observed,'world roster fallback or missing player')
    return {**{k:sorted(v) for k,v in groups.items()}, 'identities':ids}

