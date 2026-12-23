"""RosterV2. Physical slots are interleaved. World enumeration is independent."""
from dataclasses import replace
import re

from p5_roster import (ALLIES, AXIS, CAP, CODES, HOLD, HOSTS, MAPS, ROOT, SOFT, TRAIN,
                       canon, gym, hashed, make as map_roster, need, sample as draw, seed_for)

NAMES = ('easy', 'standard', 'hard', 'expert')


def ladder(n):
    need(type(n) is int and 2 <= n <= 4, 'P6 requires team play')
    return tuple(tuple(max(0, 3-(step+i)//(n-1)) for i in range(n-1))
                 for step in range(3*(n-1)+1))


def encode(allies):
    ladder(len(allies)+1)
    need(all(type(x) is int and 0 <= x <= 3 for x in allies), 'ally difficulty')
    return '03'+''.join(f'{x}3' for x in allies)


def decode(levels):
    need(isinstance(levels, str) and re.fullmatch(r'03(?:[0-3]3){1,3}', levels), 'enemy must be Expert')
    return tuple(map(int, levels[2::2]))


def packed(levels):
    decode(levels)
    return sum(int(d) << (2*i) for i, d in enumerate(levels))


def make(episode, races, map_id, seed, allies, *, holdout=False):
    levels = encode(allies)
    need(len(races) == len(levels), 'ally count')
    d = map_roster(episode, races, map_id, seed, holdout=holdout)
    d.pop('digest')
    d.pop('legacy')
    d.update(schema='RosterV2', levels=levels, allies=list(allies))
    for i, value in enumerate(map(int, levels)):
        d['slots'][i].update(difficulty=value, controller='computer' if i else 'human')
    return dict(d, digest=hashed(d))


def sample(episode, host, n, seed, allies=None, *, holdout=False, map_id=None):
    ladder(n)
    d = draw(episode, host, n, seed, holdout=holdout, map_id=map_id)
    races = [s['race'] for s in d['slots'][:2*n]]
    return make(episode, races, d['map_id'], seed, ladder(n)[0] if allies is None else allies, holdout=holdout)


def validate(d):
    races = tuple(slot['race'] for slot in d['slots'] if slot['controller'] != 'closed')
    expected = make(d['episode_id'], races, d['map_id'], d['roster_seed'], d['allies'], holdout=d['holdout'])
    need(hashed(d) == hashed(expected), 'RosterV2 fields or digest')
    return races


def request(d, hard):
    races = validate(d)
    req = gym.build_1v1_request(d['map_id'], d['host'], 3, episode_timeout=hard)
    slots = [gym.SlotConfiguration(i+1, 'computer' if i else 'training_agent', i%2+1,
                                  'usf' if race=='aef' else race, NAMES[int(d['levels'][i])] if i else 'standard')
             for i, race in enumerate(races)]
    slots.extend(gym.SlotConfiguration(i) for i in range(len(slots)+1, 9))
    req = replace(req, lobby=replace(req.lobby, slots=slots))
    need(not req.lobby.validate() and not req.runtime.save_replays and not req.runtime.export_replays_to_playback,
         'lobby or replay configuration')
    return req


def bind(d, players):
    """Stable logical seats for indistinguishable CPUs. Check physical seats separately."""
    available = dict(enumerate(validate(d)))
    ids, groups = {}, {'own': [], 'enemy': [], 'ally': []}
    for p in sorted(players, key=lambda row: row['player_id']):
        pid, team, human = p['player_id'], p['team_zero_based'], p['human']
        race, diff = canon(p['race']), p['ai_difficulty']
        need(type(pid) is int and pid > 0 and pid not in ids and type(human) is bool
             and type(diff) is int and type(team) is int and team in (0, 1)
             and p['ai_is_ai_player'] is (not human) and p['ai_enabled'] is (not human)
             and p['difficulty_applied'] is True and p['embedded_observer_sanitized'] is False
             and p['population_cap_applied'] is True and p['population_cap'] == 100,
             f'player {pid} control or population')
        slot = next((i for i, name in available.items() if name == race and i%2 == team
                     and (i == 0) == human and int(d['levels'][i]) == diff), None)
        need(slot is not None, f'player {pid} team={team} race={race} actual difficulty={diff}')
        del available[slot]
        ids[pid] = (slot, team, race, human, diff)
        groups['own' if human else 'enemy' if team else 'ally'].append(pid)
    need(not available, 'incomplete world roster')
    return dict(groups, identities=ids)


def physical(d, warnings):
    """Engine GAME rows carry actual physical indices, even with duplicate factions."""
    races = validate(d)
    records = re.findall(r'GAME -- AI Player: (\d+) CPU - (\w+) -1 ([01]) ([a-z_]+)\s*$', warnings, re.M)
    got = []
    for i, level, team, race in records:
        need(level.lower() in NAMES, f'unknown engine difficulty {level}')
        got.append((int(i), NAMES.index(level.lower()), int(team), canon(race)))
    want = [(i, int(d['levels'][i]), i%2, r) for i, r in enumerate(races) if i]
    need(sorted(got) == want, f'physical slot mismatch {got} expected {want}')
    return sorted(got)
