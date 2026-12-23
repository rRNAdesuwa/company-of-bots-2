"""One faction and team size per independent, resumable Carry curriculum."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
from itertools import product
import tempfile

import p6_ppo as ppo
from p6_convert import BASE, HOSTS, PINS, Policy, need, protection_report, seed, sha, verify
from p6_pool import atomic, attempt, exclusive, read, runtime
from p6_roster import ALLIES, AXIS, HOLD, TRAIN, encode, hashed, ladder, make, sample, seed_for, validate
from p6_worker import save

PAIRS, CHECKS, CONFIRM = 16, 12, 32


def plan(host, n, stage, count, key, purpose, exclude=()):
    """Map-balanced rotation. No repeated map and ordered race vector in evaluation."""
    tiers = ladder(n)
    need(0 <= stage < len(tiers), 'stage outside ladder')
    maps = list(TRAIN[n])
    if purpose == 'confirm':
        maps.extend(HOLD[n])
    rng = random.Random(seed_for(key, host, n, stage, purpose))
    used = {(d['map_id'], validate(d)) for d in exclude}
    friends, enemies = (ALLIES, AXIS) if host in ALLIES else (AXIS, ALLIES)
    choices = [(host, *tail) for tail in product(*[(friends, enemies)[i%2] for i in range(1, 2*n)])]
    options = {m: [races for races in choices if (m, races) not in used] for m in maps}
    for rows in options.values():
        rng.shuffle(rows)
    games = []
    while len(games) < count:
        rng.shuffle(maps)
        need(any(options.values()), 'exhausted unique evaluation cases')
        for m in maps:
            if len(games) == count:
                break
            if options[m]:
                name = f'{purpose}-s{stage}-{len(games):02d}'
                races = rng.choice(choices) if purpose == 'train' else options[m].pop()
                games.append(make(name, races, m, rng.getrandbits(60), tiers[stage], holdout=m in HOLD[n]))
    return games


def score(rows):
    return dict(n=len(rows), wins=sum(int(x['win']) for x in rows),
                delta=sum(x['delta'] for x in rows)/len(rows))


def evaluate(pool, games, trial, control=None):
    entries = []
    for d in games:
        pair = [(d, trial, 'confirm' if control is None else 'trial')]
        if control is not None:
            pair.append((d, control, 'control'))
            random.Random(d['policy_seed']).shuffle(pair)
        entries.extend(pair)
    results = pool.run(entries)
    by_role = {}
    need(len({d['digest'] for d in games}) == len(games) and len(entries) == len(results), 'missing pair')
    for (d, policy, role), (r, _) in zip(entries, results, strict=True):
        need(not r['explore'] and r['role'] == role and r['roster'] == d and r['model_sha'] == policy.sha,
             'unpaired evaluation')
        by_role.setdefault(role, []).append(r['v6'])
    if control is None:
        return by_role['confirm']
    return {k: score(rows) for k, rows in by_role.items()}


def safe(pair, previous=False):
    a, b = pair['trial'], pair['control']
    if a['n'] != b['n'] or a['n'] != (CHECKS if previous else PAIRS):
        return False
    if previous:
        return a['wins'] >= max(5, b['wins']-2) and a['delta'] >= b['delta']-60
    return (a['wins'], a['delta']) >= (b['wins'], b['delta']) and a['delta'] >= b['delta']-25


def confirmation(rows):
    need(len(rows) == CONFIRM, 'two complete confirmation blocks required')
    blocks = [score(rows[i:i+16]) for i in (0, 16)]
    z, n, p = 1.96, len(rows), sum(x['win'] for x in rows)/len(rows)
    lower = (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
    return dict(blocks=blocks, lower95=lower,
                passed=min(x['wins'] for x in blocks) >= 11 and lower > .55)


def gate(pool, host, n, stage, trial, control, previous, key):
    need(len(previous) == stage, 'missing earlier tier')
    current = plan(host, n, stage, PAIRS, 42, 'pair')
    pair = evaluate(pool, current, trial, control)
    result = dict(current=pair, previous=[], passed=safe(pair), advance=False)
    if not result['passed']:
        return result
    for i, best in enumerate(previous):
        games = plan(host, n, i, CHECKS, 42, 'guard')
        check = evaluate(pool, games, trial, best)
        result['previous'].append(check)
        if not safe(check, True):
            result['passed'] = False
            return result
    if pair['trial']['wins'] >= 11:
        extra = plan(host, n, stage, CONFIRM, key, 'confirm', current)
        result['confirmation'] = confirmation(evaluate(pool, extra, trial))
        result['advance'] = result['confirmation']['passed']
    return result


class Curriculum:
    """One atomic cursor references immutable model + critic/Adam pairs."""
    def __init__(self, host, n):
        self.host, self.n, self.tiers = host, n, ladder(n)
        self.origin = seed(host, n)
        self.branch = BASE/host/f'{n}v{n}'
        need(self.branch.resolve() == self.branch, 'branch redirection')
        self.path = self.branch/'cursor.json'
        self.identity = dict(host=host, size=n, root=PINS[host][0], seed=self.origin.sha,
                             levels=[encode(tier) for tier in self.tiers], engine=hashed(runtime()))
        if self.path.exists():
            self.state = read(self.path)
            need(self.state['identity'] == self.identity, 'engine or branch mismatch')
        else:
            self.state = dict(identity=self.identity, step=0, stage=0, best=['seed'], milestones=[])
        s = self.state
        need(0 <= s['stage'] <= len(self.tiers) and s['step'] >= s['stage']
             and len(s['best']) == min(s['stage']+1, len(self.tiers))
             and s['milestones'] == s['best'][:s['stage']], 'invalid curriculum cursor')
        for pointer in s['best']:
            self.load(pointer)

    def load(self, pointer):
        if pointer == 'seed':
            return self.origin
        need(re.fullmatch('[a-f0-9]{64}', pointer), 'invalid snapshot pointer')
        folder = self.branch/'versions'/pointer
        data = (folder/'manifest.json').read_bytes()
        record = json.loads(data)
        need(sha(data) == pointer and record['identity'] == self.identity and record['gate']['passed'],
             'snapshot seal')
        policy = Policy(folder/'model.bin', folder/'state.opt', record['update']['sha'], record['update']['opt'])
        need(verify(policy, self.host, self.n) == record['update']['gen'], 'snapshot generation')
        return policy

    def publish(self, pool, candidate, update, result):
        s, i = self.state, self.state['stage']
        prior = self.load(s['best'][i])
        need((read(self.path) == s if self.path.exists() else s['step'] == 0)
             and hashed(runtime()) == self.identity['engine'] and update['parent'] == prior.sha
             and candidate.sha == update['sha'] and candidate.opt_sha == update['opt']
             and verify(candidate, self.host, self.n) == update['gen'] == verify(prior, self.host, self.n)+1,
             'stale or mismatched candidate')
        record = dict(identity=self.identity, step=s['step']+1, stage=i, allies=list(self.tiers[i]),
                      parent=s['best'][i], attempt=pool.log.name, update=update, gate=result)
        atomic(pool.log/'decision.json', record)
        next_state = dict(s, step=s['step']+1, last=pool.log.name, best=list(s['best']))
        if result['passed']:
            need(safe(result['current']) and len(result['previous']) == i
                 and all(safe(row, True) for row in result['previous']), 'incomplete gate')
            folder = self.branch/'versions'
            folder.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                draft = Path(tmp)/'snapshot'
                draft.mkdir()
                for path in (candidate.model, candidate.opt):
                    dest = draft/path.name
                    with dest.open('xb') as f:
                        f.write(path.read_bytes())
                        f.flush()
                        os.fsync(f.fileno())
                atomic(draft/'manifest.json', record)
                pointer = sha((draft/'manifest.json').read_bytes())
                draft.rename(folder/pointer)
            self.load(pointer)
            next_state['best'][i] = pointer
            if result['advance']:
                need(result['current']['trial']['wins'] >= 11 and result['confirmation']['passed'],
                     'missing confirmation')
                next_state.update(stage=i+1, milestones=next_state['best'].copy())
                if i+1 < len(self.tiers):
                    next_state['best'].append(pointer)
        atomic(self.path, next_state)
        self.state = next_state
        return next_state

    def step(self, args, pool, isolated_stage=None):
        s = self.state
        i = s['stage'] if isolated_stage is None else isolated_stage
        need(0 <= i < len(self.tiers), 'course complete or invalid stage')
        key = seed_for(args.seed, self.host, self.n, i, s['step'])
        games = plan(self.host, self.n, i, args.batch, key, 'train')
        parent = self.load(s['best'][min(i, len(s['best'])-1)])
        save(pool.log/'schedule.json', dict(source=parent.sha, train=games, seed=key))
        records = pool.run([(game, parent, 'train') for game in games])
        candidate, update = ppo.update(pool.work/'candidate', self.host, self.n, self.tiers[i], parent, records,
                                       lr=args.lr, epochs=args.epochs)
        save(pool.log/'update.json', update)
        if isolated_stage is not None:
            # A one-off experiment can target a locked tier without advancing
            # the curriculum or replacing a published weight or optimizer.
            games = plan(self.host, self.n, i, PAIRS, 42, 'pair')
            result = dict(isolated=True, stage=i, advance=False,
                          current=evaluate(pool, games, candidate, parent))
            for path in (candidate.model, candidate.opt):
                (pool.log/path.name).write_bytes(path.read_bytes())
            verify(Policy(pool.log/'model.bin', pool.log/'state.opt', candidate.sha, candidate.opt_sha),
                   self.host, self.n)
            atomic(pool.log/'diagnostic.json', result)
            return result
        result = gate(pool, self.host, self.n, i, candidate, parent,
                      [self.load(p) for p in s['milestones']], key)
        self.publish(pool, candidate, update, result)
        return result


def smoke(pool, host, n, allies, key):
    policy = seed(host, n)
    d = sample('smoke', host, n, key, allies, map_id=TRAIN[n][0])
    [(row, _)] = pool.run([(d, policy, 'smoke')])
    stats = row['v6']
    need(not row['explore'] and min(stats['feature_nonzero']) > 0 and min(stats['ally_pop_max']) > 0
         and min(stats['ally_strength_max']) > 0 and stats['point_ally_nonzero'] > 0
         and max(stats['bleed_max']) > 0 and row['P6_WIRE']['ally'] > 0, 'missing team signal')
    return dict(host=host, size=n, allies=allies, physical=row['physical_slots'],
                players=row['binding']['identities'], stats=stats, log=str(pool.log))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'smoke', 'train'])
    p.add_argument('--live', action='store_true', help='explicitly enable game workers')
    p.add_argument('--host', choices=[*HOSTS, 'both'], default='both')
    p.add_argument('--size', type=int, choices=[2, 3, 4], required=True)
    p.add_argument('--allies', help='comma-separated per-ally levels for smoke')
    p.add_argument('--stage', type=int, help='zero-based current rung, run a single update')
    p.add_argument('--isolated', action='store_true', help='one diagnostic update on any --stage, no publication')
    p.add_argument('--steps', type=int, default=1)
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=.00005)
    p.add_argument('--epochs', type=int, default=3)
    args = p.parse_args(argv)
    n, tiers = args.size, ladder(args.size)
    hosts = HOSTS if args.host == 'both' else [args.host]
    need(20 <= args.batch <= 40 and args.workers >= 1 and args.steps >= 1 and 1 <= args.epochs <= 20
         and 0 < args.lr <= .01 and args.seed >= 0, 'invalid training arguments')
    need(args.stage is None or (0 <= args.stage < len(tiers) and args.steps == 1), 'single stage only')
    need(args.allies is None or args.action == 'smoke', '--allies is for smoke')
    need(not args.isolated or (args.action == 'train' and args.stage is not None), '--isolated needs train --stage')
    need(args.allies is None or args.stage is None, 'choose --allies or --stage')
    if args.action == 'plan':
        report = protection_report()
        print(json.dumps(report, indent=2))
        for host in hosts:
            state = Curriculum(host, n).state
            print(json.dumps(dict(host=host, tiers=tiers, cursor=state), indent=2))
        return 2 if report['differences'] else 0
    need(args.live, 'game workers disabled without --live')
    with exclusive():
        for host in hosts:
            if args.action == 'smoke':
                allies = tuple(map(int, args.allies.split(','))) if args.allies else tiers[args.stage or 0]
                need(len(allies) == n-1, 'ally count')
                encode(allies)
                with attempt(BASE/'smoke', 1, host, n) as pool:
                    print(json.dumps(smoke(pool, host, n, allies, args.seed), indent=2))
                continue
            course = Curriculum(host, n)
            need(args.isolated or args.stage is None or args.stage == course.state['stage'], 'use the current unlocked stage')
            for _ in range(args.steps):
                if not args.isolated and course.state['stage'] == len(tiers):
                    break
                with attempt(course.branch, args.workers, host, n) as pool:
                    decision = course.step(args, pool, args.stage if args.isolated else None)
                    print(json.dumps(dict(host=host, log=str(pool.log), cursor=course.state, gate=decision)), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
