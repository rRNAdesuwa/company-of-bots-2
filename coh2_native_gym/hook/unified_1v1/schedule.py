"""Disjoint training / smoke / deterministic comparison schedules."""
import random
from statistics import mean
from u_roster import make, OLD, OPPONENTS, seed_for, HOSTS
from policy import ACTIONS, require


def train_plan(seed,round_id):
    games=[]
    for side,host in enumerate(HOSTS):
        main,*other=OPPONENTS[host]
        # Each round sees all eight historical maps. Rotate the repeated two
        # and the three cross assignments to avoid map/opponent confounding.
        rng=random.Random(seed_for(seed,host,round_id))
        maps=list(OLD)
        rng.shuffle(maps)
        j=(round_id*2+side)%8
        maps.extend((OLD[j],OLD[(j+1)%8]))
        enemies=[main]*7+[other[(i+round_id)%len(other)] for i in range(3)]
        rng.shuffle(enemies)
        for i,(m,o) in enumerate(zip(maps,enemies)):
            key=f't{round_id:04d}{host[0]}{i:02d}'
            games.append(make(key,[host,o],m,seed_for(seed,key)))
    random.Random(seed_for(seed,round_id,'shuffle')).shuffle(games)
    return games


def smoke_plan(seed):
    return [make(f's{i}{j}',[h,o],'crossroads',seed_for(seed,'smoke',i,j))
            for i,h in enumerate(HOSTS) for j,o in enumerate(OPPONENTS[h])]


def paired_plan(seed):
    pairs=[]
    for j,m in enumerate(OLD):
        for h in HOSTS:
            key=f'e{h[0]}{j:02d}'
            # Both programs see the identical manifest, digest, side, map,
            # policy seed and DLL. Only the checkpoint tag changes.
            roster=make(key,[h,OPPONENTS[h][0]],m,seed_for(seed,'eval',h,j))
            pair=[(roster,'base'),(roster,'candidate')]
            if (j+HOSTS.index(h))%2:
                pair.reverse()
            pairs.extend(pair)
    return pairs


def admissible(results):
    bad=sum(r.get('error') is not None for r in results)
    return len(results)==20 and bad<=1


def summary(rows):
    return dict(n=len(rows),wins=sum(int(r['win']) for r in rows),
                win_rate=mean(int(r['win']) for r in rows) if rows else None,
                mean_dvp=mean(r['delta'] for r in rows) if rows else None,
                by_map={m:[r['delta'] for r in rows if r['map']==m] for m in OLD},
                actions={a:{k:sum(r['actions'][a][k] for r in rows)
                            for k in ('opportunities','chosen','dispatched','effective','rejected','interrupted')}
                         for a in ACTIONS},
                **{k:sum(r[k] for r in rows) for k in ('t3','t4','medium','capture','cmd_fail')})


def select(history,host):
    # Score the checkpoint that generated the rollouts, never its untested child.
    candidates={}
    for batch in history:
        if not batch['accepted']:
            continue
        for r in batch['games']:
            if r.get('error') or r['host']!=host or r['version']=='initial':
                continue
            candidates.setdefault(r['version'],[]).append(r)
    def rank(version):
        rows=candidates[version]
        groups=[[r for r in rows if (r['opponent']==OPPONENTS[host][0])==primary]
                for primary in (True,False)]
        def weighted(key):
            return sum(w*mean(r[key] for r in group) for group,w in zip(groups,(.7,.3)))
        return weighted('win'),weighted('delta'),len(rows),version
    return max(candidates,key=rank,default=None)


def paired_report(rows):
    out={}
    for h in HOSTS:
        done=[r for r in rows if r['host']==h and not r.get('error')]
        pairs=[]
        for m in OLD:
            both={r['role']:r for r in done if r['map']==m}
            if len(both)!=2:
                continue
            a,b=both['base'],both['candidate']
            require(a['digest']==b['digest'] and a['bridge']==b['bridge'] and
                    not a['explore'] and not b['explore'],'pair provenance')
            pairs.append(dict(map=m,base=a['delta'],candidate=b['delta'],difference=b['delta']-a['delta'],
                              win_delta=int(b['win'])-int(a['win'])))
        out[h]=dict(pairs=pairs,complete=len(pairs)==8,
                    win_delta=sum(p['win_delta'] for p in pairs),
                    mean_dvp_delta=mean(p['difference'] for p in pairs) if pairs else None,
                    **{role:summary([r for r in done if r['role']==role and
                        r['map'] in {p['map'] for p in pairs}]) for role in ('base','candidate')})
    return out
