"""Validate U1V2 parents offline, then stage immutable copies beside the U1V1 anchor."""
from pathlib import Path
import numpy as np
import re
import shutil
import struct

from episodes import load, save
from policy import HOSTS, SOURCES, N, require, sha, weights

ADAM = 0x32414a55


def completed_round(value):
    if type(value) is int and value>0:
        return value
    if isinstance(value,str) and value.isdecimal():
        return int(value)
    # R187 labels its training count "german train". R118 omits the faction.
    # Keep the full range check independent of the trailing game counts.
    match = re.fullmatch(r'(\d+)\.\.(\d+) \((\d+) rounds, \d+ (?:german )?train \+ \d+ eval\)',str(value))
    require(match is not None, 'archive completed rounds')
    start,end,count=map(int,match.groups())
    require(0<start<=end and count==end-start+1,'archive round range')
    return end


def check_adam(path, host, gen):
    data = path.read_bytes()
    require(len(data)==16+8*N, 'Adam length')
    magic, side, generation, step = struct.unpack_from('<4i', data)
    require((magic,side,generation)==(ADAM,HOSTS.index(host),gen) and 0<=step<2**31-4,
            'Adam provenance')
    moments = np.frombuffer(data, '<f4', offset=16)
    require(np.isfinite(moments).all() and moments[N:].min()>=0, 'Adam moments')
    return step


def describe(path, host, reset):
    path = path.resolve(strict=True)
    require(path.is_file() and path.suffix.lower()=='.bin', 'expected a .bin checkpoint')
    digest = sha(path)
    gen = weights(path,host,digest)
    origin = SOURCES[HOSTS.index(host)][1]
    require(origin<gen<2**31-1, 'resume requires a trained U1V2 generation')
    sidecar, opt = path.with_suffix('.json'), path.with_suffix('.opt')
    meta = load(sidecar) if sidecar.exists() else {}
    if sidecar.exists():
        require(meta.get('sha')==digest and meta.get('gen')==gen, 'parent metadata mismatch')
        require('parent' not in meta or re.fullmatch('[0-9a-f]{64}',meta['parent']), 'invalid parent SHA')
    use_opt = not reset and opt.exists()
    if not reset and meta.get('opt') and not use_opt:
        raise ValueError('declared optimizer missing, use --reset-optimizer for an explicit reset')
    opt_sha = sha(opt) if use_opt else None
    if use_opt and sidecar.exists():
        require(meta.get('opt')==opt_sha, 'optimizer mismatch')
    step = check_adam(opt,host,gen) if use_opt else 0
    # Archived peaks can predate the last completed schedule. Avoid replaying
    # its training rosters, while incrementing each policy's actual generation.
    last = gen-origin
    if "through_round" in meta:
        through = meta["through_round"]
        require(type(through) is int and last <= through < 2**31 - 1, "invalid schedule progress")
        last = through
    name = re.fullmatch(r'round_(\d+)',path.parent.name)
    if name:
        last = max(last,int(name[1]))
    manifest = path.parent.parent.parent/'MANIFEST.json'
    manifest_sha = None
    if name and path.parent.parent.name==host and manifest.is_file():
        data = load(manifest)
        manifest_sha = sha(manifest)
        if 'completed_rounds' in data:
            entries = [e['files'] for e in data['entries'] if e['host']==host and e['round']==path.parent.name]
            through = completed_round(data['completed_rounds'])
        else:
            # Single-faction exports list full filenames and no schedule field.
            # Only verified rounds in this archive can advance the schedule.
            require(Path(data['archive'])==manifest.parent, 'archive location')
            rounds = {}
            for e in data['entries']:
                label, files = e['round'], e['files']
                require(re.fullmatch(r'round_[0-9]{4,}',label) and label not in rounds and
                        set(files)=={host+'.'+x for x in ('bin','opt','json')}, 'archive entry')
                for filename, item in files.items():
                    f = path.parent.parent/label/filename
                    require(f==f.resolve()==Path(item['path']) and f.stat().st_size==item['bytes']
                            and sha(f)==item['sha256'], 'archive digest '+filename)
                rounds[label] = {Path(n).suffix[1:]:v for n,v in files.items()}
            require(path.parent.name in rounds, 'archive entry')
            entries = [rounds[path.parent.name]]
            through = max(int(label[6:]) for label in rounds)
        require(len(entries)==1,'archive entry')
        for ext, value in [('bin',digest),('json',sha(sidecar)),('opt',opt_sha)]:
            if value is not None:
                require(entries[0][ext]['sha256']==value,'archive digest '+ext)
        last = max(last,through)
    return dict(source=str(path),sha=digest,gen=gen,source_parent=meta.get('parent'),
                source_json_sha=sha(sidecar) if sidecar.exists() else None,
                manifest_sha=manifest_sha,through_round=last,opt=opt_sha,step=step,
                optimizer='restored' if use_opt else 'reset' if reset else 'absent')


def plan(args):
    parents = {}
    hosts = (args.only_faction,) if args.only_faction else HOSTS
    for h in hosts:
        p = getattr(args,'resume_'+h)
        if p is not None:
            parents[h] = describe(p,h,args.reset_optimizer)
    return dict(parents=parents,first_round=1+max((p['through_round'] for p in parents.values()),default=0),
                german_soviet_games=args.german_soviet_games,
                versions={h:'resume' if h in parents else 'initial' for h in hosts},
                only_faction=args.only_faction,backbone_anchor_kl=args.backbone_anchor_kl,
                max_rounds=args.max_rounds,eval_latest=args.eval_latest,eval_west=args.eval_west)


def stage(root, spec):
    if not spec['parents']:
        return
    folder = root/'resume'
    folder.mkdir()
    for host,item in spec['parents'].items():
        src = Path(item['source'])
        dest = folder/(host+'.bin')
        opt = dest.with_suffix('.opt')
        shutil.copyfile(src,dest)
        require(weights(dest,host,item['sha'])==item['gen'], 'changed checkpoint')
        if item['opt']:
            shutil.copyfile(src.with_suffix('.opt'),opt)
            require(sha(opt)==item['opt'], 'changed Adam')
        else:
            # Native PPO rejects "-" for non-anchor generations. Supply a
            # genuine zero-step Adam state with the *loaded* generation.
            opt.write_bytes(struct.pack('<4i',ADAM,HOSTS.index(host),item['gen'],0)+bytes(8*N))
        require(check_adam(opt,host,item['gen'])==item['step'],'Adam step')
        meta = dict(sha=item['sha'],gen=item['gen'],opt=sha(opt))
        if item['source_parent']:
            meta['parent'] = item['source_parent']
        save(dest.with_suffix('.json'),meta)
        item['staged_opt_sha'] = meta['opt']
