"""V6 rollout ingestion, candidate-only PPO, group and state integrity."""
import re
import shutil
import struct
import subprocess

import numpy as np

from p6_convert import (ADAM, BUILD, HOSTS, N, ROOT, Policy, need, opt_state, sha, verify)
from p6_roster import MAPS, packed, validate
from p6_worker import TEMPS

UPDATE = BUILD/'Release/p6_ppo.exe'
GROUPS = ('mac', 'mic', 'pt', 'gate', 'shared', 'unused')
HEADER = struct.Struct('<4i3f13i3f4i5fiI')
MAC = np.dtype([('x', '<f4', 116), ('h', '<f4', 112), ('dt', '<f4'), ('t', '<f4'),
                ('n', '<i4'), ('idx', '<i4', 20), ('bias', '<f4', 20), ('choice', '<i4'),
                ('lp', '<f4'), ('mask', '<u4'), ('taken', '<u4'), ('gates', '<f4'), ('reward', '<f4')])
MIC = np.dtype([('id', '<i4'), ('x', '<f4', 64), ('h', '<f4', 80), ('dt', '<f4'), ('t', '<f4'),
                ('mask', '<u4'), ('bias', '<f4', 12), ('choice', '<i4'), ('lp', '<f4'), ('reward', '<f4')])
PT = np.dtype([('h', '<f4', 80), ('t', '<f4'), ('n', '<i4'), ('pf', '<f4', (20, 32)),
               ('bias', '<f4', 20), ('choice', '<i4'), ('lp', '<f4'), ('reward', '<f4')])


def read_rows(data):
    h = HEADER.unpack_from(data)
    need(h[0] == 0x47594D36 and 0 < h[7] <= 20000 and 0 <= h[8] <= 100000 and 0 <= h[9] <= 40000,
         'V6 bounds')
    offset, rows = HEADER.size, []
    for dtype, count in zip((MAC, MIC, PT), h[7:10], strict=True):
        rows.append(np.frombuffer(data, dtype, count, offset))
        offset += count*dtype.itemsize
    need(offset == len(data), 'V6 tail')
    return h, *rows


def v6(data, r):
    d = r['roster']
    validate(d)
    need(r['passed'] and r['clean'] and r['exited'] and r['isolated'] and r['auth'] >= 3
         and r['blocker'] and not r['rec'] and sha(data) == r['traj_sha'], 'episode evidence')
    h, a, u, q = read_rows(data)
    wire, end = r['P6_WIRE'], r['P6_END']
    need(np.isfinite(h).all() and h[1:3] == (HOSTS.index(d['host']), 3)
         and r['winner'] in (0, 1) and h[3] == (1 if not r['winner'] else -1)
         and h[4:6] == tuple(r['vp']) and 0 <= min(h[4:6]) <= max(h[4:6]) <= 500
         and h[6] > 0 and h[23:27] == (MAPS.index(d['map_id']), 0, 1, r['gen'])
         and np.allclose(h[27:31], TEMPS, atol=1e-6, rtol=0)
         and h[32:] == (d['active_per_team'], packed(d['levels'])), 'V6 header or difficulty')
    need(wire['frames'] == end['frames'] == len(a) and not wire['failed'] and not end['ally_cmd_blocked']
         and 0 < end['checked'] == h[18] and h[19] == 0 and r['units_seen'] == h[14],
         'wire, command or unit accounting')
    for rows in (a, u, q):
        for name in rows.dtype.names:
            if rows[name].dtype.kind == 'f':
                need(np.isfinite(rows[name]).all(), 'nonfinite '+name)
        need((rows['t'] > 0).all() and (rows['t'] <= h[6]+.15).all()
             and (np.diff(rows['t']) >= (.01 if rows is a else 0)).all(), 'frame time')
    n, choice, mask, taken = (a[k] for k in ('n', 'choice', 'mask', 'taken'))
    legal = a['idx'][np.arange(20)<n[:, None]]
    need(((n >= 0) & (n <= 20) & (choice < n) & (choice >= np.where(n == 0, -1, 0))).all()
         and (mask < 8).all() and not (taken & ~mask).any() and (a['dt'] > 0).all()
         and ((legal >= 0) & (legal < 19)).all(), 'macro mask')
    order, action = u['mask'], u['choice']
    need(((u['id'] > 0) & (u['dt'] > 0) & (order > 0) & (order < 4096) & (action >= 0) & (action < 12)).all()
         and ((order & (1 << action)) != 0).all(), 'micro mask')
    pn, pc = q['n'], q['choice']
    need(((pn >= 1) & (pn <= 20) & (pc >= 0) & (pc < pn)).all(), 'point index')
    need(abs(a['reward'].sum(dtype=np.float64)-h[31]) <= .001 and h[31]*h[3] > 0, 'outcome return')
    feats = (a['x'][:, 52:], u['x'][:, 48:], q['pf'][:, :, 16:])
    for values in feats:
        need((abs(values) <= 1).all(), 'feature out of bounds')
    active = d['active_per_team']-1
    allies = feats[0][:, :42].reshape(-1, 3, 14)
    need((allies[:, :active, 13] == 1).all() and not allies[:, active:].any(), 'ally slots')
    counts = [int(np.count_nonzero(v)) for v in (n>1, order & (order-1), pn>1, mask)]
    return dict(frames=list(h[7:10]), decisions=counts, seconds=h[6], reward=h[31],
                cmd_ok=h[18], delta=h[4]-h[5], win=h[3] == 1,
                feature_nonzero=[int(np.count_nonzero(v)) for v in feats],
                ally_pop_max=allies[:, :active, 4].max(axis=0).tolist(),
                ally_strength_max=allies[:, :active, 11].max(axis=0).tolist(),
                point_ally_nonzero=int(np.count_nonzero(feats[2][:, :, 1])),
                bleed_max=feats[0][:, 60:62].max(axis=0).tolist())


def regions():
    result = np.full(N, 4, dtype=np.int8)
    result[198872:297344] = 1
    result[297344:] = 2
    stride = 113*128+129*30
    for base in range(198872-8*stride, 198872, stride):
        start = base+113*128
        for row in range(30):
            group = 0 if row < 19 else 3 if row < 22 else 5
            result[start+128*row:start+128*(row+1)] = group
            result[start+128*30+row] = group
    return result


def audit(parent, child, host, n, mults, steps):
    gen = verify(parent, host, n)
    need(verify(child, host, n) == gen+1, 'generation drift')
    groups = regions()
    inactive = np.array([*mults, min(mults[0], mults[3]), 0]) == 0
    old = np.frombuffer(parent.model.read_bytes(), '<u4', N, 48)
    new = np.frombuffer(child.model.read_bytes(), '<u4', N, 48)
    changed = np.bincount(groups[old != new], minlength=6)
    before, state = opt_state(parent.opt, host, n, gen)
    after, updated = opt_state(child.opt, host, n, gen+1)
    need(np.array_equal(after-before, steps) and not np.array(steps)[inactive[:5]].any(), 'Adam clocks')
    frozen = np.r_[np.array(steps) == 0, True]
    need(not changed[frozen].any() and changed.sum() > 0
         and np.array_equal(state[:, frozen[groups]], updated[:, frozen[groups]]), 'frozen weight or Adam drift')
    return dict(zip(GROUPS, changed.tolist()))


def update(folder, host, n, allies, parent, records, mults=(.35, .55, .75, .35), lr=.00005, epochs=3):
    folder = folder.resolve()
    need(folder != ROOT and folder.is_relative_to(ROOT) and folder.relative_to(ROOT).parts[0].startswith('.gym_pool_p6_'),
         'P6 private scratch only')
    need(1 <= len(records) <= 40 and 1 <= epochs <= 20 and 0 < lr <= .01 and len(mults) == 4
         and min(mults) >= 0 and max(mults) > 0 and np.isfinite(mults).all(), 'batch settings')
    gen = verify(parent, host, n)
    folder.mkdir()
    model, opt = folder/'model.bin', folder/'state.opt'
    shutil.copyfile(parent.model, model)
    shutil.copyfile(parent.opt, opt)
    counts = np.zeros(4, dtype=int)
    ids = set()
    for k, (r, path) in enumerate(records):
        d = r['roster']
        need((d['host'], d['active_per_team'], tuple(d['allies'])) == (host, n, tuple(allies))
             and r['explore'] and not d['holdout'] and r['model_sha'] == parent.sha and r['gen'] == gen
             and d['episode_id'] not in ids, 'mode, stage or batch provenance')
        ids.add(d['episode_id'])
        counts += v6(path.read_bytes(), r)['decisions']
        path.rename(folder/f'{k:03d}.traj')
    need((counts[np.array(mults)>0] > 0).all(), 'empty active head')
    cmd = [UPDATE, '--model', model, '--opt', opt, '--traj-dir', folder, '--epochs', epochs,
           '--lr', lr, '--target-kl', .005]
    for name, value in zip(GROUPS, mults):
        cmd += [f'--lr-{name}-mult', value]
    proc = subprocess.run(list(map(str, cmd)), cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW,
                          text=True, capture_output=True, timeout=3600)
    log = proc.stdout
    need(not proc.returncode and f'eps={len(records)}]' in log and not re.search(r'\b(nan|inf)\b', log, re.I),
         proc.stderr[-1000:]+log[-1400:])
    steps = list(map(int, re.search(r'\[ACTOR\] applied\(m=(\d+),i=(\d+),p=(\d+),g=(\d+)\) shared=(\d+)', log).groups()))
    rows = re.findall(r'\[EXACT_KL\] counts=(\S+) kl=(\S+)', log)
    kl = list(map(float, rows[-1][1].split(',')))
    need(len(rows) > epochs and all(list(map(int, row[0].split(','))) == counts.tolist() for row in rows)
         and len(kl) == 4 and np.isfinite(kl).all() and 0 <= min(kl) <= max(kl) <= .01, 'four-way KL')
    child = Policy(model, opt, sha(model.read_bytes()), sha(opt.read_bytes()))
    changed = audit(parent, child, host, n, mults, steps)
    return child, dict(parent=parent.sha, sha=child.sha, opt=child.opt_sha, gen=gen+1, mults=list(mults),
                       steps=steps, lr=lr, epochs=epochs, changed=changed, decisions=counts.tolist(),
                       exact_kl=dict(zip(GROUPS, kl)), native_log=log)
