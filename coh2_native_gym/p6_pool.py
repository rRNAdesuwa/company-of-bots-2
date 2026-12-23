"""Private, authenticated team workers. No games at import, plan or conversion time."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import psutil

import p6_ppo as ppo
from p6_convert import BASE, ROOT, guard, need, sha, verify
from p6_roster import CAP, bind, gym, hashed, validate
from p6_worker import BRIDGE, save


def read(file):
    return json.loads(file.read_bytes())


def atomic(path, obj):
    tmp = path.with_name(uuid.uuid4().hex+'.tmp')
    with tmp.open('x', encoding='utf8') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    need(read(tmp) == obj, 'manifest readback')
    os.replace(tmp, path)


def runtime():
    files = [BRIDGE, ppo.UPDATE, ROOT/'rl_gym_ext.scar', gym.BASE_SCAR, ROOT/'p5_roster.py',
             ROOT/'smoke_gym.py', ROOT/'isolated_stage.py', ROOT/'hook/p6/catalog.csv',
             *(ROOT/'hook/p6').glob('*.scar'), *ROOT.glob('p6_*.py')]
    return {p.name: sha(p.read_bytes()) for p in files}


@contextmanager
def exclusive():
    need(BASE.resolve() == BASE, 'P6 root redirection')
    BASE.mkdir(exist_ok=True)
    with ExitStack() as stack:
        # A gap between P5 games must not be mistaken for a free pool.
        p5 = ROOT/'checkpoints_p5/pool.lock'
        for path, mode in [(BASE/'pool.lock', 'a+b'), (p5, 'rb')]:
            if mode == 'rb' and not path.exists():
                continue
            stream = stack.enter_context(path.open(mode))
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            stack.callback(msvcrt.locking, stream.fileno(), msvcrt.LK_UNLCK, 1)
        need(not any((p.info['name'] or '').lower() in ('coh2battle.exe', 'reliccoh2.exe')
                     for p in psutil.process_iter(['name'])), 'occupied game pool')
        guard()
        try:
            yield
        finally:
            guard()


@contextmanager
def attempt(branch, workers, host, n):
    log = branch/'attempts'/uuid.uuid4().hex
    log.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='.gym_pool_p6_', dir=ROOT) as tmp:
        pool = Pool(Path(tmp), log, workers, host, n)
        save(log/'engine.json', pool.versions)
        try:
            yield pool
        except Exception as exc:
            save(log/'failed.json', dict(error=str(exc)))
            raise


class Pool:
    def __init__(self, work, log, workers, host, n):
        self.work, self.log, self.workers = work, log, workers
        self.host, self.n = host, n
        self.versions = runtime()
        self.lock, self.failed = threading.Lock(), threading.Event()
        self.ready = 0.

    def one(self, entry):
        d, policy, role = entry
        with self.lock:
            need(not self.failed.is_set(), 'pool cancelled')
            time.sleep(max(0, self.ready-time.monotonic()))
            need(psutil.virtual_memory().available > 8*2**30, 'insufficient memory')
            self.ready = time.monotonic()+3.
        name = f'{d["episode_id"]}-{role}'
        out, dest = self.work/name, self.log/name
        out.mkdir()
        dest.mkdir()
        need(len(str(out)) < 195, 'path too long')
        task = dict(model=str(policy.model), sha=policy.sha, explore=role == 'train',
                    dll=self.versions[BRIDGE.name], roster=d)
        save(out/'task.json', task)
        save(dest/'task.json', task)
        try:
            res = subprocess.run([sys.executable, '-B', ROOT/'p6_worker.py', out], cwd=ROOT,
                                 creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True, text=True)
            (dest/'worker.log').write_text(res.stdout+res.stderr, 'utf8')
            for name in ('native.log', 'warnings.txt', 'result.json'):
                if (out/name).is_file():
                    shutil.copyfile(out/name, dest/name)
            need(not res.returncode, f'worker failed, see {dest}')
            r = read(out/'result.json')
            need(r['roster'] == d and r['explore'] is task['explore'] and r['model_sha'] == policy.sha
                 and r['gen'] == verify(policy, self.host, self.n) and r['bridge'] == task['dll']
                 and r['catalog'] == self.versions['catalog.csv'], 'worker provenance')
            binding = bind(d, r['players'])
            need(hashed(binding) == hashed(r['binding']), 'PID drift')
            file = out/'game.traj'
            r.update(role=role, v6=ppo.v6(file.read_bytes(), r))
            if role != 'train':
                file.unlink()
            save(dest/'result.json', r)
            print(dest.name, r['vp'], 'commands', r['v6']['cmd_ok'], flush=True)
            return r, file
        except BaseException:
            self.failed.set()
            raise

    def run(self, entries):
        need(entries and self.versions == runtime(), 'runtime drift')
        for d, policy, role in entries:
            validate(d)
            need(d['host'] == self.host and d['active_per_team'] == self.n and
                 role in ('train', 'trial', 'control', 'confirm', 'smoke'), 'unexpected mode or role')
            verify(policy, self.host, self.n)
        cap = min(self.workers, CAP[self.n], max(1, int((psutil.virtual_memory().available/2**30-12)/4.2)))
        with ThreadPoolExecutor(cap) as executor:
            items = list(executor.map(self.one, entries))
        need(self.versions == runtime() and len(items) == len(entries), 'incomplete or changed batch')
        return items
