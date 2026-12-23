"""Read-only 5B roots, deterministic widening, immutable per-size seeds."""
from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'checkpoints_p6'
BUILD = ROOT / 'hook/build/p6'
HOSTS = ('soviet', 'german')
PINS = {
    'soviet': ('53981b4b0955452bb372d97ef73d24ce',
               '353c2c714b5cded5feb4ec1a8fa63bfa03e952e4f91221549748c1d2b20d2779',
               'ff48f37af89838e75c780c4283518562496485ef1e6a396062654382d7328659',
               'c0ab9adc8284e03347d89d88740dcf761557ef70d7498f687b61532e7bb93d88'),
    'german': ('31681f9fa85c4b6186bc6a3c96a1c594',
               '22d8f8774820e2e763c2de8e42108e60d06d126371c07635aa87ff29dbcfd0f1',
               '1632e3317d25df1e93e03d5470d41646de7c82ec711e14cdc8d096b0c547d1c8',
               '65814112f98a78a4fae4e69fb119888f06ac2341e4d280200e98ae7a48bfda07')}
MAGIC = b'COH2TEAM_CFC_V2\0'
OPT = 0x36504F54
HEADER = struct.Struct('<16s4if3i')
ADAM = struct.Struct('<I8i')
N, V = 304641, 21730
OLD_N, OLD_V = 97961, 12066
BRAINS = ((52, 64, 64, 116, 112, 128, 30, 64),
          (48, 44, 48, 64, 80, 96, 16, 48))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Policy:
    model: Path
    opt: Path
    sha: str
    opt_sha: str


def source(host):
    key, manifest, model, opt = PINS[host]
    root = ROOT/'checkpoints_p5/p5_main'/host
    folder = root/'versions'/key
    record = (folder/'manifest.json').read_bytes()
    need(json.loads((root/'accepted.json').read_bytes()) == dict(id=key, manifest=manifest)
         and sha(record) == manifest and json.loads(record)['phase'] == '5B'
         and json.loads(record)['gate']['passed'], '5B acceptance mismatch')
    p = Policy(folder/'model.bin', folder/'state.opt', model, opt)
    need(sha(p.model.read_bytes()) == model and sha(p.opt.read_bytes()) == opt, '5B weight/state mismatch')
    return p


def weights(path, host, n, digest):
    blob = path.read_bytes()
    magic, fac, gen, size, count, wr, version, a, b = HEADER.unpack_from(blob)
    need(sha(blob) == digest and magic == MAGIC and fac == HOSTS.index(host)
         and size == n and n in (2, 3, 4) and count == N and version == 2
         and gen >= 0 and wr == 0 and a == b == 0 and len(blob) == 48+4*N
         and np.isfinite(np.frombuffer(blob, '<f4', offset=48)).all(), 'v2 model mismatch')
    return gen


def opt_state(path, host, n, gen):
    blob = path.read_bytes()
    tag, side, size, generation, *steps = ADAM.unpack_from(blob)
    need((tag, side, size, generation) == (OPT, HOSTS.index(host), n, gen)
         and len(blob) == ADAM.size+8*N+12*V+4 and min(steps) >= 0
         and np.isfinite(np.frombuffer(blob, '<f4', offset=ADAM.size)[:-1]).all(), 'v2 optimizer mismatch')
    moments = np.frombuffer(blob, '<u4', 2*N, ADAM.size).reshape(2, N)
    need((moments[1].view('<f4') >= 0).all(), 'negative second moment')
    return np.array(steps), moments


def verify(policy, host, n):
    gen = weights(policy.model, host, n, policy.sha)
    need(sha(policy.opt.read_bytes()) == policy.opt_sha, 'optimizer SHA')
    opt_state(policy.opt, host, n, gen)
    return gen


class Wider:
    """Row-major embedding. Clones have independent outputs initially weighted zero."""
    def __init__(self, raw):
        self.raw = raw
        self.parts = []

    def matrix(self, rows, new_rows, columns, clone=False):
        width = sum(old for old, _ in columns)
        count = rows*width
        old = self.raw[:count].reshape(rows, width)
        self.raw = self.raw[count:]
        new = np.zeros((new_rows, sum(new for _, new in columns)), '<f4')
        i = j = 0
        for before, after in columns:
            new[:rows, j:j+before] = old[:, i:i+before]
            i += before
            j += after
        if clone:
            new[rows:] = new[np.arange(new_rows-rows) % rows]
        self.parts.append(new.ravel())

    def bias(self, old, new, clone=False):
        self.matrix(old, new, [(1, 1)], clone)

    def finish(self, count):
        data = np.concatenate(self.parts)
        need(not self.raw.size and data.size == count and np.isfinite(data).all(), 'layout')
        return data.tobytes()


def actor(raw):
    w = Wider(raw)
    for x, h, d, X, H, D, out, _ in BRAINS:
        for _ in range(2):
            w.matrix(h, H, [(x, X), (h, H)], True)
            w.bias(h, H, True)
        w.matrix(8, 8, [(h, H)])
        w.bias(8, 8)
        for _ in range(8):
            w.matrix(d, D, [(h, H)], True)
            w.bias(d, D, True)
            w.matrix(out, out, [(d, D)])
            w.bias(out, out)
    w.matrix(24, 64, [(44, 80), (16, 32)], True)
    w.bias(24, 64, True)
    w.matrix(1, 1, [(24, 64)])
    w.bias(1, 1)
    return w.finish(N)


def critic(raw):
    w = Wider(raw)
    for x, h, _, X, H, _, _, c in BRAINS:
        w.matrix(c, c, [(x, X), (h, H)])
        w.bias(c, c)
        w.bias(c, c)
        w.bias(1, 1)
    return w.finish(V)


def convert(host, n):
    need(type(n) is int and 2 <= n <= 4, 'team model required')
    p = source(host)
    data, opt = p.model.read_bytes(), p.opt.read_bytes()
    tag, fac, gen, stage, count = HEADER.unpack_from(data)[:5]
    need(tag.rstrip(b'\0') == b'COH2LNNMOE_V1' and (fac, stage, count) == (HOSTS.index(host), 2, OLD_N)
         and struct.unpack_from('<I', opt)[0] == 0x4e4f5033
         and len(opt) == 24+8*OLD_N+12*OLD_V+4, '5B input layout')
    policy = HEADER.pack(MAGIC, fac, gen, n, N, 0., 2, 0, 0) + actor(np.frombuffer(data, '<f4', offset=48))
    value = critic(np.frombuffer(opt, '<f4', OLD_V, 24+8*OLD_N))
    # Retain both learned values. New tasks start with clean clocks and moments.
    state = ADAM.pack(OPT, fac, n, gen, 0, 0, 0, 0, 0) + bytes(8*N) + value + bytes(8*V+4)
    return policy, state


def seed(host, n):
    if n == 1:
        return source(host)
    data, opt = convert(host, n)
    folder = BASE/host/f'{n}v{n}'/'seed'
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            staging = Path(tmp)/'seed'
            staging.mkdir()
            (staging/'model.bin').write_bytes(data)
            (staging/'state.opt').write_bytes(opt)
            staging.rename(folder)
    policy = Policy(folder/'model.bin', folder/'state.opt', sha(data), sha(opt))
    verify(policy, host, n)
    return policy


def protection_report():
    file = ROOT/'multi_faction_team_audit/protected.json'
    need(sha(file.read_bytes()) == '79750a96cfdd44bd3b660f4550b99fc1a106473db60c3b1d44d17b7de10fb6ed', 'guard manifest changed')
    items = json.loads(file.read_bytes())
    need(len(items) == 126, 'guard count')
    mismatches = {}
    for key, expected in items.items():
        path = ROOT.parent/key
        try:
            st = path.stat()
            current = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha(path.read_bytes()))
        except FileNotFoundError:
            current = None
        if current != expected:
            mismatches[key] = dict(expected=expected, actual=current)
    p5 = sha((ROOT/'hook/build/p5/bin/Release/coh2_fastsim_bridge.dll').read_bytes())
    need(p5 == 'fbab6f5b071831167ff5cf61169146e8bd3f7daadfa18e6fa4509c4128bbf95a', 'P5 DLL drift')
    for host in HOSTS:
        source(host)
    return dict(count=len(items), matched=len(items)-len(mismatches), differences=mismatches,
                p5_bridge=p5, accepted={k: list(v) for k, v in PINS.items()})


def guard():
    report = protection_report()
    need(not report['differences'], f"protected files changed {report['differences']}")
    return report['count']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    report = protection_report()
    print(json.dumps(report, indent=2))
    if report['differences']:
        raise SystemExit(2)
    if not args.verify_only:
        for host in HOSTS:
            for size in range(1, 5):
                print(host, size, seed(host, size).sha)
