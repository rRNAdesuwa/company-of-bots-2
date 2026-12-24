"""Read-only v7 index. Never extract subscription payloads or run their scripts."""
from pathlib import Path
import re, struct, zlib, hashlib, json

HERE = Path(__file__).resolve().parent
GYM = HERE.parents[1]
ROOT = GYM.parent
import sys
if str(GYM) not in sys.path:
    sys.path.insert(0, str(GYM))
from promoter_coh2.settings import SEED, RULES, COMMANDERS, GAME
ARCH = SEED / "engine/CoH2/Archives"
DOC = Path.home()/'Documents/My Games/Company of Heroes 2'
EVIDENCE = HERE/'evidence'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(name, data):
    EVIDENCE.mkdir(exist_ok=True)
    require(EVIDENCE.resolve().parent == HERE and Path(name).name == name, 'evidence path')
    dst = EVIDENCE/name
    require(not dst.is_symlink() and (not dst.exists() or dst.stat().st_nlink == 1), 'unsafe output')
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')


class Sga:
    def __init__(self, path):
        self.path = path
        with path.open('rb') as fp:
            head = fp.read(152)
            require(head[:12] == b'_ARCHIVE\x07\0\0\0', path)
            length, base = struct.unpack_from('<II', head, 140)
            require(length <= 64 << 20 and base >= 152 + length, path)
            toc = fp.read(length)
        t, nt, d, nd, f, nf, s, _ = struct.unpack_from('<8I', toc)
        require(d == t+nt*148, 'v7 drive table')
        self.drives = [toc[t+i*148:t+i*148+64].split(b'\0')[0].decode('ascii') for i in range(nt)]
        def name(offset):
            pos = s+offset
            return toc[pos:toc.index(b'\0', pos)].decode('utf8').replace('\\','/').lower()
        self.index = {}
        for j in range(nd):
            folder, _, _, start, end = struct.unpack_from('<5I', toc, d+20*j)
            require(start <= end <= nf, 'file range')
            for i in range(start, end):
                leaf, pos, packed, size, _, flag = struct.unpack_from('<5IH', toc, f+30*i)
                key = (name(folder)+'/'+name(leaf)).lstrip('/')
                self.index[key] = base+pos, packed, size, flag
        require(len(self.index) == nf, f'{path.name} duplicate paths')

    def read(self, name):
        offset, compressed, size, flag = self.index[name.lower()]
        require(max(compressed, size) <= 32 << 20, 'entry too large')
        with self.path.open('rb') as fp:
            fp.seek(offset)
            blob = fp.read(compressed)
        if flag >> 8:
            decoder = zlib.decompressobj()
            blob = decoder.decompress(blob, size+1)
            require(decoder.eof, 'invalid stream')
        require(len(blob) == size, name)
        return blob
