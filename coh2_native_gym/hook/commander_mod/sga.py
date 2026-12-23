"""Read-only v7 index. Never extract subscription payloads or run their scripts."""
from pathlib import Path
from collections import Counter
import re, struct, zlib, hashlib, json

HERE = Path(__file__).resolve().parent
GYM = HERE.parents[1]
ROOT = GYM.parent
POOL = Path('F:/Programs/Promoter_Game_training/coh2training')
SEED = POOL/'native_gym_workers/sov_d2_fix_1215_w00'
ARCH = SEED/'engine/CoH2/Archives'
RULES = POOL/'fresh_start_20261004/rules/blueprints.jsonl'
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


def inspect(path):
    a = Sga(path)
    info, = [x for x in a.index if x.endswith('.info')]
    meta = a.read(info).decode('utf-8-sig','replace')
    title = re.search(r'(?im)^\s*name\s*=\s*"([^"]*)', meta)
    tables = Counter(k.split('/')[1] for k in a.index if k.startswith('attrib/'))
    scripts = Counter()
    masks, indicators = Counter(), Counter()
    for key in a.index:
        if not key.endswith(('.win','.lua','.scar','.ai','.squadai')):
            continue
        body = a.read(key).decode('utf8','replace')
        body = re.sub(r'--\[\[.*?\]\]|--[^\r\n]*', '', body, flags=re.S)
        if key.endswith('.win'):
            rule = re.search(r'(?i)\bpermitted_categories\s*=\s*([^\r\n]+)', body)
            masks[''.join(rule[1].split()) if rule else 'default'] += 1
        else:
            scripts.update(re.findall(r'\b((?:Player|Cmd|Command|AI|UI|Squad|Entity|World)_\w+)\s*\(', body))
            for label, regex in [('doctrine',r'doctrine'), ('commander',r'commander'),
                                ('cooldown',r'cooldown|recharge'), ('cp', r'\bRT_Command\b')]:
                indicators[label] += len(re.findall(regex, body, re.I))
    tags = Counter()
    for k in a.index:
        if k.endswith('.rgd') and re.search(r'commander|doctrine|tactic|call_?in|command_point', k):
            tags[k.split('/')[1]] += 1
    return dict(name=title[1][:110] if title else None, kind=path.parents[1].name, sha256=sha(path),
                guid=Path(info).stem, refs=sorted(set(re.findall(r'\b[0-9a-fA-F]{32}\b',meta))),
                entries=len(a.index), drives=a.drives, tables=tables, paths_by_keyword=tags, masks=masks,
                tokens=indicators, calls={k:v for k,v in sorted(scripts.items()) if re.search(
                    r'Ability|Upgrade|Resource|Pop|Spawn|Production|CommandAvailability|^AI_|Button|Panel|BuildSquad', k)})


if __name__ == '__main__':
    report = {}
    for family in ('gamemode','tuning'):
        for path in sorted((DOC/'mods'/family/'subscriptions').glob('*.sga')):
            row = report[path.stem] = inspect(path)
            print(path.stem, row['name'], row['drives'], row['masks'], [row['tables'][n] for n in
                  ('army','commander','commander_ability','upgrade','abilities','ai_ability')],row['tokens'])
    save('subscriptions.json', report)
