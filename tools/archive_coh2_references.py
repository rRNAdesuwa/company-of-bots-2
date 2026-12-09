"""Preserve software/doc references separately from verified per-match evidence."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid

WORKSPACE = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def copy_checked(source, target, archive, expected):
    if not target.resolve().is_relative_to(archive.resolve()):
        raise ValueError('destination escapes archive')
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f'existing evidence differs: {target}')
        return
    before = source.stat()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.' + uuid.uuid4().hex + '.partial')
    shutil.copy2(source, partial)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'source changed; partial retained: {source}')
    if digest(partial) != expected or digest(source) != expected:
        raise ValueError(f'hash mismatch; partial retained: {source}')
    if target.exists():
        raise FileExistsError(target)
    partial.rename(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=WORKSPACE/'archives/coh2_live')
    p.add_argument('--copy', action='store_true')
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    archive = args.out.resolve()
    if args.verify:
        records = json.loads((archive/'REFERENCES.json').read_text(encoding='utf-8'))['files']
        for record in records:
            target = archive/record['archive_path']
            if not target.resolve().is_relative_to(archive) or digest(target) != record['sha256']:
                raise ValueError(f'archived reference mismatch: {target}')
        print(json.dumps({'verified_reference_files': len(records), 'ok': True}))
        return
    inputs = []
    for folder in sorted((WORKSPACE/'releases').iterdir()):
        match = re.match(r'v0\.3\.(\d+)(?:-|$)', folder.name)
        if not match or not 11 <= int(match.group(1)) <= 26:
            continue
        release = folder/'release.json'
        meta = json.loads(release.read_text(encoding='utf-8-sig')) if release.exists() else {}
        exe = folder/'Coh2Train.exe'
        if exe.exists() and meta.get('sha256') and digest(exe) != meta['sha256']:
            raise ValueError(f'release metadata and EXE disagree: {folder}')
        for name in ['Coh2Train.exe', 'release.json', 'archive_verification.json', 'Coh2Train.settings.json']:
            source = folder/name
            if source.is_file():
                inputs.append((source, Path('software_references')/folder.name))
    for name in ['HANDOFF_COH2_FULL_ACTION_2026-09-22.md', 'COH2_GPU_RECHECK_2026-09-22.md',
                 'COH2_CONTINUATION_2026-09-22.md', 'COH2_LIVE_COMPARISON_2026-09-22.md',
                 'LARGE_POLICY_WIRING_2026-09-22.md', 'COH2_MODULAR_TRAINING_PLAN_2026-09-22.md',
                 'COH2_LIVE_ARCHIVE_2026-09-22.md']:
        source = WORKSPACE/'docs'/name
        if source.is_file():
            inputs.append((source, Path('documents')))
    records = []
    for source, parent in inputs:
        sha = digest(source)
        relative = parent/(source.stem + '_' + sha[:16] + source.suffix)
        records.append({'source': str(source), 'archive_path': relative.as_posix(),
                        'sha256': sha, 'size_bytes': source.stat().st_size})
    required = sum(r['size_bytes'] for r in records if not (archive/r['archive_path']).exists())
    probe = archive
    while not probe.exists():
        probe = probe.parent
    if shutil.disk_usage(probe).free-required < 12*1024**3:
        raise RuntimeError('archive would leave less than 12 GiB free')
    if not args.copy:
        print(json.dumps({'reference_files':len(records),'additional_bytes':required,'copy_performed':False}))
        return
    archive.mkdir(parents=True, exist_ok=True)
    for record in records:
        copy_checked(Path(record['source']), archive/record['archive_path'], archive, record['sha256'])
    result={'schema':'coh2-software-and-document-references-v1',
            'created_at':datetime.datetime.now().astimezone().isoformat(),
            'scope':'Historical software and document references. Presence does not prove every match used that exact executable; per-run original provenance remains authoritative. Playback has not been tested.',
            'files':records}
    raw=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    history=archive/'reference_manifests'
    history.mkdir(exist_ok=True)
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    (history/(stamp+'.json')).write_text(raw,encoding='utf-8')
    temporary=archive/('REFERENCES.'+uuid.uuid4().hex+'.partial')
    temporary.write_text(raw,encoding='utf-8')
    os.replace(temporary,archive/'REFERENCES.json')
    print(json.dumps({'reference_files':len(records),'copied_or_verified':True,'additional_bytes':required}))


if __name__ == '__main__':
    main()
