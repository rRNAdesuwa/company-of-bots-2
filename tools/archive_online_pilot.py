"""Immutable online CoH2 pilot archive. Plan by default; copy only after finish.

Uses the existing live archiver's no-reparse, double-SHA, no-overwrite and 12 GiB
reserve primitives. A failed experiment is retained, not called a successful
training run. Rec file presence never certifies replay playback.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat

import archive_coh2_live as arc


SCHEMA = 'coh2-online-pilot-archive-v1'
FINAL_PHASES = {'completed', 'failed', 'no_signal', 'no_parameter_change', 'stopped_at_game_boundary'}


def processes():
    import psutil
    found = []
    for process in psutil.process_iter(['pid', 'cmdline']):
        try:
            command = process.info.get('cmdline') or []
            text = ' '.join(command).casefold()
            if any(marker in text for marker in ('run_parallel_online_pilot', 'update_online_policy',
                    'run_full_policy_live', '--evaluate-model')):
                found.append({'pid': process.pid, 'cmdline': command})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def source_files(root):
    """Bounded to one pilot; never traverse private engine trees or links."""
    pending, files, skipped = [arc.safe_chain(root)], [], []
    while pending:
        folder = pending.pop()
        for entry in sorted(os.scandir(folder), key=lambda item: item.name.casefold()):
            path = Path(entry.path)
            if arc.is_reparse(path):
                skipped.append({'path': str(path), 'reason': 'reparse'})
            elif entry.is_dir(follow_symlinks=False):
                if entry.name.casefold() in arc.SKIP_DIRS:
                    skipped.append({'path': str(path), 'reason': 'excluded_directory'})
                else:
                    pending.append(path)
            elif entry.is_file(follow_symlinks=False) and (path.suffix.casefold() in arc.EVIDENCE_SUFFIXES | {'.pt', '.rec', '.partial'} or path.name == 'STOP'):
                files.append(path)
    return sorted(files, key=lambda path: str(path).casefold()), skipped


def path_strings(value, suffix):
    if isinstance(value, dict):
        for nested in value.values():
            yield from path_strings(nested, suffix)
    elif isinstance(value, list):
        for nested in value:
            yield from path_strings(nested, suffix)
    elif isinstance(value, str) and value.casefold().endswith(suffix) and Path(value).is_absolute():
        yield value


def build_plan(root, out, extras=(), *, active=None):
    root, out = arc.safe_chain(root), arc.safe_chain(out)
    if out == root or root in out.parents:
        raise arc.ArchiveError('archive output must be outside source pilot')
    status = arc.read_json(root / 'status.json')
    active = processes() if active is None else active
    eligible = (status.get('phase') in FINAL_PHASES and bool(status.get('finished_at'))
                and not arc.root_is_active(root, active))
    if not eligible:
        return {'schema': SCHEMA, 'eligible': False, 'source_root': str(root), 'out': str(out),
                'phase': status.get('phase'), 'reason': 'pilot_unfinished_or_active', 'files': []}
    files, skipped = source_files(root)
    records, missing, models, games = {}, [], {}, []

    def add(path, relative, role, expected=None):
        try:
            record = arc.file_record(path, relative, role)
            if expected and record['sha256'] != expected:
                raise arc.ArchiveError('expected SHA256 mismatch')
            previous = records.get(relative)
            if previous and previous['sha256'] != record['sha256']:
                raise arc.ArchiveError('two different sources map to one destination')
            records.setdefault(relative, record)
            return record
        except (OSError, arc.ArchiveError) as exc:
            missing.append({'source': str(path), 'expected_sha256': expected, 'role': role, 'reason': str(exc)})
            return None

    def model(path, expected=None, role='policy'):
        if not path:
            missing.append({'role': role, 'reason': 'missing associated model path', 'expected_sha256': expected})
            return None
        # Only the exact expected digest may recover a historical policy.
        candidates = [Path(path)]
        if expected and role == 'policy':
            candidates.append(arc.WS / 'archives/coh2_live/models' / f'{expected}.pt')
        failures = []
        for candidate in candidates:
            try:
                digest, _ = arc.stable_hash(candidate)
                if expected and digest != expected:
                    raise arc.ArchiveError('expected SHA256 mismatch')
                relative = f'{"critics" if role == "critic" else "models"}/{digest}.pt'
                record = add(candidate, relative, role, expected)
                if record:
                    models[str(path)] = {'path': relative, 'sha256': digest,
                        'identity': 'confirmed' if expected else 'unverified_no_expected_digest', 'role': role}
                    return models[str(path)]
            except (OSError, arc.ArchiveError) as exc:
                failures.append({'candidate': str(candidate), 'reason': str(exc)})
        missing.append({'source': str(path), 'expected_sha256': expected, 'role': role, 'candidate_failures': failures})
        return None

    model(status.get('initial_checkpoint'), status.get('initial_checkpoint_sha256'))
    if status.get('final_checkpoint'):
        model(status['final_checkpoint'], status.get('final_checkpoint_sha256'))
    # Update reports bind both policy and separate critic to exact output bytes.
    for path in files:
        if path.name == 'update_report.json':
            update = arc.read_json(path)
            for role, artifact in update.get('artifacts', {}).items():
                if role in ('policy', 'critic'):
                    model(artifact.get('path'), artifact.get('sha256'), role)
    for path in files:
        if path.suffix.casefold() == '.pt':
            if str(path) not in models:
                model(path, role='critic' if path.name == 'critic.pt' else 'policy')
        elif path.suffix.casefold() == '.rec':
            digest, _ = arc.stable_hash(path)
            add(path, f'replays/{digest}.rec', 'replay')
        else:
            add(path, 'evidence/' + path.relative_to(root).as_posix(), 'pilot_evidence')
        if path.name != 'report.json':
            continue
        report = arc.read_json(path)
        if report.get('schema') != 'typed-policy-human-vs-standard-ai-v1':
            continue
        checkpoint = model(report.get('checkpoint'), report.get('checkpoint_sha256'))
        replay_refs = []
        for replay in sorted(set(path_strings(report.get('terminal', {}), '.rec'))):
            try:
                digest, _ = arc.stable_hash(replay)
                record = add(replay, f'replays/{digest}.rec', 'replay')
                if record:
                    replay_refs.append({'path': record['destination'], 'sha256': digest})
            except (OSError, arc.ArchiveError) as exc:
                missing.append({'source': replay, 'role': 'replay', 'reason': str(exc)})
        games.append({'source_root': str(path.parent), 'report': 'evidence/' + path.relative_to(root).as_posix(),
            'ok': report.get('ok'), 'failure': report.get('failure'), 'checkpoint': checkpoint,
            'replays': replay_refs, 'replay_missing': not bool(replay_refs), 'replay_playback_verified': False,
            'terminal_reason': report.get('terminal', {}).get('terminal_reason'),
            'terminal_tickers': report.get('terminal', {}).get('team_tickers')})
    exe = status.get('exe')
    if exe:
        add(exe, 'software/Coh2Train.exe', 'runtime_executable', status.get('exe_sha256'))
        names = ['release.json', 'archive_verification.json', 'certificate_gate.json',
                 'live_validation.json', 'Coh2Train.settings.json']
        names += sorted(path.name for path in Path(exe).parent.glob('source_delta_from_*.json'))
        for name in names:
            source = Path(exe).parent / name
            if source.is_file():
                add(source, 'software/' + name, 'software_metadata')
    for source, digest in status.get('source_sha256', {}).items():
        # The exact runtime EXE also preserves every bundled src/tools/SCAR file.
        add(source, f'sources/{digest}_{Path(source).name}', 'executed_source', digest)
    for source in extras:
        source = arc.absolute(source)
        add(source, 'extra_evidence/' + source.name, 'explicit_extra_evidence')
    planned = sorted(records.values(), key=lambda row: row['destination'])
    pending = [record for record in planned if not arc.check_existing(out, record)]
    manifest = {'schema': SCHEMA, 'source_root': str(root), 'phase': status.get('phase'),
        'finished_at': status.get('finished_at'), 'failure': status.get('failure'),
        'files': planned, 'models': models, 'games': games, 'missing': missing, 'skipped': skipped,
        'replay_playback_verified': False, 'source_evidence_includes_exact_exe_payload': bool(exe),
        'summary': {'games': len(games), 'failed_games': sum(game['ok'] is not True for game in games),
            'games_without_replay': sum(game['replay_missing'] for game in games),
            'unique_policy_files': sum(row['role'] == 'policy' for row in planned),
            'unique_critic_files': sum(row['role'] == 'critic' for row in planned),
            'complete': not missing and all(not game['replay_missing'] for game in games)}}
    existing_manifest = out / 'manifest.json'
    if existing_manifest.exists() and existing_manifest.read_bytes() != arc.json_bytes(manifest):
        raise arc.ArchiveError('immutable pilot manifest differs; use a new revision or addendum')
    return {'schema': SCHEMA, 'eligible': True, 'source_root': str(root), 'out': str(out),
        'phase': status.get('phase'), 'files': planned, 'manifest': manifest,
        'pending_files': len(pending), 'pending_bytes': sum(row['size_bytes'] for row in pending),
        'reserve_bytes': arc.MIN_RESERVE}


def execute(plan):
    if not plan['eligible']:
        raise arc.ArchiveError('refusing unfinished or active pilot')
    root, out = Path(plan['source_root']), Path(plan['out'])
    if arc.root_is_active(root, processes()):
        raise arc.ArchiveError('pilot became active after planning')
    arc.require_space(out, plan['pending_bytes'])
    for record in plan['files']:
        arc.copy_verified(record, out)
    # Including status.json in the stability audit prevents late phase changes.
    for record in plan['files']:
        digest, info = arc.stable_hash(record['source'])
        if digest != record['sha256'] or info != record['source_stat']:
            raise arc.ArchiveError('source changed before manifest publication')
    arc.write_new_verified(out / 'manifest.json', arc.json_bytes(plan['manifest']))
    return verify(out)


def verify(out):
    out = arc.safe_chain(out)
    manifest = arc.read_json(out / 'manifest.json')
    if manifest.get('schema') != SCHEMA:
        raise arc.ArchiveError('wrong online archive schema')
    checked = 0
    for record in manifest['files']:
        if not arc.check_existing(out, record):
            raise arc.ArchiveError('missing archived file: ' + record['destination'])
        checked += 1
    # Only destination-side unfinished copy files count as partial publication.
    # A source's original .partial is legitimate failed-experiment evidence.
    expected = {record['destination'] for record in manifest['files']}
    partials, pending = [], [out]
    while pending:
        for entry in os.scandir(pending.pop()):
            path = Path(entry.path)
            if arc.is_reparse(path):
                raise arc.ArchiveError('archive contains a reparse path: ' + str(path))
            if entry.is_dir(follow_symlinks=False):
                pending.append(path)
            elif path.name.endswith('.partial') and path.relative_to(out).as_posix() not in expected:
                partials.append(str(path))
    if partials:
        raise arc.ArchiveError('partial archive artifacts remain: ' + ', '.join(partials))
    return {'schema': SCHEMA, 'verified': True, 'files_checked': checked,
        'experiment_phase': manifest['phase'], 'archive_summary': manifest['summary'],
        'source_files_needed_for_verification': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--extra-evidence', type=Path, nargs='*', default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--copy', action='store_true')
    mode.add_argument('--verify', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    out = args.out or arc.WS / 'archives/coh2_online' / args.root.name
    if args.verify:
        result = verify(out)
    else:
        result = build_plan(args.root, out, args.extra_evidence)
        if args.copy:
            result = execute(result)
    if args.report:
        arc.write_new_verified(args.report, arc.json_bytes(result))
    summary = {key: value for key, value in result.items() if key not in ('files', 'manifest')}
    if 'manifest' in result:
        summary['archive_summary'] = result['manifest']['summary']
        summary['missing'] = result['manifest']['missing']
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
