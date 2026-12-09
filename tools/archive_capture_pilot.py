"""Retain the completed capture pilot, including unsuccessful variants and cache."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from archive_coh2_live import stable_hash, safe_chain, json_bytes

WS = Path(__file__).absolute().parents[1]
ROOT = Path('D:/data/coh2training/runtime/modular_capture_pilot_20260922')
REPO = WS / 'moved/C/Users/rRNA/Documents/ChatGPT/Promoter'
OUT = WS / 'archives/coh2_modules/capture_pilot_20260922'


def main():
    # A completed archive is immutable. Later analyses belong in an addendum.
    if OUT.exists():
        raise FileExistsError(f'Archive already exists: {OUT}')
    files = {}
    required = ['pilot_manifest.json', 'training_admission_v1.json',
                'dataset_v1/segments.jsonl', 'dataset_v1/summary.json',
                'independent_audit_v1.json', 'independent_audit_v2.json',
                'final_regression.log']
    for name in required:
        files['evidence/' + name] = ROOT / name
    for variant in ('policy_v1', 'policy_balanced_v2'):
        report = json.loads((ROOT / variant / 'report.json').read_text(encoding='utf-8-sig'))
        if report.get('ok') is not True or report.get('runtime_integrated') is not False:
            raise ValueError(f'Not a completed independent offline experiment: {variant}')
        for path in sorted((ROOT / variant).rglob('*')):
            if path.is_file():
                files['evidence/' + path.relative_to(ROOT).as_posix()] = path
    for path in sorted(ROOT.glob('*.log')):
        files['evidence/' + path.name] = path
    for name in ['skill_policy.py', 'skill_segments.py', 'large_observation.py',
                 'command_binding.py', 'action_parameters.py']:
        files['source/src/promoter_coh2/' + name] = REPO / 'src/promoter_coh2' / name
    for name in ['prepare_skill_segments.py', 'train_skill_policy.py']:
        files['source/tools/' + name] = REPO / 'tools' / name
    for name in ['test_skill_policy.py', 'test_skill_segments.py']:
        files['source/tests/' + name] = REPO / 'tests' / name
    for name in ['train_capture_balanced_pilot.py', 'test_train_capture_balanced_pilot.py', 'audit_capture_pilot.py', 'archive_capture_pilot.py', 'archive_coh2_live.py']:
        files['workspace_tools/' + name] = WS / 'tools' / name
    for name in ['capture_review_queue_20260922.json', 'capture_balanced_runner_validation_20260922.json',
                 'capture_module_independent_review_20260922.json']:
        files['evidence/reviews/' + name] = WS / 'experimental' / name
    for name in ['COH2_MODULAR_PILOT_2026-09-22.md', 'COH2_MODULAR_TRAINING_PLAN_2026-09-22.md']:
        files['docs/' + name] = WS / 'docs' / name
    rows = []
    for relative, source in files.items():
        digest, info = stable_hash(source)
        rows.append({'path': relative, 'source': str(source), 'sha256': digest, **info})
    total = sum(r['size_bytes'] for r in rows)
    if shutil.disk_usage(WS).free - total < 12 * 1024**3:
        raise OSError('Archive would breach the 12 GiB disk reserve')
    safe_chain(OUT)
    OUT.mkdir(parents=True, exist_ok=False)
    for row in rows:
        source = Path(row['source'])
        target = safe_chain(OUT / row['path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        if stable_hash(target)[0] != row['sha256'] or stable_hash(source)[0] != row['sha256']:
            raise ValueError(f'Copy/source identity changed: {source}')
    manifest = {'schema': 'coh2-offline-module-archive-v1', 'experiment': ROOT.name,
                'file_count': len(rows), 'size_bytes': total, 'files': rows,
                'all_copies_sha256_verified': True, 'runtime_integrated': False,
                'raw_game_sources_copied': False, 'frozen_features_copied': True,
                'failed_control_variant_retained': True, 'gameplay_improvement_proven': False,
                'notes': ['These are offline task experts, not live-tested complete game policies.',
                          'The v1 all-continue failure remains in the archive.',
                          'Raw observations remain at their recorded original paths; the causal feature cache is copied.',
                          'Source code dependencies refer to the project environment; no standalone package claim.']}
    (OUT / 'manifest.json').write_bytes(json_bytes(manifest))
    print(json.dumps({'archive': str(OUT), 'files': len(rows), 'bytes': total,
                      'all_sha256_verified': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
