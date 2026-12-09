"""Copy three unchanged native cache files before a new private launch.

This is profile staging only. Cache contents do not establish account ownership,
inventory readiness, a valid OWN roster, or permission to start a native process.
There is no launcher, process access, inventory edit, or production integration.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import stat


W = Path(__file__).resolve().parents[2]
RUNTIME = W / 'audit/player_view_20261011/provider_span_runtime_v64/recovery_v13/diagnostics'
SOURCE = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/instances/lane_00/user')
CATALOGS = {
    'ItemCategoryCache-coh2-coh2.dat': (28125, '5db1a04e09fc137cf392ad99cfd4c045b6616fbac8fa0dfafc60d0442c5def4e'),
    'ItemBundlesCache-coh2-coh2.dat': (20605, '591c8e107d05703721e82b58d7b86e3662ba1e6b8aa77ff7a6273d9ae9409802'),
    'GetAvailableAchievementsCache-coh2-coh2.dat': (3823, '1858271e0502b93825d180e91a821583b35f035ee76820a256ae12284ced0178'),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def no_reparse(path):
    for item in (path, *path.parents):
        if item.exists() and os.lstat(item).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('catalog staging refuses reparse paths')


def fingerprint(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def checked_file(path, size, wanted):
    no_reparse(path)
    before = fingerprint(path)
    if not path.is_file() or before[2] != size:
        raise ValueError('catalog size/type changed: ' + str(path))
    with path.open('rb') as stream:
        raw = stream.read(size + 1)
    if len(raw) != size or digest(raw) != wanted or fingerprint(path) != before:
        raise ValueError('catalog bytes/identity changed: ' + str(path))
    return raw, before


def restore(target):
    """Stage into an E-only new diagnostic userdir; never overwrite a file."""
    target = Path(target).absolute()
    no_reparse(target)
    if target.drive.casefold() != 'e:' or not target.is_dir():
        raise ValueError('existing E diagnostic userdir required')
    try:
        relative = target.relative_to(RUNTIME)
    except ValueError as exc:
        raise ValueError('catalog destination outside private diagnostics') from exc
    if (len(relative.parts) != 3 or relative.parts[1:] != ('physical_instance', 'user')
            or not re.fullmatch(r'player_view_v23_[0-9a-f]{32}', relative.parts[0])):
        raise ValueError('exact new private diagnostic userdir required')
    output = target.parents[1]
    # Old diagnostics cannot be repaired in place, even after cleanup.
    for name in ('REPORT.json', 'PRE_MATCH_FRONTEND.json',
                 'POST_BOOTSTRAP_FRONTEND.json', 'COMMANDER_SELECTION_FAILED.json'):
        if (output / name).exists():
            raise ValueError('existing diagnostic lifetime cannot be reused')
    for name in ('warnings.log', 'loading.log'):
        if (target / name).exists():
            raise ValueError('native output already exists; prelaunch only')
    receipt_path = output / 'PRIVATE_CATALOG_PRELAUNCH_V65.json'
    if receipt_path.exists():
        raise ValueError('catalog staging already recorded')
    # Verify the whole source/destination set before the first mutation.
    pending = []
    for name, (size, wanted) in CATALOGS.items():
        origin, destination = SOURCE / name, target / name
        raw, before = checked_file(origin, size, wanted)
        existing = destination.exists()
        if existing:
            current, _ = checked_file(destination, size, wanted)
            if current != raw or destination.samefile(origin):
                raise ValueError('catalog must be an independent exact copy')
        pending.append((origin, destination, raw, before, existing))
    rows = []
    for origin, destination, raw, before, existing in pending:
        if not existing:
            with destination.open('xb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        copied, _ = checked_file(destination, len(raw), digest(raw))
        if (copied != raw or destination.samefile(origin)
                or fingerprint(origin) != before):
            raise ValueError('catalog staging did not preserve independent source bytes')
        rows.append(dict(source=str(origin), destination=str(destination),
                         bytes=len(raw), sha256=digest(raw),
                         action='verified_existing_independent_copy' if existing else 'copied_before_launch',
                         source_identity_before=list(before), source_unchanged=True,
                         source_hardlink=False))
    result = dict(schema='private_native_catalog_prelaunch_staging_v65',
                  files=rows, source_sha256=digest(Path(__file__).read_bytes()),
                  source_or_real_profile_written=False, F_write=False,
                  cache_content_interpreted=False, ownership_proved=False,
                  native_roster_or_activation_proved=False,
                  activation_gate_still_required=True, runtime_fix_proved=False,
                  native_launched_by_this_helper=False, training_resumed=False)
    with receipt_path.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    return dict(path=str(receipt_path), sha256=digest(receipt_path.read_bytes()),
                files=len(rows), bytes=sum(row['bytes'] for row in rows),
                native_roster_or_activation_proved=False, runtime_fix_proved=False)
