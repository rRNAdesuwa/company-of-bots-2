"""SOURCE_ONLY exact-byte private diagnostic publisher; no native launch.

Only fresh private diagnostic run directories are eligible. Full runner source
closure, OS lifetime binding and independent QA remain separate gates.
"""
import hashlib
import os
import re
from pathlib import Path
from .production_counter_root_serialization_v1 import MAX_ROOT_BYTES
from .production_cost_isolated_runtime_v12 import DATA, raw_file, require

PRIVATE_ROOT = DATA / 'production_counter_isolated_v1' / 'runs'


def publish_exact_counter_root(m, k, run_directory, encoded):
    run_directory = Path(run_directory)
    require(run_directory.is_absolute() and run_directory.parent == PRIVATE_ROOT and
            re.fullmatch('[0-9a-f]{32}', run_directory.name) is not None,
            'exact fresh UUID private diagnostic run directory required')
    m.safe_path(run_directory, DATA)
    require(type(encoded) is dict and set(encoded) == {
        'serialized_root_bytes','serialized_root_sha256','serialized_root_byte_count',
        'fixed_root_byte_cap','exact_bytes_must_be_published_without_rewrapping',
        'native_execution','full_runner_source_closure_verified'}, 'exact encoded package shape')
    raw=encoded['serialized_root_bytes']
    require(type(raw) is bytes and 0 < len(raw) <= MAX_ROOT_BYTES and raw.endswith(b'\n'),
            'immutable bounded serialized root bytes required')
    require(type(encoded['serialized_root_byte_count']) is int and
            encoded['serialized_root_byte_count'] == len(raw) and
            encoded['fixed_root_byte_cap'] == MAX_ROOT_BYTES and
            encoded['exact_bytes_must_be_published_without_rewrapping'] is True and
            encoded['native_execution'] is False and
            encoded['full_runner_source_closure_verified'] is False,
            'exact root count/cap/source-only scope')
    require(hashlib.sha256(raw).hexdigest()==encoded['serialized_root_sha256'],
            'complete serialized root SHA before publication')
    path=run_directory/'COUNTER_RECEIPT.json'
    # Exclusive creation preserves an existing success or partial failure. No
    # rewrite, cleanup, retry, wrapper or extra duplicate payload is performed.
    with path.open('xb') as f:
        require(f.write(raw)==len(raw),'complete exact root write')
        f.flush();os.fsync(f.fileno())
    actual,ref=raw_file(m,k,path,MAX_ROOT_BYTES)
    require(actual==raw and ref['sha256']==encoded['serialized_root_sha256'],
            'complete original same-FD root readback')
    return dict(reference=ref,exact_serialized_bytes_published=True,
                rewrapped_or_appended=False,native_execution=False,
                full_runner_source_closure_verified=False)
