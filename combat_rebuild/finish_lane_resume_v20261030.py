"""Replay preserved raw evidence; verify and hard-link a saved compact prefix.

The original partial directory is immutable. A fresh output receives verified
prefix bytes and newly converted suffix frames, then the original full checks
and action alignment. No observation or action admission rules are changed.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from types import FunctionType

from .compact import CompactWriter, canonical, encode, require, sha, write_json
from .compact_fast_v2 import convert as reference_convert
from .alignment import align


class ResumeWriter(CompactWriter):
    def __init__(self, output, *, binding, raw_output, prefix):
        self.prefix = Path(prefix)
        start = json.loads((self.prefix / 'START.json').read_bytes())
        require(start['binding'] == binding, 'saved prefix identity differs')
        require(Path(start['raw_output']).resolve() == Path(raw_output).resolve(), 'wrong raw source')
        require(start['raw_closed_sha256'] == sha(Path(raw_output) / 'RAW_JOURNAL_CLOSED_V94.json'),
                'saved prefix raw seal changed')
        pause = json.loads((self.prefix / 'USER_PAUSED_20261029.json').read_bytes())
        for name, proof in pause['files'].items():
            require(sha(self.prefix / name) == proof['sha256'], 'paused file changed: ' + name)
        self.prefix_bytes = (self.prefix / 'INDEX.jsonl').read_bytes()
        require(self.prefix_bytes.endswith(b'\n'), 'uncommitted index tail requires independent recovery')
        self.prefix_lines = self.prefix_bytes.splitlines(keepends=True)
        self.prefix_rows = [json.loads(line) for line in self.prefix_lines]
        require(len(self.prefix_rows) == pause['indexed_frames'], 'saved prefix count differs')
        require(all(row['index'] == i for i, row in enumerate(self.prefix_rows)), 'prefix index order')
        self.prefix_index_sha = sha(self.prefix / 'INDEX.jsonl')
        self.resume_started = time.time()
        self.last_resume_progress = 0
        super().__init__(output, binding=binding, raw_output=raw_output)
        self.progress(force=True)

    def progress(self, force=False):
        if not force and time.monotonic() - self.last_resume_progress < 3:
            return
        count = len(self.rows)
        phase = 'verifying_saved_prefix' if count < len(self.prefix_rows) else 'converting_suffix'
        record = dict(phase=phase, pid=os.getpid(), updated=time.time(), started=self.resume_started,
                      observations=count, complete=sum(bool(r['input_complete']) for r in self.rows),
                      saved_prefix_frames=len(self.prefix_rows),
                      verified_prefix_frames=min(count, len(self.prefix_rows)),
                      new_suffix_frames=max(0, count-len(self.prefix_rows)),
                      prefix=str(self.prefix), original_prefix_unchanged=True,
                      logical_bytes=self.logical_bytes, stored_bytes=self.stored_bytes,
                      prefix_data_hardlinked=True)
        write_json(self.output / 'RESUME_PROGRESS.json', record)
        write_json(self.output / 'PROGRESS.json', record)
        if count >= len(self.prefix_rows) and not (self.output / 'PREFIX_VERIFIED.json').exists():
            require(sha(self.prefix / 'INDEX.jsonl') == self.prefix_index_sha, 'original prefix changed')
            with (self.output / 'INDEX.jsonl').open('rb') as stream:
                require(stream.read(len(self.prefix_bytes)) == self.prefix_bytes, 'prefix bytes changed')
            write_json(self.output / 'PREFIX_VERIFIED.json', dict(at=time.time(), frames=len(self.prefix_rows),
                       original=str(self.prefix), original_index_sha256=self.prefix_index_sha,
                       original_index_bytes_preserved=True, every_prefix_frame_replayed_and_hash_verified=True))
        self.last_resume_progress = time.monotonic()

    def add(self, source, snapshot, receipt, facts, admission):
        index = len(self.rows)
        if index >= len(self.prefix_rows):
            result = super().add(source, snapshot, receipt, facts, admission)
            self.progress()
            return result
        require(source.pid == self.binding['pid'] and source.observer == self.binding['observer']
                and source.episode == self.binding['episode']
                and source.view_binding['process_create_time'] == self.binding['process_create_time'],
                'source identity changed')
        require(hashlib.sha256(canonical(facts)).hexdigest() == admission['admitted_sha256'],
                'admitted facts differ')
        end = receipt['completed_tick']
        require(not self.rows or end >= self.rows[-1]['completed_tick'], 'causal order regressed')
        if not self.terrain_written:
            import numpy as np
            arrays, terrain_receipt = source.terrain_tokens()
            original = json.loads((self.prefix / 'TERRAIN.json').read_bytes())
            require(terrain_receipt['dropped_source_samples'] == 0, 'terrain incomplete')
            require(canonical(terrain_receipt) == canonical(original['receipt']), 'terrain receipt changed')
            require(sha(self.prefix / 'terrain.npz') == original['sha256'], 'terrain bytes changed')
            with np.load(self.prefix / 'terrain.npz') as stored:
                require(set(stored.files) == set(arrays), 'terrain array keys differ')
                require(all(np.array_equal(stored[k], arrays[k], equal_nan=True) for k in arrays),
                        'terrain arrays differ')
            for name in ('terrain.npz', 'TERRAIN.json'):
                os.link(self.prefix / name, self.output / name)
            self.terrain_written = True
        bindings = dict(candidates=source.candidate_bindings(), menus=source.menu_bindings(),
                        static_blueprints=source.static_blueprint_bindings(),
                        production_blueprints=source.production_blueprint_bindings(),
                        ui_identities=source.ui_identity_bindings())
        frame = dict(schema='compact_admitted_facts_v1', index=index, completed_tick=end,
                     native_sequence=source.frame['sequence'], input_complete=admission['input_complete'],
                     facts=facts, bindings=bindings, receipt=receipt, admission=admission,
                     snapshot_sha256=hashlib.sha256(canonical(snapshot)).hexdigest(),
                     observer_row_sha256=hashlib.sha256(canonical(source.observer_row)).hexdigest(),
                     original_journal_index=index, all_admitted_facts_retained=True,
                     raster_input=False, training_eligible=False)
        raw = encode(frame)
        row = self.prefix_rows[index]
        require(hashlib.sha256(raw).hexdigest() == row['sha256'], 'replayed prefix frame differs: ' + str(index))
        require(row['completed_tick'] == end and row['native_sequence'] == source.frame['sequence']
                and row['input_complete'] == admission['input_complete'] and row['bytes'] == len(raw),
                'replayed prefix metadata differs')
        original_file = self.prefix / row['file']
        require(original_file.resolve().is_relative_to((self.prefix / 'frames').resolve()), 'invalid frame path')
        compressed = original_file.read_bytes()
        require(len(compressed) == row['stored_bytes'] and gzip.decompress(compressed) == raw,
                'saved prefix frame bytes differ')
        os.link(original_file, self.output / row['file'])
        with (self.output / 'INDEX.jsonl').open('ab') as stream:
            stream.write(self.prefix_lines[index])
            stream.flush()
        self.rows.append(row)
        self.logical_bytes += len(raw)
        self.stored_bytes += len(compressed)
        self.progress(force=len(self.rows) == len(self.prefix_rows))
        return row


def run(raw, output, prefix):
    def writer(*args, **kwargs):
        return ResumeWriter(*args, **kwargs, prefix=prefix)
    convert = FunctionType(reference_convert.__code__, dict(reference_convert.__globals__,
                           CompactWriter=writer, __file__=__file__),
                           reference_convert.__name__, reference_convert.__defaults__,
                           reference_convert.__closure__)
    convert(raw, output)
    require((Path(output) / 'PREFIX_VERIFIED.json').is_file(), 'prefix verification not complete')
    align(raw, output)
    write_json(Path(output) / 'RESUME_COMPLETE.json', dict(completed=True, finished=time.time(),
               original_prefix=str(prefix), original_data_preserved=True,
               full_original_conversion_and_alignment_checks_passed=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('raw'); parser.add_argument('output'); parser.add_argument('prefix')
    args = parser.parse_args()
    try:
        run(args.raw, args.output, args.prefix)
    except BaseException as error:
        if Path(args.output).is_dir():
            write_json(Path(args.output) / 'RESUME_FAILED.json', dict(at=time.time(), error=repr(error),
                       original_prefix_unchanged=True))
        raise
