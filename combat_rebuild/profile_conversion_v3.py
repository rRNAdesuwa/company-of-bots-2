"""Bounded original-order conversion profile, separate from training sources."""
import argparse
import cProfile
import io
import json
from pathlib import Path
import pstats
import time
from types import FunctionType

from . import compact, compact_fast


class PrefixComplete(Exception):
    pass


def run(raw, reference, output, frames, optimized=False):
    raw, reference, output = map(Path, (raw, reference, output))
    if output.exists():
        raise ValueError('diagnostic output already exists')
    timings = []

    class Writer(compact.CompactWriter):
        def add(self, source, *args):
            started = time.perf_counter()
            result = super().add(source, *args)
            timings.append(time.perf_counter() - started)
            if len(self.rows) == frames:
                raise PrefixComplete()
            return result

    if optimized:
        from . import compact_fast_v2
        original = compact_fast_v2.convert
    else:
        original = compact_fast.convert
    convert = FunctionType(original.__code__, dict(original.__globals__, CompactWriter=Writer),
                           original.__name__, original.__defaults__, original.__closure__)
    profile = cProfile.Profile()
    started = time.perf_counter()
    completed = False
    try:
        profile.enable()
        convert(raw, output)
    except PrefixComplete:
        completed = True
    finally:
        profile.disable()
    if not completed:
        raise ValueError('not enough original frames for requested prefix')
    elapsed = time.perf_counter() - started
    profile.dump_stats(str(output / 'PROFILE.pstats'))
    text = io.StringIO()
    pstats.Stats(profile, stream=text).strip_dirs().sort_stats('cumulative').print_stats(45)
    (output / 'PROFILE.txt').write_text(text.getvalue(), encoding='utf-8')
    actual = [json.loads(x) for x in (output / 'INDEX.jsonl').read_bytes().splitlines()]
    expected = [json.loads(x) for x in (reference / 'INDEX.jsonl').read_bytes().splitlines()][:frames]
    if actual != expected:
        raise ValueError('profiled conversion differs from existing verified original-order prefix')
    for row in actual:
        compact.read_frame(output, row)
        if compact.sha(output / row['file']) != compact.sha(reference / row['file']):
            raise ValueError('compressed frame bytes differ')
    result = dict(raw=str(raw), reference=str(reference), frames=frames, optimized=optimized,
                  elapsed_profiled_seconds=elapsed, writer_profiled_seconds=timings,
                  identical_index_and_compressed_bytes=True,
                  all_prefix_frames_reloaded=True, whole_game_conversion=False,
                  training_source=False, data_deleted=False, at=time.time())
    compact.write_json(output / 'PROFILE_RESULT.json', result)
    print(json.dumps(result), flush=True)
    print(text.getvalue(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--frames', type=int, default=24)
    parser.add_argument('--optimized', action='store_true')
    args = parser.parse_args()
    run(args.raw, args.reference, args.output, args.frames, args.optimized)
