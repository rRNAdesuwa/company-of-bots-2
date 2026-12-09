"""Lossless, append-only player observations for a successor natural recorder.

This is evidence storage, never a source of hidden game information. It does
not make a failed/private episode eligible and does not impose a game cap.
"""
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode('utf8')


def validate_arrays(arrays):
    """Bind real actor dimensions and native support, including wait frames."""
    weights=arrays['production_weights']
    if weights.ndim!=1 or not len(weights) or weights.dtype!=np.float32 or not (weights>0).all():
        raise ValueError('invalid recorded production weights')
    # The live FRAME5 adapter deliberately stores features as float16, IDs as
    # int32 and actor kinds as int8. Retain those exact bytes; the trajectory
    # casts to f32/i64 later. Synthetic f32/i64 fixtures are also supported.
    specs={'features':((192,24),(np.float16,np.float32)),
           'blueprints':((192,),(np.int32,np.int64)),
           'present':((192,),(np.bool_,)),
           'actor_types':((192,),(np.int8,np.int64)),
           'scalar':((16,),(np.float32,)),
           'player_view_context':((192,),(np.float32,)),
           'production_support':((192,len(weights)),(np.bool_,))}
    for key in ('construction_actor','reserved_actor','retreat_actor','production_actor','public_point_target'):
        specs[key]=((192,),(np.bool_,))
    for key,(shape,dtypes) in specs.items():
        array=arrays[key]
        if array.shape!=shape or array.dtype not in dtypes or not np.isfinite(array).all():
            raise ValueError('invalid recorded input shape/dtype: '+key)
    if not np.array_equal(arrays['production_actor'],arrays['production_support'].any(-1)):
        raise ValueError('recorded production actor/support differ')
    if not arrays['public_point_target'].any() or (arrays['public_point_target'] & ~arrays['present']).any():
        raise ValueError('recorded public objective missing from actor frame')


class PlayerObservationJournal:
    """One durable record per model observation, including model waits."""
    def __init__(self, output):
        self.root = Path(output).resolve() / 'player_observations'
        self.root.mkdir(exist_ok=False)
        self.path = self.root / 'observations.jsonl'
        self.stream = self.path.open('xb')
        self.count = 0
        self.pixel_count = 0
        self.last_tick = -1
        self.chain = '0' * 64
        self.closed = False

    def capture(self, rgb, binding):
        """Retain exactly the verified normal-player RGB buffer, losslessly."""
        from PIL import Image
        if self.closed or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('invalid player pixel capture')
        if (binding.get('width'), binding.get('height')) != (rgb.shape[1], rgb.shape[0]):
            raise ValueError('player pixel dimensions differ')
        if not all(binding.get(k) is True for k in
                   ('full_resolution', 'no_crop', 'no_downsampling', 'seqlock_verified')):
            raise ValueError('unverified player pixel source')
        rgb_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        if rgb_sha != binding.get('rgb_sha256'):
            raise ValueError('player pixel payload differs')
        captured,read=binding['captured_at_unix_ns'],binding['read_at_unix_ns']
        if (type(captured) is not int or type(read) is not int or
                not 0<captured<=read<=time.time_ns()):
            raise ValueError('future player pixel observation')
        target = self.root / ('pixels_%09d.png' % self.pixel_count)
        with target.open('xb') as stream:
            Image.fromarray(rgb).save(stream, format='PNG', compress_level=1)
            stream.flush()
            os.fsync(stream.fileno())
        self.pixel_count += 1
        return dict(binding, path=str(target), file_sha256=sha(target),
                    storage='lossless_RGB8_PNG', training_eligible=False)

    def add(self, predicted):
        if self.closed:
            raise ValueError('player observation journal already closed')
        frame = predicted['frame']
        tick = frame['complete']
        view = frame['player_view']
        if type(tick) is not int or tick <= self.last_tick or view['completed_world_ticks'] != tick:
            raise ValueError('noncausal player observation')
        if view['schema'] != 'causal_player_view_v23':
            raise ValueError('wrong player observation schema')
        pixel = frame['player_pixels_binding']
        path = Path(pixel['path']).resolve()
        if not path.is_relative_to(self.root) or sha(path) != pixel['file_sha256']:
            raise ValueError('pixels are not bound to this observation journal')
        keys = ('features', 'blueprints', 'present', 'actor_types', 'scalar',
                'construction_actor', 'reserved_actor', 'retreat_actor',
                'production_actor', 'production_support', 'production_weights',
                'player_view_context')
        arrays = {k: np.asarray(frame[k]).copy() for k in keys}
        arrays['public_point_target'] = np.asarray([
            key[0] == 'entity' and key[1] in frame['public_point_bindings']
            for key in frame['keys']] + [False] * (192-len(frame['keys'])), dtype=bool)
        for key, array in arrays.items():
            if array.dtype.hasobject or not np.isfinite(array).all():
                raise ValueError('invalid recorded input: ' + key)
        validate_arrays(arrays)
        target = self.root / ('input_%09d.npz' % self.count)
        with target.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        body = dict(schema='player_model_observation_v23', index=self.count,
                    completed_tick=tick, player_view=view,
                    player_view_sha256=hashlib.sha256(canonical(view)).hexdigest(),
                    pixels=pixel, pixels_receipt=frame['player_pixels_receipt'],
                    fact_receipt=frame['player_view_fact_receipt'],
                    render_history=frame['render_history'],render_history_neural_receipt=frame['render_history_neural_receipt'],
                    domain_leaf_counts=frame['neural_domain_leaf_counts'],
                    canonical_input=dict(path=str(target), sha256=sha(target)),
                    wait=predicted['wait'], rl_decision=predicted.get('rl_decision'),
                    prediction=predicted.get('prediction'), sampling=predicted['sampling'],
                    prior_chain_sha256=self.chain, training_eligible=False)
        digest = hashlib.sha256(canonical(body)).hexdigest()
        self.stream.write(canonical(dict(body, chain_sha256=digest)) + b'\n')
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.count += 1
        self.last_tick = tick
        self.chain = digest
        return self.count - 1

    def close(self):
        if not self.closed:
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.stream.close()
            self.closed = True
        return dict(schema='player_observation_journal_v23', path=str(self.path),
                    sha256=sha(self.path), observations=self.count, pixels=self.pixel_count,
                    chain_sha256=self.chain, training_eligible=False,
                    no_observation_count_or_game_time_cap=True)


def verify_journal(path):
    """Stream the complete ledger; reject missing, reordered or edited inputs."""
    from PIL import Image
    path = Path(path).resolve()
    chain = '0' * 64
    count = 0
    last_tick = -1
    with path.open('rb') as stream:
        for line in stream:
            item = json.loads(line)
            digest = item.pop('chain_sha256')
            if (item['index'] != count or item['prior_chain_sha256'] != chain or
                    hashlib.sha256(canonical(item)).hexdigest() != digest or
                    item['completed_tick'] <= last_tick):
                raise ValueError('player observation chain mismatch')
            if hashlib.sha256(canonical(item['player_view'])).hexdigest() != item['player_view_sha256']:
                raise ValueError('player view changed')
            if item['player_view']['completed_world_ticks']!=item['completed_tick']:
                raise ValueError('player view tick differs')
            for binding in (item['pixels'], item['canonical_input']):
                bound = Path(binding['path']).resolve()
                if not bound.is_relative_to(path.parent) or sha(bound) != binding['file_sha256' if binding is item['pixels'] else 'sha256']:
                    raise ValueError('player observation file binding differs')
            with np.load(item['canonical_input']['path'],allow_pickle=False) as source:
                validate_arrays({key:source[key] for key in source.files})
            with Image.open(item['pixels']['path']) as source:
                if source.mode != 'RGB':
                    raise ValueError('player pixels changed format')
                rgb = np.asarray(source)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != item['pixels']['rgb_sha256']:
                raise ValueError('player pixels changed values')
            chain = digest
            last_tick = item['completed_tick']
            count += 1
    return dict(observations=count, chain_sha256=chain, sha256=sha(path))
