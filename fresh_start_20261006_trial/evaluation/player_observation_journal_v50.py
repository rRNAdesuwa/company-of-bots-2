"""Lossless, append-only player observations for a successor natural recorder.

This is evidence storage, never a source of hidden game information. It does
not make a failed/private episode eligible and does not impose a game cap.
"""
from pathlib import Path
import gzip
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
           'render_semantic_context':((192,),(np.float32,)),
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
        native = frame['render_semantic_snapshot']
        render = frame['render_semantic_binding']
        raw = canonical(native)
        if hashlib.sha256(raw).hexdigest() != render['native_snapshot_sha256']:
            raise ValueError('native semantic payload changed before journaling')
        from .player_render_admission_v50 import admit,compile_render
        admitted,receipt=admit(native,expected_size=render['viewport'])
        _,neural=compile_render(admitted)
        if dict(receipt,**neural)!=frame['render_semantic_receipt']:
            raise ValueError('render admission receipt changed')
        target=self.root/('render_%09d.json.gz' % self.count)
        with target.open('xb') as output:
            output.write(gzip.compress(raw,compresslevel=1,mtime=0));output.flush();os.fsync(output.fileno())
        render=dict(render,path=str(target),file_sha256=sha(target),storage='native_display_semantics_JSON_gzip')
        keys = ('features', 'blueprints', 'present', 'actor_types', 'scalar',
                'construction_actor', 'reserved_actor', 'retreat_actor',
                'production_actor', 'production_support', 'production_weights',
                'render_semantic_context')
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
        body = dict(schema='player_render_semantic_observation_v50', index=self.count,
                    completed_tick=tick, player_view=view,
                    player_view_sha256=hashlib.sha256(canonical(view)).hexdigest(),
                    render=render, render_receipt=frame['render_semantic_receipt'],
                    fact_receipt=frame['player_view_fact_receipt'],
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
        return dict(schema='player_render_semantic_journal_v50', path=str(self.path),
                    sha256=sha(self.path), observations=self.count, render_snapshots=self.count,
                    chain_sha256=self.chain, training_eligible=False,
                    no_observation_count_or_game_time_cap=True)


def verify_journal(path):
    """Recompute every native semantic admission; no image/OCR substitution."""
    from .player_render_admission_v50 import admit,compile_render
    path=Path(path).resolve();chain='0'*64;count=0;last_tick=-1;last_sequence=0
    with path.open('rb') as stream:
        for line in stream:
            item=json.loads(line);digest=item.pop('chain_sha256')
            if (item.get('schema')!='player_render_semantic_observation_v50' or
                item['index']!=count or item['prior_chain_sha256']!=chain or
                hashlib.sha256(canonical(item)).hexdigest()!=digest or item['completed_tick']<=last_tick):
                raise ValueError('semantic observation chain mismatch')
            if hashlib.sha256(canonical(item['player_view'])).hexdigest()!=item['player_view_sha256']:
                raise ValueError('permission-filtered facts changed')
            if item['player_view']['completed_world_ticks']!=item['completed_tick']:
                raise ValueError('semantic observation raw tick differs')
            for key,hashkey in [('render','file_sha256'),('canonical_input','sha256')]:
                binding=item[key];bound=Path(binding['path']).resolve()
                if not bound.is_relative_to(path.parent) or sha(bound)!=binding[hashkey]:
                    raise ValueError('semantic input archive binding differs')
            binding=item['render'];raw=gzip.decompress(Path(binding['path']).read_bytes());native=json.loads(raw)
            if hashlib.sha256(raw).hexdigest()!=binding['native_snapshot_sha256']:
                raise ValueError('native display semantics changed')
            captured=(native['filetime']-116444736000000000)*100
            step=binding['UI_step']
            if (native['pid']!=binding['pid'] or native['sequence']!=binding['native_sequence'] or
                native['sequence']<=last_sequence or captured!=binding['captured_at_unix_ns'] or
                not step['issued_at_unix_ns']+550000000<=step['render_not_before_unix_ns']<=captured<=binding['read_at_unix_ns'] or
                binding.get('no_RGB_or_OCR') is not True):
                raise ValueError('semantic native sequence or UI causal boundary differs')
            admitted,receipt=admit(native,expected_size=binding['viewport']);_,neural=compile_render(admitted)
            if dict(receipt,**neural)!=item['render_receipt']:
                raise ValueError('semantic display admission replay differs')
            with np.load(item['canonical_input']['path'],allow_pickle=False) as source:
                validate_arrays({key:source[key] for key in source.files})
            chain=digest;last_tick=item['completed_tick'];last_sequence=native['sequence'];count+=1
    return dict(observations=count,chain_sha256=chain,sha256=sha(path),no_RGB_or_OCR=True)
