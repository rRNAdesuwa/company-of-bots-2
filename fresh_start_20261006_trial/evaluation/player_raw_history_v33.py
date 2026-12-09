"""Read-only raw-byte replay successor; omit the expensive CPU RGB copy only.

Protocol, hash chain, decompression, XOR predecessor and byte hashes stay
identical to V24. Color conversion moves to the neural encoder's device.
"""
from pathlib import Path
import hashlib
import json
import zlib
import numpy as np


def replay_raw_slice(receipt, state=None):
    begin, end = receipt['first_index'], receipt['end_index']
    last = previous = None
    chain = '0' * 64
    index = offset = 0
    if state and state.get('path') == receipt['path'] and state.get('index') == begin:
        index, offset, last, chain, previous = (begin, state['offset'], state['last'],
                                                state['chain'], state['previous'])
    with Path(receipt['data_path']).open('rb') as data, Path(receipt['path']).open('rb') as ledger:
        ledger.seek(offset)
        while index < end:
            line = ledger.readline()
            if not line:
                raise ValueError('render history missing manifest record')
            row = json.loads(line)
            digest = row.pop('chain_sha256')
            if (row['prior_chain_sha256'] != chain or
                    hashlib.sha256(json.dumps(row, sort_keys=True, separators=(',', ':')).encode()).hexdigest() != digest):
                raise ValueError('render history chain differs')
            if last is not None and row['sequence'] != last + 1:
                raise ValueError('render history missing frame')
            data.seek(row['offset'])
            compressed = data.read(row['bytes'])
            if hashlib.sha256(compressed).hexdigest() != row['compressed_sha256']:
                raise ValueError('render history compressed payload differs')
            compression = row.get('compression', 'zlib')
            if compression == 'zlib':
                raw = zlib.decompress(compressed)
            elif compression == 'windows_xpress_buffer_v1':
                from .player_lossless_codec_v24 import WindowsBufferCodec
                if state is not None:
                    if '_codec' not in state:
                        state['_codec'] = WindowsBufferCodec(False)
                    codec = state['_codec']
                else:
                    codec = WindowsBufferCodec(False)
                try:
                    raw = codec.run(compressed, row['raw_bytes'])
                finally:
                    if state is None:
                        codec.close()
            else:
                raise ValueError('unreviewed render compression')
            if row['encoding'] == 'xor':
                if previous is None or len(raw) != len(previous):
                    raise ValueError('render history predecessor absent')
                raw = np.bitwise_xor(np.frombuffer(raw, np.uint8), np.frombuffer(previous, np.uint8)).tobytes()
            elif row['encoding'] != 'keyframe':
                raise ValueError('unreviewed render history codec')
            if len(raw) != row['raw_bytes'] or hashlib.sha256(raw).hexdigest() != row['raw_sha256']:
                raise ValueError('render history source bytes differ')
            previous, last, chain = raw, row['sequence'], digest
            include = index >= begin
            index += 1
            if state is not None:
                state.update(path=receipt['path'], index=index, offset=ledger.tell(),
                             last=last, chain=chain, previous=previous)
            if include:
                yield raw, dict(row, chain_sha256=digest)
    if index < end or chain != receipt['end_chain_sha256'] or last != receipt['end_sequence']:
        raise ValueError('render history slice boundary differs')
