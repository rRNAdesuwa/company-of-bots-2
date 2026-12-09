"""Bounded read-only decompression overlap, with no frame omission or timeout fallback."""
import queue
import threading
from .player_raw_history_v33 import replay_raw_slice


def prefetched_raw_slice(receipt, decoder):
    work = queue.Queue(maxsize=2)
    stop = threading.Event()

    def put(value):
        while not stop.is_set():
            try:
                work.put(value, timeout=.1)
                return
            except queue.Full:
                pass

    def read():
        try:
            for raw, meta in replay_raw_slice(receipt, decoder):
                if stop.is_set():
                    return
                put(('frame', raw, meta))
            put(('end', None, None))
        except BaseException as error:
            put(('error', error, None))

    thread = threading.Thread(target=read, name='private-player-history-decode', daemon=True)
    thread.start()
    try:
        while True:
            kind, raw, meta = work.get()
            if kind == 'end':
                break
            if kind == 'error':
                raise raw
            yield raw, meta
    finally:
        stop.set()
        thread.join(timeout=2)
        if thread.is_alive():
            raise ValueError('private history decoder failed to close')
