"""Constructor-scoped native frame digest reuse. Never a global identity cache.

The caller supplies a private owned JSON clone to a synchronous construction.
The complete canonical bytes are hashed on entry and checked again on exit.
No result may be published until this context has exited successfully. Normal
standalone mapper calls never need a context and still hash the whole frame.
"""
import hashlib

from .human_accessible_input_v65 import canonical


def full_digest(frame):
    return hashlib.sha256(canonical(frame)).hexdigest()


class FrameDigestContext:
    __slots__ = ('_frame', '_digest', '_active', '_used', 'full_hash_calls', 'reuse_calls')

    def __init__(self, frame):
        self._frame = frame
        self._digest = None
        self._active = False
        self._used = False
        self.full_hash_calls = 0
        self.reuse_calls = 0

    def __enter__(self):
        if self._used:
            raise ValueError('frame digest context cannot be reopened')
        self._used = True
        self._digest = full_digest(self._frame)
        self.full_hash_calls += 1
        self._active = True
        return self

    def digest_for(self, frame):
        if not self._active or frame is not self._frame:
            raise ValueError('frame digest context inactive or belongs to another frame')
        self.reuse_calls += 1
        return self._digest

    def __exit__(self, exc_type, exc_value, traceback):
        self._active = False
        try:
            current = full_digest(self._frame)
            self.full_hash_calls += 1
            if current != self._digest:
                raise ValueError('private native frame mutated during fact construction')
        finally:
            self._frame = None
        return False


def frame_digest(frame, context=None):
    if context is None:
        return full_digest(frame)
    if type(context) is not FrameDigestContext:
        raise ValueError('unrecognized frame digest context')
    return context.digest_for(frame)
