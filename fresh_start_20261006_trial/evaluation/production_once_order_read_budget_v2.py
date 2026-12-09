"""SOURCE_ONLY V2 cumulative polling meter for a future private once-order runner.

No IO, channel, send, admission, native guard, decoder, READY or launch here.
The caller must charge every poll and original ACK reread before reading bytes,
and must retain the original reader's identity, size, SHA and deadline guards.
This component cannot authorize BUILD or authenticate caller/native identity.
"""
import math

PER_ACK_BYTES = 5 * 1024**2
ACCEPTED_ACK_BYTES = 15 * 1024**2
POLL_READ_BYTES = 64 * 1024**2
POLL_ATTEMPTS = 64
TRANSACTIONS = ('GET_VISIBILITY', 'BUILD_SQUAD', 'GET_VISIBILITY')


class ReadBudget:
    def __init__(self, deadline, monotonic):
        self._clock = monotonic
        self._deadline = deadline
        self._last = None
        self._closed = False
        self._transaction = 0
        self._active = False
        self._pending = None
        self._last_read_bytes = None
        self._attempts = self._read_bytes = self._ack_bytes = 0
        self._check_time()

    def _require(self, condition, reason):
        if not condition:
            self._closed = True
            raise ValueError(reason)

    def _check_time(self):
        self._require(not self._closed, 'budget permanently closed')
        # All finite/type/clock/deadline operations can themselves throw,
        # including conversion of a huge allowed built-in int to float.
        try:
            now = self._clock()
            self._require(type(now) in (int, float) and math.isfinite(now) and
                          type(self._deadline) in (int, float) and math.isfinite(self._deadline),
                          'finite original monotonic deadline required')
            self._require(self._last is None or now >= self._last, 'monotonic clock regressed')
            self._last = now
            self._require(now < self._deadline, 'original private deadline expired')
        except BaseException:
            self._closed = True
            raise

    def start_transaction(self, command):
        self._check_time()
        self._require(not self._active and self._pending is None and
                      self._transaction < len(TRANSACTIONS) and
                      type(command) is str and command == TRANSACTIONS[self._transaction],
                      'exact maximum three transaction order required')
        self._active = True
        self._last_read_bytes = None

    def begin_poll(self, declared_bytes=None):
        """Charge attempts, then declared bytes before any content IO/allocation.

        None represents an absent original ACK poll and still consumes an
        attempt. Changed, unmatched, duplicate and failed reads never refund.
        A non-None size must come from the caller's original handle FileInfo.
        """
        self._check_time()
        self._require(self._active and self._pending is None, 'one original read at a time')
        self._attempts += 1
        self._require(self._attempts <= POLL_ATTEMPTS, 'cumulative polling attempt cap')
        self._require(declared_bytes is None or
                      (type(declared_bytes) is int and 0 < declared_bytes <= PER_ACK_BYTES),
                      'original per ACK byte cap')
        charged = 0 if declared_bytes is None else declared_bytes
        self._read_bytes += charged
        self._require(self._read_bytes <= POLL_READ_BYTES, 'cumulative original reread byte cap')
        ticket = object()
        self._pending = (ticket, declared_bytes)
        return ticket

    def finish_poll(self, ticket, actual_bytes=None):
        self._check_time()
        self._require(self._pending is not None and ticket is self._pending[0],
                      'original pending read ticket required')
        size = self._pending[1]
        self._require((size is None and actual_bytes is None) or
                      (size is not None and type(actual_bytes) is int and actual_bytes == size),
                      'original declared and complete read byte counts differ')
        self._pending = None
        self._last_read_bytes = size

    def accept_transaction(self, original_ack_bytes):
        self._check_time()
        self._require(self._active and self._pending is None and
                      type(original_ack_bytes) is int and 0 < original_ack_bytes <= PER_ACK_BYTES and
                      self._last_read_bytes == original_ack_bytes,
                      'one complete independently decoded original ACK required')
        self._ack_bytes += original_ack_bytes
        self._require(self._ack_bytes <= ACCEPTED_ACK_BYTES, 'three original ACK aggregate cap')
        self._transaction += 1
        self._active = False

    def refuse(self):
        """Any outer exception/refusal/lost ACK must call this and never retry."""
        self._closed = True

    def snapshot(self):
        return dict(transactions_completed=self._transaction,
                    polling_attempts=self._attempts, declared_read_bytes=self._read_bytes,
                    accepted_ack_bytes=self._ack_bytes, permanently_closed=self._closed,
                    pending_original_read=self._pending is not None,
                    native_authentication=False, build_authorization=False,
                    full_runner_qualification=False)
