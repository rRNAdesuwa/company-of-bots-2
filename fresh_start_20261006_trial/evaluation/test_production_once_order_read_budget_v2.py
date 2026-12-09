"""Offline component accounting fixtures; no native process/channel/order."""
import unittest
from .production_once_order_read_budget_v2 import ReadBudget, PER_ACK_BYTES, TRANSACTIONS


class BudgetTests(unittest.TestCase):
    def meter(self):
        self.now = 1.0
        return ReadBudget(10.0, lambda: self.now)

    def poll(self, meter, size=None):
        ticket = meter.begin_poll(size)
        meter.finish_poll(ticket, size)

    def test_exact_three_transactions(self):
        m = self.meter()
        for command in TRANSACTIONS:
            m.start_transaction(command)
            self.poll(m, PER_ACK_BYTES)
            m.accept_transaction(PER_ACK_BYTES)
        self.assertEqual(m.snapshot()['accepted_ack_bytes'], 15 * 1024**2)
        with self.assertRaises(ValueError): m.start_transaction('GET_VISIBILITY')

    def test_absent_polls_charge_attempts(self):
        m = self.meter(); m.start_transaction('GET_VISIBILITY')
        for _ in range(64): self.poll(m)
        with self.assertRaises(ValueError): m.begin_poll()
        self.assertTrue(m.snapshot()['permanently_closed'])

    def test_repeated_unmatched_reads_charge_full_bytes(self):
        m = self.meter(); m.start_transaction('GET_VISIBILITY')
        for _ in range(12): self.poll(m, PER_ACK_BYTES)
        with self.assertRaises(ValueError): m.begin_poll(PER_ACK_BYTES)
        self.assertEqual(m.snapshot()['declared_read_bytes'], 65 * 1024**2)
        self.assertTrue(m.snapshot()['permanently_closed'])

    def test_failed_read_no_refund_or_retry(self):
        m = self.meter(); m.start_transaction('GET_VISIBILITY')
        m.begin_poll(1024); m.refuse()
        self.assertEqual(m.snapshot()['declared_read_bytes'], 1024)
        with self.assertRaises(ValueError): m.begin_poll(1)

    def test_deadline_before_io_and_after_io(self):
        for after in (False, True):
            m = self.meter(); m.start_transaction('GET_VISIBILITY')
            ticket = m.begin_poll(1) if after else None
            self.now = 10.0
            with self.assertRaises(ValueError):
                m.finish_poll(ticket, 1) if after else m.begin_poll(1)

    def test_invalid_types_sizes_and_deadlines(self):
        for size in (True, 0, -1, 1.0, PER_ACK_BYTES + 1):
            m = self.meter(); m.start_transaction('GET_VISIBILITY')
            with self.assertRaises(ValueError): m.begin_poll(size)
        for deadline in (True, float('nan'), float('inf')):
            with self.assertRaises(ValueError): ReadBudget(deadline, lambda: 1.0)

    def test_wrong_order_closes(self):
        m = self.meter()
        with self.assertRaises(ValueError): m.start_transaction('BUILD_SQUAD')
        with self.assertRaises(ValueError): m.start_transaction('GET_VISIBILITY')

    def test_overlapping_read_and_foreign_ticket(self):
        for overlap in (True, False):
            m = self.meter(); m.start_transaction('GET_VISIBILITY'); m.begin_poll(1)
            with self.assertRaises(ValueError):
                m.begin_poll(1) if overlap else m.finish_poll(object(), 1)

    def test_short_read_closes_and_is_charged(self):
        m = self.meter(); m.start_transaction('GET_VISIBILITY'); ticket = m.begin_poll(10)
        with self.assertRaises(ValueError): m.finish_poll(ticket, 9)
        self.assertEqual(m.snapshot()['declared_read_bytes'], 10)

    def test_monotonic_regression_closes(self):
        m = self.meter(); self.now = 0.5
        with self.assertRaises(ValueError): m.start_transaction('GET_VISIBILITY')

    def test_snapshot_not_native_or_order_qualification(self):
        m = self.meter(); snapshot = m.snapshot()
        for key in ('native_authentication', 'build_authorization', 'full_runner_qualification'):
            self.assertFalse(snapshot[key])
        snapshot['declared_read_bytes'] = -1
        self.assertEqual(m.snapshot()['declared_read_bytes'], 0)

    def test_accept_requires_this_transaction_complete_read(self):
        m = self.meter(); m.start_transaction('GET_VISIBILITY')
        with self.assertRaises(ValueError): m.accept_transaction(1)

    def test_clock_exception_permanently_closes(self):
        state = [False]
        def clock():
            if state[0]: raise RuntimeError('fixture clock refused')
            return 1.0
        m = ReadBudget(10.0, clock); state[0] = True
        with self.assertRaises(RuntimeError): m.start_transaction('GET_VISIBILITY')
        state[0] = False
        with self.assertRaises(ValueError): m.start_transaction('GET_VISIBILITY')

    def test_huge_integer_clock_overflow_permanently_closes(self):
        state = [1.0]
        m = ReadBudget(10.0, lambda: state[0])
        m.start_transaction('GET_VISIBILITY'); state[0] = 10**1000
        with self.assertRaises(OverflowError): m.begin_poll(1)
        self.assertTrue(m.snapshot()['permanently_closed'])
        state[0] = 1.0
        with self.assertRaises(ValueError): m.begin_poll(1)


if __name__ == '__main__': unittest.main()
