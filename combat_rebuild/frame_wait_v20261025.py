"""Inspect authentic frames delivered by a blocking callback before timing out."""
import time


def frame(self, *, after_wall=0., after_sequence=0, predicate=None):
    until = time.monotonic() + 20
    last_poll = time.monotonic()
    while True:
        if any((p/'STOP').exists() for p in (self.output, self.output.parent)):
            raise ValueError('explicit collection stop')
        self.read_frames()
        for value in reversed(self.control_frames):
            at = (value['filetime'] - 116444736000000000) / 10000000.
            if value['schema'] != 'native_display_tree_semantic_v88_candidate':
                raise ValueError('actual V89 UI schema changed')
            if value['sequence'] <= after_sequence or at <= after_wall:
                continue
            if value.get('tree_complete') is not True or value.get('binding_cycle_complete') is not True:
                continue
            live = value.get('ui_live_players_v88') or {}
            if live.get('complete') is not True or live.get('replay') is not False or live.get('is_in_game') is not True:
                continue
            if predicate is None or predicate(value):
                self.last_frame = value
                return value
        # sample() itself can take over 20 seconds and append real frames.
        # Test the deadline only AFTER checking that newly delivered buffer.
        # No new poll or deadline extension is allowed after expiry.
        if time.monotonic() >= until:
            raise TimeoutError('new complete live UI frame unavailable')
        if time.monotonic() - last_poll > .5:
            self.sample('frame_wait_boundary')
            last_poll = time.monotonic()
        else:
            time.sleep(.05)
