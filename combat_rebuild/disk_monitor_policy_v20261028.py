"""Disk-triggered collection closure and shared conversion capacity policy."""

GIB = 1024 ** 3
STOP_FREE_BYTES = 100 * GIB
MAX_LANES = 8
MAX_CONVERTERS = 10


def low_disk(free_bytes):
    # Exactly 100 GiB is permitted; less than 100 GiB permanently closes capture.
    return free_bytes < STOP_FREE_BYTES


def mode(*, triggered, capture_closed, raw_workers, owned_natives):
    if raw_workers or owned_natives:
        return 'finishing_current_games' if triggered or capture_closed else 'collecting'
    return 'conversion_only' if triggered or capture_closed else 'collecting'


def launch_gate(free_bytes, available_ram, raw_workers, *, capture_closed=False):
    return dict(can_launch=not capture_closed and not low_disk(free_bytes)
                and available_ram > 12 * GIB and raw_workers < MAX_LANES,
                waiting_for_disk=low_disk(free_bytes),
                waiting_for_memory=available_ram <= 12 * GIB,
                waiting_for_slot=raw_workers >= MAX_LANES,
                disk_threshold_bytes=STOP_FREE_BYTES)


def conversion_capacity(phase, available_ram, free_e, running, cpu_percent):
    """Global capacity, shared by both queues; running jobs are never terminated.

    Conversion-only mode removes the collection reservation and two-job cap.
    Reserve 4 GiB for the desktop plus 2 GiB for each newly dispatched worker.
    Sampling memory again between launches avoids starting a large batch blind.
    """
    if free_e < 50 * GIB:
        return running
    if phase != 'conversion_only':
        if available_ram <= 12 * GIB or cpu_percent >= 85:
            return running
        return max(running, 2)
    if cpu_percent >= 95:
        return running
    new_slots = max(0, int((available_ram - 4 * GIB) // (2 * GIB)))
    return max(running, min(MAX_CONVERTERS, running + new_slots))
