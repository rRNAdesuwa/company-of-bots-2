"""Deterministic layout and gradient fixtures. Never used by a live worker."""
import random
from pathlib import Path
import struct
import sys

from policy import HOSTS, SOURCES, convert


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for side, host in enumerate(HOSTS):
        gen = SOURCES[side][1]
        header = struct.pack("<4s3i", b"U1V1", side, gen, 99081)
        rng = random.Random(42 + side)
        # Drive both the KL projection and greedy crossing checks.
        scale = (.32, .42)[side]
        values = (rng.uniform(-scale, scale) for _ in range(99081))
        data = header + struct.pack("<99081f", *values)
        (folder / (host + ".v1")).write_bytes(data)
        (folder / (host + ".bin")).write_bytes(convert(data, side, gen))


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    if folder.name != "offline" or folder.parent.name not in ("unified_1v1_v2", "realtime_unified_1v1_v2"):
        raise SystemExit("Expected a dedicated build directory")
    generate(folder)
