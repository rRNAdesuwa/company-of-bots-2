"""Independent policy format. No in-place writes to the input checkpoint."""
from pathlib import Path
import hashlib
import math
import struct

import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from promoter_coh2.settings import ACTIONS, POLICY, RUNTIME, HOSTS, local_path

BUILD = ROOT / RUNTIME["build"]
RUNS = BUILD / "runs"
DLL = BUILD / RUNTIME["bridge"]
PPO = BUILD / RUNTIME["optimizer"]
PARENTS = local_path("parents", "COH2_V1_PARENTS")
SOURCES = tuple((p["version"], p["generation"], p["sha256"]) for p in
                (POLICY["parents"][host] for host in HOSTS))
DIM = POLICY["head_width"]
N = POLICY["backbone"] + len(ACTIONS) * DIM
PRIORS = {row["key"]: row["prior"] for row in POLICY["actions"] if "prior" in row}


def calibration(side, k):
    return tuple(POLICY["calibration"].get(str(k), [[0., 0.], [0., 0.]])[side])


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def weights(path,host,digest):
    data=path.read_bytes()
    magic,side,gen,n=struct.unpack_from('<4s3i',data)
    require((magic,side,n)==(b'U1V2',HOSTS.index(host),N) and gen>=SOURCES[side][1] and
            len(data)==16+4*N and hashlib.sha256(data).hexdigest()==digest and
            np.isfinite(np.frombuffer(data, '<f4', offset=16)).all(),'policy metadata, sha or floats')
    return gen


def convert(raw, side, gen):
    """Lift V1 rows into the V2 ABI using contiguous native float32 operations."""
    require(len(raw) == 16 + 4*99081 and struct.unpack_from("<4s3i", raw) ==
            (b"U1V1", side, gen, 99081), "U1V1 layout")
    source = np.frombuffer(raw, "<f4", offset=16)
    require(np.isfinite(source).all(), "non-finite U1V1")
    body = np.zeros(N, dtype="<f4")
    at = POLICY["backbone"]
    body[:at] = source[:at]
    heads = body[at:].reshape(len(ACTIONS), DIM)
    heads[:7, :160] = source[at:].reshape(7, 160)
    heads[5, [166, 168]] = (.65, .55)
    for k in range(7):
        heads[k, 178:180] = calibration(side, k + 1)
    for row, meta in zip(heads[7:], POLICY["actions"][7:], strict=True):
        p = meta["prior"]
        row[159] = math.log(p / (1 - p))
        for i, value in meta["coefficients"].items():
            row[int(i)] = value
    return struct.pack("<4s3i", b"U1V2", side, gen, N) + body.tobytes()


def warm(host, path):
    side = HOSTS.index(host)
    version, gen, digest = SOURCES[side]
    source = PARENTS / version / (host + ".bin")
    if host == "german" and not source.is_file():
        source = ROOT.parent / "weights/best/german_v1_showcase.bin"
    raw = source.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "U1V1 parent mismatch")
    with path.open("xb") as stream:
        stream.write(convert(raw, side, gen))
    weights(path, host, sha(path))
    return path
