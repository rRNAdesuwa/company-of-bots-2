"""Independent policy format. No in-place writes to the input checkpoint."""
from pathlib import Path
import hashlib
import math
import struct

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'hook/build/unified_1v1'
RUNS=ROOT/'checkpoints_unified_1v1'
DLL=BUILD/'bin/Release/coh2_fastsim_bridge.dll'
PPO=BUILD/'Release/joint_ppo.exe'
HOSTS=('soviet','german')
SOURCES=(
    ('53981b4b0955452bb372d97ef73d24ce',1591,'ff48f37af89838e75c780c4283518562496485ef1e6a396062654382d7328659'),
    ('31681f9fa85c4b6186bc6a3c96a1c594',1599,'1632e3317d25df1e93e03d5470d41646de7c82ec711e14cdc8d096b0c547d1c8'))
ACTIONS=('reverse','evade','green','sandbag','recrew','repair','merge')
N=97961+7*160


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def weights(path,host,digest):
    data=path.read_bytes()
    magic,side,gen,n=struct.unpack_from('<4s3i',data)
    require((magic,side,n)==(b'U1V1',HOSTS.index(host),N) and gen>=SOURCES[side][1] and
            len(data)==16+4*N and hashlib.sha256(data).hexdigest()==digest and
            all(map(math.isfinite,memoryview(data)[16:].cast('f'))),'policy metadata, sha or floats')
    return gen


def warm(host,path):
    side=HOSTS.index(host)
    version,gen,digest=SOURCES[side]
    src=ROOT/'checkpoints_p5/p5_main'/host/'versions'/version/'model.bin'
    require(sha(src)==digest,'5B anchor changed')
    raw=src.read_bytes()
    require(len(raw)==391892 and struct.unpack_from('<4i',raw,16)==(side,gen,2,97961),'5B layout')
    with path.open('xb') as f:
        f.write(struct.pack('<4s3i',b'U1V1',side,gen,N))
        f.write(raw[48:])
        for k in range(7):
            # |h| <= 1. Worst possible logit at conversion <= -0.1692.
            h=[.0001 if ((i*17+k*13)%23)<11 else -.0001 for i in range(108)]
            f.write(struct.pack('<160f',*h,*([0.]*51),-.18))
    weights(path,host,sha(path))
    return path
