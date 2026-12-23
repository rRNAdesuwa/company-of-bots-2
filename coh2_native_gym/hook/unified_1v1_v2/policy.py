"""Independent policy format. No in-place writes to the input checkpoint."""
from pathlib import Path
import hashlib
import math
import struct

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'hook/build/unified_1v1_v2'
RUNS=BUILD/'runs'
DLL=BUILD/'bin/Release/coh2_fastsim_bridge.dll'
PPO=BUILD/'Release/joint_ppo.exe'
HOSTS=('soviet','german')
PARENTS=ROOT/'checkpoints_unified_1v1/20261218_025002_56472'
SOURCES=(('round_0048',1639,'6c15bdf12615b83ff408888178641736902d6beaf4c0a19321bf653e00bf4ff0'),
         ('round_0046',1645,'3e40ff88b27cd78afa27c10309723e793d7f198b12e32c93f8db5f066847c96d'))
ACTIONS=('reverse','evade','green','sandbag','recrew','repair','merge',
         'guard','heavy_mortar','mark','t3485','crew_repair','command_panzer','lefh',
         'halftrack','optics','emergency_repair','tm35','demo','teller','s_mine','barrage',
         'contact','finish')
DIM=184
N=97961+len(ACTIONS)*DIM
# Warm probabilities for a neutral opportunity, before situational features.
PRIORS=dict(guard=.32, heavy_mortar=.26, mark=.30, t3485=.39, crew_repair=.29,
            command_panzer=.39, lefh=.41, halftrack=.22, optics=.30,
            emergency_repair=.29, tm35=.26, demo=.24, teller=.26,
            s_mine=.24, barrage=.40, contact=.26, finish=.36)

# The original 160 inputs are copied intact. For infantry only, the two
# otherwise inapplicable reload inputs carry opportunity quality and danger.
def calibration(side,k):
    return {2:(2.05 if not side else 3.85,1.05),
            3:(3.65 if not side else .65,.35),
            4:(.50 if not side else .0,.0)}.get(k,(0.,0.))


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
            all(map(math.isfinite,memoryview(data)[16:].cast('f'))),'policy metadata, sha or floats')
    return gen


def warm(host,path):
    side=HOSTS.index(host)
    version,gen,digest=SOURCES[side]
    src=PARENTS/version/(host+'.bin')
    raw=src.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==digest and len(raw)==16+4*99081 and
            struct.unpack_from('<4s3i',raw)==(b'U1V1',side,gen,99081),'U1V1 parent mismatch')
    with path.open('xb') as f:
        f.write(struct.pack('<4s3i',b'U1V2',side,gen,N))
        at=16+4*97961
        f.write(raw[16:at])
        for k in range(7):
            extra=[0.]*(DIM-160)
            if k+1==6:
                extra[6]=.65     # confirmed critical damage
                extra[8]=.55     # vehicle damage at a feasible rendezvous
            extra[18:20]=calibration(side,k+1)
            f.write(raw[at:at+640]+struct.pack('<24f',*extra))
            at+=640
        for k,name in enumerate(ACTIONS[7:],8):
            p=PRIORS[name]
            row=[0.]*DIM
            row[159]=math.log(p/(1-p))
            if name=='contact':
                row[119]=.55     # very close contact
                row[160]=.65     # favourable range
                row[176]=.55     # shot possible now
            if name=='finish':
                row[176]=.80
            if name in ('t3485','command_panzer'):
                row[119]=.84
            if name in ('guard','heavy_mortar','halftrack'):
                row[119]=1.48
            if name in ('mark','crew_repair','emergency_repair','optics'):
                row[119]=1.20
            if name in ('tm35','demo','s_mine','teller'):
                row[119]=1.48
            if name=='lefh':
                row[119]=.75     # a fielded medium can screen the battery
                row[156]=.30     # available army, scaled by population cap
            if name=='barrage':
                row[119]=.90     # stationary or crew-served target
                row[160]=.5
            f.write(struct.pack(f'<{DIM}f',*row))
    weights(path,host,sha(path))
    return path
