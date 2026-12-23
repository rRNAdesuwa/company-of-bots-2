"""Instantiate the pinned C equations twice. No dependency on live P5 build files."""
from pathlib import Path
import re
import hashlib

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[2]/'coh2_sim_lab'


def pinned(file, digest):
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f'Review changes to {file} before building P6')
    return file.read_text('utf8')


def replace(src, key, value):
    if src.count(key) != 1:
        raise ValueError(key)
    return src.replace(key, value)


def generate(out):
    lnn = pinned(SIM/'coh2_lnn_moe.h', '7266a56b9d655d8835e55037e2a082e1e97abfbe76d7b01523298f8161e87165')
    ppo = pinned(SIM/'coh2_ppo.h', 'fdf2c34131257338d4bb0124192fa8385e0e6fcadaa713ccd20656e4e70e2112')
    traj = pinned(HERE.parent/'src/gym_traj.h', '70c39fa119bddc50dbc6bb4bb13d9961a9975ab58c07e32afbfe426009f0f199')
    # The old reference compiles the actual 5B forward kernels, including the
    # train-only value evaluator. Do not pull in the standalone simulator.
    ppo = (ppo[ppo.index('#define PPO_CRITIC_MAC_IN'):ppo.index('static inline float ppo_rand_gauss')]
           + ppo[ppo.index('typedef struct {'):ppo.index('static void ppo_critic_init')]
           + ppo[ppo.index('static float ppo_critic_eval'):ppo.index('/* ===', ppo.index('static void ppo_critic_backward'))])
    ppo = replace(ppo, 'float d_hid[64]', 'float d_hid[MAC_EXP_HID]')
    (out/'kernels.h').write_text(ppo, 'utf8')
    (out/'reference.h').write_text(lnn, 'utf8')
    # Keep the public forward API. The v2 reader rejects all other formats.
    lnn = lnn[lnn.index('#ifndef COH2_LNN_MOE_H'):lnn.index('static inline void coh2_init_point_scorer_zero')]
    lnn = re.sub(r'/\*.*?\*/', '', lnn, flags=re.S)
    for name, width in dict(MAC_IN=116, MAC_H=112, MAC_EXP_HID=128, MIC_IN=64, MIC_H=80,
                            MIC_EXP_HID=96, PT_FEAT=32, PT_HID=64).items():
        lnn, count = re.subn(rf'\b{name}\s*=\s*\d+,', f'{name} = {width},', lnn)
        if count != 1:
            raise ValueError(name)
        traj = re.sub(rf'#define GYM_{name}\s+\d+', f'#define GYM_{name} {width}', traj)
    lnn = replace(lnn, 'float hid[64]', 'float hid[MAC_EXP_HID]')
    lnn = replace(lnn, 'int stage;', 'int team_size;')
    (out/'team_v2.h').write_text(lnn + '\n#include "checkpoint.h"\n#endif\n', 'utf8')
    traj = replace(traj, '0x47594D34u', '0x47594D36u')
    traj = replace(traj, '} GymTrajHeader;', '    int32_t team_size;\n    uint32_t difficulties;\n} GymTrajHeader;')
    (out/'gym_traj.h').write_text(traj, 'utf8')
