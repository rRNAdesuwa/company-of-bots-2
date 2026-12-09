"""Keep all learned policy weights and restart critic/iteration for a new reward contract."""
import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reward-contract', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    payload = args.checkpoint.read_bytes()
    source_sha = hashlib.sha256(payload).hexdigest()
    source = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
    target = deepcopy(source)
    previous = target['metadata'].pop('online_opcode_ppo')
    if previous['reward_config']['contract'] == args.reward_contract:
        raise ValueError('reward restart requires an explicit different contract')
    target['metadata']['online_reward_restart'] = {
        'parent_checkpoint': str(args.checkpoint.resolve()), 'parent_checkpoint_sha256': source_sha,
        'parent_online_opcode_ppo': previous, 'next_reward_contract': args.reward_contract,
        'policy_weights_preserved': True, 'critic_reset_due_to_reward_change': True}
    assert all(torch.equal(value, target['state_dict'][key]) for key, value in source['state_dict'].items())
    stream = io.BytesIO(); torch.save(target, stream)
    output = stream.getvalue()
    reloaded = torch.load(io.BytesIO(output), map_location='cpu', weights_only=False)
    assert all(torch.equal(value, reloaded['state_dict'][key]) for key, value in source['state_dict'].items())
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != source_sha:
        raise ValueError('source changed')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'policy.pt').write_bytes(output)
    report = {**target['metadata']['online_reward_restart'], 'output_sha256': hashlib.sha256(output).hexdigest(),
              'unchanged_policy_tensor_count': len(source['state_dict']), 'output': str((args.out/'policy.pt').resolve())}
    (args.out / 'restart.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
