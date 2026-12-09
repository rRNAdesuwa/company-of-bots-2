"""Compare frozen opcode heads on identical recorded contexts, without training."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--rollouts', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    checkpoints = [torch.load(p, map_location='cpu', weights_only=False) for p in (args.before, args.after)]
    groups = {'direct_attack': [43], 'attack_move': [47], 'capture': [42],
              'attack_or_capture': [43, 47, 42], 'move': [38], 'stop': [39], 'retreat': [54]}
    report = {'schema': 'coh2-common-context-opcode-shift-v1',
        'before': {'path': str(args.before), 'sha256': sha(args.before)},
        'after': {'path': str(args.after), 'sha256': sha(args.after)},
        'interpretation': 'Probability shift on identical contexts and masks; not a causal estimate of live battle strength.',
        'sources': []}
    before_state, after_state = (c['state_dict'] for c in checkpoints)
    report['changed_state_keys'] = [k for k in before_state if not torch.equal(before_state[k], after_state[k])]
    with torch.no_grad():
        for path in args.rollouts:
            rollout = json.loads(path.read_text(encoding='utf-8-sig'))
            rows = rollout['steps']
            context = torch.tensor([r['context'] for r in rows], dtype=torch.float32)
            masks = torch.tensor([r['allowed'] for r in rows], dtype=torch.bool)
            temperature = torch.tensor([r['temperature'] for r in rows], dtype=torch.float32)[:, None]
            probabilities = []
            for state in (before_state, after_state):
                logits = torch.nn.functional.linear(context, state['opcode.weight'], state['opcode.bias']) / temperature
                probabilities.append(logits.masked_fill(~masks, -torch.inf).softmax(-1))
            item = {'path': str(path), 'sha256': sha(path), 'samples': len(rows),
                    'valid_for_update': rollout['valid_for_update'], 'groups': {}}
            for name, indices in groups.items():
                eligible = masks[:, indices].any(-1)
                means = [float(probs[:, indices].sum(-1).mean()) for probs in probabilities]
                conditional = [float(probs[eligible][:, indices].sum(-1).mean()) if eligible.any() else None for probs in probabilities]
                item['groups'][name] = {'before_probability': means[0], 'after_probability': means[1],
                    'delta_percentage_points': 100*(means[1]-means[0]),
                    'eligible_context_count': int(eligible.sum()), 'eligible_before_probability': conditional[0],
                    'eligible_after_probability': conditional[1]}
            report['sources'].append(item)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'out': str(args.out), 'sources': len(report['sources']), 'changed': report['changed_state_keys']}))


if __name__ == '__main__':
    main()
