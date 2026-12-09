"""Verify retained image semantics and failures independently of GPU speed."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zlib

import numpy as np
import torch

from .player_render_history_v24 import replay_slice
from .player_raw_history_v33 import replay_raw_slice


def fixture(root):
    rows = []; chain = '0' * 64; previous = None
    # Include row padding, alpha-only change, a one-frame RGB alert and a
    # format switch. Neither alpha nor pitch padding is a visible channel.
    base = np.arange(2 * 32, dtype=np.uint8).reshape(2, 32)
    images = [base.copy() for _ in range(5)]
    images[1][:, 3:28:4] ^= 255
    images[2][1, 12:15] = (8, 40, 230)
    images[3] = images[1].copy()
    images[4][:, 28:] = 255
    with (root / 'frames.bin').open('wb') as data:
        for i, image in enumerate(images):
            raw = image.tobytes()
            payload = raw if previous is None else bytes(a ^ b for a, b in zip(raw, previous))
            packed = zlib.compress(payload)
            row = dict(sequence=i+1, width=7, height=2, stride=32,
                       format=1 if i == 4 else 0, captured_at_unix_ns=1000+i*100,
                       offset=data.tell(), bytes=len(packed), raw_bytes=len(raw),
                       encoding='keyframe' if previous is None else 'xor',
                       raw_sha256=hashlib.sha256(raw).hexdigest(),
                       compressed_sha256=hashlib.sha256(packed).hexdigest(),
                       prior_chain_sha256=chain)
            chain = hashlib.sha256(json.dumps(row, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            rows.append(dict(row, chain_sha256=chain)); data.write(packed); previous = raw
    (root / 'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    def receipt(first=0, end=5):
        return dict(path=str(root/'frames.jsonl'), data_path=str(root/'frames.bin'),
                    first_index=first, end_index=end, frames=end-first,
                    end_sequence=rows[end-1]['sequence'], end_chain_sha256=rows[end-1]['chain_sha256'],
                    captured_through_unix_ns=rows[end-1]['captured_at_unix_ns'])
    return receipt


class RawHistoryTests(unittest.TestCase):
    def test_all_RGB_with_pitch_formats_flash_and_incremental_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            r = fixture(Path(folder)); state = {}; raw = []
            for receipt in (r(0, 2), r(2, 5)):
                raw.extend(replay_raw_slice(receipt, state))
            old = list(replay_slice(r()))
            self.assertEqual(len(raw), len(old))
            for (value, meta), (rgb, _) in zip(raw, old):
                # Independent indexing, without calling the new converter.
                visible = []
                for y in range(2):
                    for x in range(7):
                        at = y*32+x*4
                        visible.extend(value[at:at+3][::-1] if meta['format'] == 0 else value[at:at+3])
                self.assertEqual(bytes(visible), rgb.tobytes())
            self.assertEqual(old[0][0].tobytes(), old[1][0].tobytes())
            self.assertNotEqual(old[1][0].tobytes(), old[2][0].tobytes())
            self.assertEqual(state['index'], 5)
            self.assertEqual(state['chain'], r()['end_chain_sha256'])

    def test_corruption_manifest_gap_and_wrong_slice_boundary_are_rejected(self):
        for corruption in ('payload', 'gap', 'boundary'):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as folder:
                root = Path(folder); r = fixture(root); receipt = r()
                if corruption == 'payload':
                    raw = bytearray((root/'frames.bin').read_bytes()); raw[-1] ^= 1
                    (root/'frames.bin').write_bytes(raw)
                elif corruption == 'gap':
                    lines = (root/'frames.jsonl').read_bytes().splitlines(True)
                    (root/'frames.jsonl').write_bytes(b''.join(lines[:2]+lines[3:]))
                else:
                    receipt['end_sequence'] += 1
                with self.assertRaises(ValueError):
                    list(replay_raw_slice(receipt, {}))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA candidate requires CUDA')
    def test_device_context_matches_original_for_all_sliced_RGB_and_flash(self):
        from ..learner.recovery_v23.player_history_policy_v24 import PlayerHistoryRewardPolicy as Old
        from ..learner.recovery_v23.player_history_policy_v34 import PlayerHistoryRewardPolicy as New
        checkpoint = Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/recovery_v13/updates/round_000053_v4_technology_e31360f9573242a8933f2a8544a8ae69/checkpoint.pt')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
            r = fixture(Path(folder)); a = Old(**saved['model_config']).cuda().eval()
            b = New(**saved['model_config']).cuda().eval()
            a.load_state_dict(saved['model'], strict=True); b.load_state_dict(saved['model'], strict=True)
            self.assertEqual(set(a.state_dict()), set(b.state_dict()))
            for receipt in (r(0, 2), r(2, 5)):
                ac, ap = a.accumulate_render_history(receipt)
                bc, bp = b.accumulate_render_history(receipt)
                for key in ('frames', 'source_rgb_channels', 'new_temporal_change_tokens', 'cumulative_frames',
                            'cumulative_tokens', 'end_chain_sha256'):
                    self.assertEqual(ap[key], bp[key])
                self.assertLess(float((ac-bc).abs().max()), 2e-6)


if __name__ == '__main__':
    unittest.main()
