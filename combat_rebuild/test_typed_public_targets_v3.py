import unittest
import torch
from .learning_query_v3 import target_mask


class TypedPublicTargets(unittest.TestCase):
    def test_public_point_is_only_capture_target(self):
        x = dict(kind=torch.tensor([1, 2, 3, 2, 0]),
                 own=torch.tensor([False, True, False, False, True]))
        self.assertEqual(target_mask(x, 42, "entity").tolist(), [False, False, True, False, False])
        for opcode in (43, 49, 54, 55, 62, 48):
            self.assertEqual(target_mask(x, opcode, "entity").tolist(), [True, False, False, False, False])
        self.assertEqual(target_mask(x, 47, "squad").tolist(), [False, True, False, True, False])
        self.assertEqual(target_mask(x, 49, "squad").tolist(), [False, True, False, False, False])


if __name__ == "__main__":
    unittest.main()
