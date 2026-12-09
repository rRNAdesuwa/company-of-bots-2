import unittest
import torch
from .learning_supervision_v5 import target_index, target_mask


class TargetIdentity(unittest.TestCase):
    def test_duplicate_entity_alias_does_not_steal_capture(self):
        x = dict(keys=[("entity", 11438), ("point", 11438)],
                 kind=torch.tensor([1, 3]), own=torch.tensor([False, False]))
        i = target_index(x, 42, "entity", 11438)
        self.assertEqual(i, 1)
        self.assertTrue(target_mask(x, 42, "entity")[i])
        self.assertEqual(target_index(x, 43, "entity", 11438), 0)

    def test_point_cannot_substitute_for_attack_entity(self):
        x = dict(keys=[("point", 11438)], kind=torch.tensor([3]),
                 own=torch.tensor([False]))
        with self.assertRaises(ValueError):
            target_index(x, 43, "entity", 11438)
        self.assertFalse(target_mask(x, 43, "entity").any())

    def test_squad_alias_is_distinct(self):
        x = dict(keys=[("point", 11), ("entity", 11), ("squad", 11)],
                 kind=torch.tensor([3, 1, 2]), own=torch.tensor([False, False, True]))
        self.assertEqual(target_index(x, 49, "squad", 11), 2)
        self.assertTrue(target_mask(x, 49, "squad")[2])


if __name__ == "__main__":
    unittest.main()
