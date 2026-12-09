import copy
import unittest
import numpy as np
from .human_semantic_copy_v80 import clone


class SemanticCopyTests(unittest.TestCase):
    def test_scalar_types_aliases_and_nested_mutation_are_preserved(self):
        shared = {'values': [None, True, 2, 2.5, 'unit']}
        source = {'a': shared, 'b': shared, ('domain', 'field'): [1]}
        result = clone(source)
        self.assertEqual(result, copy.deepcopy(source))
        self.assertIs(result['a'], result['b'])
        self.assertIsNot(result['a'], shared)
        result['a']['values'].append(3)
        self.assertEqual(len(shared['values']), 5)

    def test_cycles_are_copied_without_sharing_mutable_source(self):
        value = []; value.append(value)
        result = clone(value)
        self.assertIs(result[0], result)
        self.assertIsNot(result, value)

    def test_non_json_array_falls_back_to_deepcopy(self):
        source = {'array': np.array([1., 2.]), 'tuple': ([1], 2)}
        result = clone(source)
        np.testing.assert_array_equal(result['array'], source['array'])
        result['array'][0] = 9
        result['tuple'][0].append(3)
        self.assertEqual(source['array'][0], 1.)
        self.assertEqual(source['tuple'], ([1], 2))


if __name__ == '__main__': unittest.main()
