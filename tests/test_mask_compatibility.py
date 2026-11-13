import unittest
from v2.predictive_growth.mask_compatibility import classify


class MaskTests(unittest.TestCase):
    def test_same_mask(self):
        self.assertEqual(classify(['(0011(01)10)', '(0101(01)10)'])['nontrivial_classes'], 1)

    def test_length_insufficient(self):
        self.assertEqual(classify(['(0(1))', '((0)1)'])['mask_classes'], 2)

    def test_duplicate_not_movement(self):
        result = classify(['(01)', '(01)'])
        self.assertEqual((result['input_entries'], result['distinct_words'], result['nontrivial_classes']), (2, 1, 0))

    def test_invalid(self):
        for words in ([], ['01'], ['(0)(1)'], ['(0'], ['(x)'], ['()'], [None], 'abc'):
            with self.subTest(words=words), self.assertRaises(ValueError):
                classify(words)


if __name__ == '__main__':
    unittest.main()
