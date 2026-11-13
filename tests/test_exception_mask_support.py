import unittest
from v2.predictive_growth.exception_mask_support import pairs


def row(i,w):return dict(id=str(i),actual=w,start_char=i*100,stop_char=i*100+len(w))


class Tests(unittest.TestCase):
    def test_equal_ones(self):self.assertTrue(pairs([row(0,'(0011)'),row(1,'(0101)')])[0]['equal_ones'])
    def test_unequal_ones(self):self.assertFalse(pairs([row(0,'(0001)'),row(1,'(0101)')])[0]['equal_ones'])
    def test_duplicate_text(self):self.assertEqual(pairs([row(0,'(0011)'),row(1,'(0011)')]),[])
    def test_mask_and_overlap(self):
        self.assertEqual(pairs([row(0,'(001)'),row(1,'(0011)')]),[])
        with self.assertRaises(ValueError):pairs([row(0,'(0011)'),row(0,'(0101)')])


if __name__=='__main__':unittest.main()
