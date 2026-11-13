import unittest
from v2.predictive_growth.copy_closed_support import domain

A,B='(0011)','(0101)'
def row(i,x,w):return dict(id=str(i),start_char=x,stop_char=x+len(w),actual=w)

class Tests(unittest.TestCase):
    def test_complete_missing_twins(self):
        d=domain([row(0,1,A),row(1,20,B)],[A,B],100)
        self.assertEqual((d['assignment_count'],d['added_counterparts']),(2,2))
    def test_copies_not_new_origins(self):
        d=domain([row(0,1,A),row(1,103,A),row(2,20,B),row(3,122,B)],[A,B],100)
        self.assertEqual((len(d['closed_origins']),d['assignment_count']),(2,2))
    def test_missing_is_not_global_negative(self):
        d=domain([row(0,1,A),row(1,210,B)],[A,B],100)
        self.assertEqual((d['verdict'],d['outside_sites']),('missing-content-in-projection',1))
    def test_conflict_rejected(self):
        with self.assertRaises(ValueError):domain([row(0,1,A),row(1,103,B)],[A,B],100)
    def test_whole_inventory(self):
        d=domain([row(0,1,A),row(1,20,A),row(2,40,B)],[A,B],100)
        self.assertEqual(d['assignment_count'],3)

if __name__=='__main__':unittest.main()
