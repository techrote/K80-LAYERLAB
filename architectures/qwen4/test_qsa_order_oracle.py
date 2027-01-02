import unittest
from qsa_order_oracle import select

class QSAOrder(unittest.TestCase):
    def setUp(self):
        self.seqs={0:[(20,4),(1,9),(3,2),(3,8),(7,1),(10,6),(17,12),(21,0),(30,3)],1:[(0,5),(1,7),(2,10),(3,11)]}
        self.scores={(0,0):0.0,(0,1):9.0,(1,0):1000.0}

    def test_partial_tail(self):
        rows,mask=select(self.seqs,(0,3,2),16,self.scores,4,4)
        self.assertEqual(rows,[2,9])
        self.assertEqual([i for i,x in enumerate(mask) if x==0],rows)

    def test_rank_not_pos(self):
        self.assertEqual(select(self.seqs,(0,3,8),16,self.scores,4,4)[0],[2,8,9])
        self.assertEqual(select(self.seqs,(0,7,1),16,self.scores,4,4)[0],[1,2,8,9])
        self.assertEqual(select(self.seqs,(0,17,12),16,self.scores,4,4)[0],[1,2,6,8,9,12])

    def test_future_pool_excluded_and_tail_independent(self):
        self.assertEqual(select(self.seqs,(0,20,4),16,self.scores,4,4)[0],[1,2,4,6,8,9,12])
        self.assertEqual(select(self.seqs,(0,21,0),16,self.scores,4,4)[0],[0,4,6,12])
        self.assertEqual(select(self.seqs,(0,30,3),16,self.scores,4,4)[0],[0,3,4,6,12])
        self.assertEqual(select(self.seqs,(1,3,11),16,self.scores,4,4)[0],[5,7,10,11])

    def test_regroup_after_edit(self):
        edited={0:[c for c in self.seqs[0] if c!=(3,8)]}
        self.assertEqual(select(edited,(0,10,6),16,self.scores,4,4)[0],[1,2,6,9])

    def test_negative_inputs(self):
        for q,capacity,score,block,budget in [
            ((2,0,0),16,self.scores,4,4),((0,3,7),16,self.scores,4,4),
            ((0,7,1),12,self.scores,4,4),((0,7,1),16,{},4,4),
            ((0,7,1),16,{(0,0):float("-inf")},4,4),((0,7,1),16,self.scores,4,5),
        ]:
            with self.assertRaises(ValueError):
                select(self.seqs,q,capacity,score,block,budget)

if __name__=="__main__":
    unittest.main()

