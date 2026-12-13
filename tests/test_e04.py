import operator
import unittest

from dnl.dsl import INPUTS
from experiments.e04_worker import Search, grammar, macro


class OracleSearchTests(unittest.TestCase):
    def test_all_bindings(self):
        a,b,c = (operator.itemgetter(i) for i in range(3))
        for name in ("M","I","N","Q"):
            fn = macro(name,a,b,c)
            for x,y,z in INPUTS:
                left = (x*2)%8+x//4
                if name=="N":
                    expected = (left-((y+z)%8))%8
                elif name=="Q":
                    t = x^y^z
                    expected = (t*2)%8+t//4
                else:
                    expected = left^((y+z)%8)
                self.assertEqual(fn((x,y,z)),expected)

    def test_recheck_all_prior_evidence(self):
        # Second candidate matches the new example but fails the first.
        s = Search([(1,1,0,lambda x:0),(1,1,0,lambda x:1),(4,6,1,lambda x:x)],20)
        self.assertTrue(s.update([0],[0]))
        self.assertTrue(s.update([0,1],[0,1]))
        self.assertEqual((s.index,s.work,s.calls),(2,15,2))
        self.assertFalse(s.update([0,1,1],[0,1,1]))
        self.assertEqual((s.work,s.calls),(15,2))

    def test_budget_boundary(self):
        s = Search([(4,6,1,lambda _:1)],6)
        self.assertTrue(s.update([0],[1]))
        self.assertFalse(s.update([0,1],[1,1]))
        self.assertEqual((s.work,s.calls),(6,1))

    def test_rank_contract(self):
        templates = grammar("M")
        self.assertEqual(len(templates),30100+2*11**3)
        self.assertEqual([t[0] for t in templates],sorted(t[0] for t in templates))
        self.assertEqual({(size,cost) for size,cost,call,_ in templates if call},
                         {(4,6),(5,7)})


if __name__=="__main__":
    unittest.main()
