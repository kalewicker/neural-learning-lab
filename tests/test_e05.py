import unittest

from experiments.e05_worker import canonical, fragments, mine, solve, compile_tree
from dnl.dsl import INPUTS


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.left = ("rotl1",("x1",))
        self.right = ("xor",("x0",),("3",))
        self.tree = ("add",self.left,self.right)

    def test_commutative_but_not_ordered(self):
        flipped = ("add",self.right,self.left)
        self.assertEqual(canonical(self.tree)[0],canonical(flipped)[0])
        self.assertNotEqual(canonical(("sub",self.left,self.right))[0],
                            canonical(("sub",self.right,self.left))[0])
        p,args,t = next(fragments(("rotl1",flipped)))
        compiled = compile_tree(p,map(compile_tree,args))
        self.assertEqual(list(map(compiled,INPUTS)),list(map(compile_tree(t),INPUTS)))

    def test_distinct_support_and_positive_savings(self):
        entries = [(None,self.tree),(None,("0",))]
        repeated = {"trace":[[True,[0,0,0],[],[]]]}
        single = {"trace":[[True,[1,0,1],[],[]]]}
        stopped = {"trace":[[False,[0,0,0],[],[]]]}
        self.assertIsNone(mine(entries,[repeated,repeated,stopped]))
        self.assertIsNone(mine(entries,[single]*3))
        proposal = mine(entries,[single]*4)
        self.assertEqual(proposal["gain"],1)
        self.assertEqual(proposal["support"],[(i,1) for i in range(4)])

    def test_prefix_causality(self):
        entries = [(1,1,0,lambda x,j=j:j,None) for j in range(8)]
        tape = [((0,0,0),(1,2,3)),((1,1,1),(1,2,3))]
        short = solve(entries,[],100,tape[:1])
        long = solve(entries,[],100,tape)
        self.assertEqual(short["trace"],long["trace"][:2])
        self.assertEqual(long["trace"][-1][1],[1,2,3])


if __name__=="__main__":
    unittest.main()
