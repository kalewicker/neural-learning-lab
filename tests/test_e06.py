"""Mechanism-level checks for support encoding, masked guidance and query costs."""
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
    from e06_guide import Network, encode, ranking, rewrite, productions
    from e06_worker import query
    sys.path.pop(0)


@unittest.skipIf(np is None, "install requirements-e03.txt")
class GuideTests(unittest.TestCase):
    def test_set_and_mask(self):
        model = Network(25,15)
        x = encode([(2,1,0),(3,5,7),(4,0,1)],np.array([[1,3,7],[0,2,5]]))
        p,_ = model.forward(x)
        alt,_ = model.forward(x[:,[2,0,1],:])
        np.testing.assert_allclose(alt,p,rtol=1e-12)
        np.testing.assert_allclose(p.sum(-1),1)
        self.assertTrue(np.all(p[:,:,-1]==0))
        self.assertTrue(np.all(Network(25,16).forward(x)[0][:,:,-1]>0))

    def test_backprop(self):
        model = Network(31,16)
        x = np.random.default_rng(4).normal(size=(4,3,32))
        y = np.zeros((4,11,16))
        y[:,0,2] = 2
        y[:,2,4] = 1
        def loss():
            return -(y*np.log(model.forward(x)[0])).sum()/y.sum()
        for w,g in zip(model.weights,model.gradient(x,y)):
            i = np.unravel_index(np.argmax(np.abs(g)),g.shape)
            saved = w[i]
            w[i] = saved+1e-6
            hi = loss()
            w[i] = saved-1e-6
            lo = loss()
            w[i] = saved
            self.assertAlmostEqual((hi-lo)/2e-6,g[i],places=6)

    def test_order_exploration(self):
        p = np.linspace(.01,.1,32)
        ranks = ranking(p,np.ones(32),np.arange(32),np.arange(32),5)
        self.assertEqual(ranks[:5],list(range(5)))
        self.assertEqual(ranks[9::10],[9,19,29])
        self.assertEqual(sorted(ranks),list(range(32)))
        self.assertEqual(ranks[5],31)

    def test_call_rewrite(self):
        body = ("xor",("rotl1",("?",)),("add",("?",),("?",)))
        expr = ("rotl1",("xor",("add",("x1",),("7",)),("rotl1",("x2",))))
        t = rewrite(expr,body)
        self.assertEqual(t,("rotl1",("call",("x2",),("x1",),("7",))))
        self.assertEqual(list(productions(t)),[11,31,138,153,167])

    def test_probe_cost(self):
        entries = [(1,1,0,lambda x:0),(1,1,0,lambda x:1),(4,6,1,lambda x:x[2])]
        choice,work,calls = query(entries,[[0,1,2]]*3,[0]*3,[8,9],[(0,0,0)],[(0,0,0)])
        self.assertEqual(choice,9)
        self.assertEqual(work,3*(1+6+2*7))
        self.assertEqual(calls,9)
