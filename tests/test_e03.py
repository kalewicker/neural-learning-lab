import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from experiments.e03_worker import Ensemble, Search


@unittest.skipIf(np is None, "install requirements-e03.txt")
class BoundedTests(unittest.TestCase):
    def test_recovery(self):
        tables = np.array([[0,0],[0,1],[1,0],[1,1]])
        search = Search(np.arange(4),2)
        search.advance(tables,[],[])
        self.assertEqual(search.pool.tolist(),[0,1])
        search.advance(tables,[0],[1])
        self.assertEqual(search.pool.tolist(),[2,3])
        self.assertEqual(search.reads,4)
        self.assertEqual(search.scores(tables,[1]).item(),1)
        search.advance(tables,[0,1],[1,0])
        self.assertEqual(search.pool.tolist(),[2])
        self.assertEqual(search.reads,6)

    def test_prefix_exhaustion(self):
        tables = np.array([[0],[0],[1]])
        search = Search(np.arange(2),1)
        search.advance(tables,[],[])
        search.advance(tables,[0],[1])
        self.assertEqual(len(search.pool),0)
        self.assertEqual(search.cursor,2)

    def test_ensemble(self):
        net = Ensemble(7100)
        self.assertEqual(sum(w.size for w in net.params),9480)
        p,js = net.predict()
        np.testing.assert_allclose(p.sum(-1),1)
        self.assertTrue((js>=0).all())
        self.assertTrue((js<=3*np.log2(3)).all())
        net.update([0],[[0,1,2]])
        p2,_ = net.predict()
        self.assertTrue(np.all(p2[0,np.arange(3),np.arange(3)]>p[0,np.arange(3),np.arange(3)]))
        np.testing.assert_array_equal(Ensemble(7100).predict()[0],p)
