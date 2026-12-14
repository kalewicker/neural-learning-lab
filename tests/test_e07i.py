import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07i_worker import POINTS,WIDTH,Screen
from report_e07i import FULL,KEYS,SUFFIX,costs,passed
sys.path.pop(0)


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.stats = dict(survivors=0,collisions=0,fills=[])
        self.touched = set()

    def test_collision_cannot_hide_later_binding(self):
        self.assertEqual(len(set(POINTS)),512)
        self.assertEqual(WIDTH,8)
        def wrong(x):
            return int(x==POINTS[-1])
        def zero(x):
            return 0
        index = Screen([(6,6,0,fn,(body,None)) for fn,body in
                        [(wrong,"a"),(zero,"a"),(zero,"a"),(wrong,"b"),(zero,"c")]])
        for _ in range(2):
            self.assertEqual(index.lookup(bytes(512),self.stats,self.touched),{"a":1,"c":4})
        self.assertEqual(self.stats,dict(survivors=10,collisions=4,fills=list(range(5))))
        self.assertEqual(self.touched,set(range(5)))

    def test_key_miss_never_completes_table(self):
        calls = []
        def fn(x):
            calls.append(x)
            return 0
        index = Screen([(6,6,0,fn,("a",None))])
        self.assertEqual(index.lookup(bytes([1])*512,self.stats,self.touched),{})
        self.assertEqual(calls,list(POINTS[:8]))
        self.assertEqual(index.cache,{})
        with self.assertRaises(ValueError):
            index.lookup(bytes(8),self.stats,self.touched)

    def test_full_coverage_and_repeated_hits(self):
        rows = [dict(fills=n,touched=12960,acquisition=3,discovery=4,transfer=5) for n in (12960,0)]
        self.assertEqual(KEYS+12960*SUFFIX,FULL)
        self.assertEqual(costs(rows)["index"],(FULL,FULL))
        self.assertFalse(passed(costs(rows)))
        self.assertEqual(costs(rows,True)["index"],(2*FULL,2*FULL))

    def test_exact_threshold_requires_total_savings(self):
        self.assertTrue(passed({"index":(10,5),"A":(15,10),"A+B+native C":(20,15)}))
        self.assertFalse(passed({"index":(10,5),"A":(15,10),"A+B+native C":(20,20)}))
