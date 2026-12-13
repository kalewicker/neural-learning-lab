import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07c import PAIRS,arms,checkpoint,recipients,signature
from report_e07c import FORKS,NAMES,SEEDS,summarize
sys.path.pop(0)


class FamilyTests(unittest.TestCase):
    def test_missing_parent_keeps_both_arms(self):
        p,u = PAIRS[0]
        self.assertEqual(checkpoint(p,[u]),[])
        self.assertEqual(set(dict(arms([],u,7300))),set(NAMES))
        self.assertTrue(all(not lib for _,lib in arms([],u,7300)))

    def test_semantic_separation_and_removal(self):
        self.assertEqual(len({signature(w+p) for pair in PAIRS for p in pair for w in ("","n","rn")}),30)
        for p,u in PAIRS:
            self.assertEqual(checkpoint(p,[p]),[p])
            configs = recipients([p],["n"+p],p,u)
            self.assertEqual(configs["remove"],[p,"n"+u])
            self.assertEqual(configs["transplant"],configs["rescue"])
            self.assertEqual(recipients([p],[u],p,u)["remove"],[p,u,"n"+u])

    def setUp(self):
        self.b = [dict(seed=s,name=n,found=n=="access",available=True,parents=3,
                       correct=[1,2] if n=="access" else [2])
                  for s,n in itertools.product(SEEDS,("A",*NAMES))]
        self.c = [dict(seed=s,name=n,fork=f,queries=60 if f=="rescue" or
                       (n=="access" and f!="remove") else 80,final=16,used=int(n=="access"))
                  for s,n,f in itertools.product(SEEDS,NAMES,FORKS)]

    def test_facilitation_is_separate_from_necessity(self):
        r = summarize(self.b,self.c)
        self.assertTrue(r["facilitation"])
        self.assertEqual((r["gained"],r["lost"],r["failed"]),(5,0,[]))
        next(x for x in self.b if x["name"]=="absent")["found"] = True
        r = summarize(self.b,self.c)
        self.assertTrue(r["facilitation"])
        self.assertEqual(r["failed"],["controls"])

    def test_equal_support_or_worse_final_blocks_facilitation(self):
        for x in self.b:
            if x["name"]=="deprived":
                x["correct"] = [2,3]
        r = summarize(self.b,self.c)
        self.assertEqual((r["gained"],r["lost"]),(5,5))
        self.assertFalse(r["facilitation"])
        self.setUp()
        next(x for x in self.c if x["name"]=="access" and x["fork"]=="transplant")["final"] = 15
        self.assertFalse(summarize(self.b,self.c)["facilitation"])

    def test_duplicate_replacing_missing_fork_fails(self):
        with self.assertRaises(ValueError):
            summarize(self.b,self.c[:-1]+self.c[:1])
