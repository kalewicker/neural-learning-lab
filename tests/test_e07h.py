import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07h import ARMS,LEVELS,curricula
from e07h_worker import route
from report_e07h import INDEX,evaluate,summarize
sys.path.pop(0)


class SelectorTests(unittest.TestCase):
    def test_thresholds_and_ties(self):
        for pair in [(0,0),(2,2),(8,3),(16,0)]:
            self.assertEqual(route(*pair),"single")
        for pair in [(3,0),(7,0),(8,4),(10,9)]:
            self.assertEqual(route(*pair),"multiple")

    def test_masks_are_nested_in_both_splits(self):
        masks = dict(curricula({"full":[1]*24,"zero":[0]*24},7500))
        self.assertEqual(list(masks),list(LEVELS))
        previous = [1]*24
        for mask,n in zip(masks.values(),(16,8,4,0)):
            self.assertEqual((sum(mask[:16]),sum(mask[16:])),(n,n//2))
            self.assertTrue(all(x<=y for x,y in zip(mask,previous)))
            previous = mask

    def setUp(self):
        self.rows = []
        for level,n,i in itertools.product(LEVELS,ARMS,range(25)):
            use = n=="multiple" or (n=="selective" and level!="zero")
            found = n!="single" and level!="zero"
            self.rows.append(dict(parent="p",seed=i,level=level,method=n,
                branch="multiple" if use else "single",m1=found,m2=found,linked=found,
                acquisition=10 if use else 5,discovery=2,transfer=4,inspections=0,accepted=found,
                native=40,transplant=41,native_final=16,transplant_final=16))

    def test_index_charged_only_when_used(self):
        panel,_,failed = evaluate(self.rows)
        self.assertEqual(failed,[])
        self.assertEqual(panel["single"]["total"],1100)
        self.assertEqual(panel["multiple"]["indexed"],1000+INDEX)
        self.assertEqual(panel["selective"]["cold"],1475+75*INDEX)
        self.assertEqual(summarize([])["indexed"],0)

    def test_equal_counts_do_not_mask_a_paired_loss(self):
        for x in self.rows:
            if x["level"]=="quarter":
                x["linked"] = x["seed"]!=(1 if x["method"]=="selective" else 2)
        self.assertEqual(evaluate(self.rows)[2],["quarter retains all linked discoveries"])

    def test_final_and_zero_controls(self):
        for x in self.rows:
            if x["method"]=="selective" and x["level"]=="zero":
                x["accepted"] = True
            if x["method"]=="selective" and x["level"]=="half":
                x["native_final"] = 15
        self.assertEqual(set(evaluate(self.rows)[2]),{"zero-level acceptances","half native transfer"})
