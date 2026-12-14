import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from e08b_worker import merge, partition
from report_e08b import ARMS, GROUPS, SEEDS, decisions
sys.path.pop(0)


class MatchedPrefixTests(unittest.TestCase):
    def test_context_binding_duplicates_and_stable_order(self):
        def entry(body, binding):
            return (6, 6, 0, None, (body, binding))
        base = [(1, 1, 0, None, None), entry("p", 1), entry("p", 2),
                entry("rp", 1), entry("rnp", 1), entry("np", 2)]
        prefix, tail, counts = partition(base, [1, 0, 1])
        self.assertEqual(prefix, [0, 1, 3, 4])
        self.assertEqual(tail, [base[2], base[5]])
        self.assertEqual(counts, dict(reads=3, attempts=10, probes=5))
        cheap, tie = (4, 6, 1, None, None), (6, 8, 1, None, None)
        with patch("e08b_worker.additions", return_value=[cheap, tie]):
            hybrid = merge(base, prefix, tail, ["p"])
        self.assertEqual(hybrid, [base[i] for i in prefix] + [cheap] + tail + [tie])
        self.assertEqual(len(tail), 2)

    def test_retention_and_ties(self):
        rows = [dict(seed=s, family=i, group=g, arm=a, block=k, final=True,
                     cost=5 if a == "hybrid" else 6, nodes=99 if a == "hybrid" else 100)
                for s in SEEDS for g, ids in GROUPS.items() for i in ids
                for a in ARMS for k in (4, 16)]
        for r in rows:
            if r["arm"] == "hybrid" and r["block"] == 16 and r["group"] == "retention" and r["family"] == 1:
                r["cost"] += 1
        self.assertTrue(all(decisions(rows).values()))
        for r in rows:
            if r["arm"] == "hybrid" and r["block"] == 16 and r["seed"] < 7602:
                r["cost"] += 1
        result = decisions(rows)
        self.assertFalse(result["four order wins"])
        self.assertFalse(result["retention"])
        self.assertTrue(result["queries below both controls"])
