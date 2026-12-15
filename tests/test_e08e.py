import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from e08e_worker import choose
from report_e08e import mapping, oracle, wins
sys.path.pop(0)


class EvidenceTests(unittest.TestCase):
    def test_prefix_only_and_first_mismatch_charges(self):
        prefix = [(i, i) for i in range(4)]
        bad = (0, 6, 0, lambda x: 7, None)
        good = (0, 9, 0, lambda x: x, None)
        ranks = list(range(960))
        for n in range(3):
            entries = [good]*n + [bad]*(960-n)
            self.assertEqual(choose(entries, ranks, prefix), dict(count=n,
                             screen=36*n+6*(960-n), choice="full" if n == 1 else "head"))
        with self.assertRaises(ValueError):
            choose(entries, ranks, prefix + [(4, 4)])
        with self.assertRaises(ValueError):
            choose(entries, [0]*960, prefix)

    def test_hindsight_ties_and_pooled_conflicts(self):
        rows = [dict(count=1, full_cost=4, head_cost=7, full_nodes=12, head_nodes=9, cost=4),
                dict(count=1, full_cost=6, head_cost=4, full_nodes=8, head_nodes=9, cost=6),
                dict(count=2, full_cost=5, head_cost=5, full_nodes=8, head_nodes=7, cost=5)]
        self.assertEqual([oracle(r) for r in rows], ["full", "head", "head"])
        self.assertEqual(mapping(rows), {1: "full", 2: "full"})
        self.assertEqual(wins(rows), (1, 2))
        self.assertEqual(oracle(dict(rows[-1], head_nodes=8)), "full")
