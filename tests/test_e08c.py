import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from report_e08c import CELLS, GROUPS, SEEDS, changes, decisions, localized, panel
sys.path.pop(0)


class CrossedTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(group=g, retrieval=r, library=l, seed=s, family=i, cost=5,
                          final=True, nodes=90)
                     for g, families in GROUPS.items() for r, l in CELLS
                     for s in SEEDS for i in families]
        self.groups = panel(self.rows)
        self.ret = self.groups["retention"]

    def test_localization_requires_task_agreement(self):
        for l in (4, 16):
            for row in self.ret[16, l][:5]:
                row["cost"] += 1
        self.assertFalse(localized(self.ret))
        for l in (4, 16):
            self.ret[16, l][5]["cost"] += 1
        self.assertTrue(localized(self.ret))
        self.ret[4, 16][0]["cost"] -= 1
        self.ret[4, 16][1]["cost"] += 1
        self.assertFalse(localized(self.ret))
        self.assertEqual(changes(self.ret), (0.3, 0.3, 0, 0, 0))

    def test_interaction_direction(self):
        self.ret[4, 16][0]["cost"] -= 2
        self.assertEqual(changes(self.ret), (0, 0.1, -0.1, 0, 0.1))

    def test_frozen_gate_and_order_ties(self):
        baseline = [dict(row, cost=6, nodes=100) for row in self.groups["primary"][4, 16]]
        self.assertTrue(all(decisions(self.groups, baseline).values()))
        for row in baseline:
            if row["seed"] < 7602:
                row["cost"] = 5
        self.assertFalse(decisions(self.groups, baseline)["beats retrieval"])
        self.groups["primary"][16, 16][0]["nodes"] -= 1
        self.assertFalse(decisions(self.groups, baseline)["matches or beats full hybrid"])

    def test_duplicate_cannot_replace_missing_task(self):
        with self.assertRaises(AssertionError):
            panel(self.rows[:-1] + self.rows[:1])
