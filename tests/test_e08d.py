import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from e08d_worker import bounded
from report_e08d import ARMS, GROUPS, SEEDS, decisions, paired, panel
sys.path.pop(0)


class PriorityTests(unittest.TestCase):
    def test_upper_midpoints_and_ordered_fallback(self):
        base = [(i, 0, 0, None, None if i < 2 else ("body", i)) for i in range(2563)]
        eligible = [0, 1] + list(range(2, 2562, 2))
        for policy, expected in (("head", eligible[2:322]), ("spaced", eligible[4::4])):
            prefix, tail, selected, deferred = bounded(base, eligible, policy)
            self.assertEqual((selected, deferred), (320, 960))
            self.assertEqual(prefix, [0, 1] + expected)
            selected_ids = set(prefix)
            self.assertEqual(tail, [row for row in base if row[0] not in selected_ids])
            self.assertCountEqual([base[i] for i in prefix] + tail, base)

    def test_small_and_uneven_sets(self):
        for n in (0, 1, 320, 321, 759):
            base = [(i, 0, 0, None, ("p", i)) for i in range(n)]
            prefix, tail, count, deferred = bounded(base, list(range(n)), "spaced")
            self.assertEqual(len(set(prefix)), min(n, 320))
            self.assertEqual(prefix, sorted(prefix))
            self.assertEqual((count, deferred), (len(prefix), len(tail)))
            self.assertCountEqual(prefix + [row[0] for row in tail], range(n))


class DecisionTests(unittest.TestCase):
    def test_head_cannot_rescue_spaced(self):
        rows = [dict(group=g, arm=a, seed=s, family=i, cost=5, final=True, nodes=99)
                for g, families in GROUPS.items() for i in families for s in SEEDS for a in ARMS]
        groups = panel(rows)
        baseline = [dict(row, cost=6, nodes=100) for row in groups["primary"]["full"]]
        for r in groups["retention"]["spaced"][:5]:
            r["cost"] += 1
        self.assertTrue(all(decisions(groups, baseline).values()))
        groups["retention"]["spaced"][5]["cost"] += 1
        groups["primary"]["spaced"][0]["nodes"] += 1
        result = decisions(groups, baseline)
        self.assertFalse(result["retention"])
        self.assertFalse(result["matches or beats full visits"])

    def test_partial_recovery_and_new_slowdown(self):
        def rows(*values):
            return [dict(cost=v) for v in values]
        groups = dict(early=rows(5, 5, 5, 5), full=rows(7, 7, 5, 6), spaced=rows(6, 5, 6, 6))
        self.assertEqual(paired(groups, "spaced"), (2, 1, 1, 1, 1))
