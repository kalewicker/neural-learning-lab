import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
import e08a_worker
from report_e08a import ARMS, GROUPS, SEEDS, decisions
sys.path.pop(0)


class SelectionTests(unittest.TestCase):
    def test_only_prefix_and_first_output(self):
        prefix = [([x, 0, 0], [x, 7, 7]) for x in range(3)]
        with self.assertRaises(ValueError):
            e08a_worker.screen([], prefix + prefix)
        candidates = [(0, 6, 1, lambda x: x[0], None),
                      (0, 9, 1, lambda x: 0, None)]
        with patch.object(e08a_worker, "candidates", return_value=candidates):
            self.assertEqual(e08a_worker.screen(["first", "second"], prefix),
                             dict(counts=[1, 1], visits=72, selected="first"))
            prefix[0][1][0] = 5
            self.assertEqual(e08a_worker.screen(["first"], prefix),
                             dict(counts=[0], visits=15, selected=None))

    def test_selection_reduces_search_budget(self):
        with patch.object(e08a_worker, "entries", return_value=[]), patch.object(e08a_worker, "solve") as solve:
            e08a_worker.adapt([], "x?sr??", 234)
            solve.assert_called_once_with([], ["x?sr??"], 999766, [])


class DecisionTests(unittest.TestCase):
    def test_order_ties_and_margins(self):
        cells = {(a, k, g, s): (6, n, 100) for a in ARMS for k in (4, 16)
                 for g, n in GROUPS.items() for s in SEEDS}
        for s in SEEDS:
            cells["evidence", 16, "primary", s] = (5, 16, 99)
            cells["evidence", 16, "retention", s] = (6.25, 4, 100)
        self.assertTrue(all(decisions(cells).values()))
        for s in (7600, 7601):
            cells["evidence", 16, "primary", s] = (6, 16, 99)
        self.assertFalse(decisions(cells)["four improving orders"])
        for s in SEEDS:
            cells["retrieval", 16, "primary", s] = (5, 16, 100)
            cells["learned", 16, "primary", s] = (6, 16, 99)
        cells["evidence", 16, "retention", 7600] = (6.25, 3, 100)
        result = decisions(cells)
        self.assertFalse(result["ahead of all four controls"])
        self.assertFalse(result["lower visits than full"])
        self.assertFalse(result["retention"])
