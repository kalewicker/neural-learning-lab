import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from e08f import move
from e08f_worker import choose
from report_e08f import decisions
sys.path.pop(0)


class FourthQueryTests(unittest.TestCase):
    def test_stable_moves(self):
        tape = list(range(32))
        for i in range(8):
            result = move(tape, i)
            self.assertEqual(result[:4], [0, 1, 2, 3+i])
            self.assertEqual(result[4:], [v for v in tape[3:] if v != 3+i])
        self.assertEqual(tape, list(range(32)))

    def test_disagreement_and_tied_maximum(self):
        entries = [(0, 2, 0, lambda x: 0, None), (0, 3, 0, lambda x: int(x >= 5), None)]
        observed = [(i, [0]*3) for i in range(3)]
        d = choose(entries, [0]*3, observed, list(range(3, 11)))
        self.assertEqual(d["choice"], 2)
        self.assertEqual(d["scores"], [0, 0]+[3]*6)
        self.assertEqual((d["reads"], d["checks"], d["pairs"]), (3, 9, 24))
        self.assertEqual((d["lookahead"], d["scoring"]), (27, 120))
        with self.assertRaises(ValueError):
            choose(entries, [0]*3, observed + observed, list(range(3, 11)))

    def test_truncation_and_first_mismatch(self):
        good = (0, 2, 0, lambda x: 0, None)
        bad = (0, 3, 0, lambda x: 1, None)
        d = choose([good] + [bad]*128 + [good], [0]*3, [(0, [0]*3)]*3, list(range(8)))
        self.assertEqual(d["members"], [[0]]*3)
        self.assertEqual((d["checks"], d["lookahead"], d["choice"]), (384, 1152, 0))

    def test_order_ties_and_charged_work(self):
        rows = [dict(seed=s, group="primary", block=16, fixed_cost=5, active_cost=4,
                     uniform_cost=4.5, fixed_final=1, uniform_final=1, active_final=1,
                     charged=100, fixed_nodes=100) for s in range(7600, 7605)]
        rows += [dict(group="retention", block=b, active_cost=5, active_final=1) for b in (4, 16)]
        self.assertTrue(all(all(d.values()) for d in decisions(rows)))
        rows[0]["fixed_cost"] = rows[1]["fixed_cost"] = 4
        rows[2]["charged"] += 1
        signal, practical = decisions(rows)
        self.assertFalse(signal["four order wins"])
        self.assertFalse(practical["charged visits"])
