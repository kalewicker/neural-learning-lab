import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07g import mix
from report_e07g import acquisition_counts,gates
sys.path.pop(0)


class RecurrenceTests(unittest.TestCase):
    def test_nested_levels_preserve_backgrounds(self):
        base = [(i,i+1,i+2) for i in range(24)]
        noise = list(range(100,124))
        self.assertEqual(mix(base,noise,"full"),base)
        half = mix(base,noise,"half")
        zero = mix(base,noise,"zero")
        self.assertEqual(half[::2],base[::2])
        self.assertEqual(half[1::2],zero[1::2])
        self.assertEqual([r[0] for r in zero],noise)
        self.assertEqual([r[1:] for r in zero],[r[1:] for r in base])
        for start,stop in ((0,16),(16,24)):
            self.assertEqual(sum(half[k]==base[k] for k in range(start,stop)),(stop-start)//2)
        with self.assertRaises(ValueError):
            mix(base,noise[:-1],"zero")

    def test_all_acceptances_count_at_zero(self):
        rows = [dict(parent=p,multiple_proposal="wrong",multiple=lib,multiple_found=False)
                for p,lib in [("a",["wrong"]),("a",["wrong"]),("b",[])]]
        self.assertEqual(acquisition_counts(rows,"multiple"),[3,2,0,1])

    def test_thresholds_are_separate(self):
        passed = (dict(multiple=4),[])
        missed = (dict(multiple=3),["empty"])
        self.assertEqual(gates([passed]*4+[missed],2),dict(chain=True,acquisition=True,specificity=True))
        self.assertEqual(gates([passed]*3+[missed]*2,3),dict(chain=False,acquisition=False,specificity=False))
        self.assertEqual(gates([(dict(multiple=5),["single"])]*5,0),
                         dict(chain=False,acquisition=True,specificity=True))
