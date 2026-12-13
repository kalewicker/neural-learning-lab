import unittest
from experiments.exact_worker import choose
from experiments.report_e02 import report
from pathlib import Path
from tempfile import TemporaryDirectory


class ExactSelectionTests(unittest.TestCase):
    def test_entropy_and_tie(self):
        tables = [bytes([0,0,0]), bytes([0,1,1])]
        pools = [(0,1), (0,), (1,)]
        self.assertEqual(choose(tables,pools,[2,1,0]),1)
        self.assertEqual(choose(tables,pools,[2,0]),2)

    def test_joint_entropy(self):
        # The first coordinate favors 0, but two other coordinates favor 1.
        tables = [bytes([0,0]), bytes([1,0]), bytes([0,1])]
        pools = [(0,1), (0,2), (0,2)]
        self.assertEqual(choose(tables,pools,[0,1]),1)

    def test_incomplete_report(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path/"tasks.jsonl").write_text("")
            with self.assertRaises(ValueError):
                report(path)
