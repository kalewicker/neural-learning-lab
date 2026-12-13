import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from vectors import validate
sys.path.pop(0)


class SplitTests(unittest.TestCase):
    def setUp(self):
        # Synthetic 512-row signatures isolate semantic validation from generation.
        self.tasks = [(bytes([i])*512,bytes([80+i])*512,bytes([160+i])*512)
                      for i in range(80)]
        self.families = ({t[0] for t in self.tasks[:32]},
                         {t[0] for t in self.tasks[32:48]})

    def test_duplicate(self):
        self.tasks[20] = self.tasks[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(self.tasks,self.families)

    def test_coordinate(self):
        self.tasks[20] = (self.tasks[0][0],*self.tasks[20][1:])
        with self.assertRaisesRegex(ValueError, "coordinate"):
            validate(self.tasks,self.families)

    def test_hidden_motif(self):
        self.tasks[0] = (self.tasks[0][0],self.tasks[40][0],self.tasks[0][2])
        with self.assertRaises(ValueError):
            validate(self.tasks,self.families)
        self.tasks[0] = (self.tasks[0][0],bytes([80])*512,self.tasks[0][2])
        self.tasks[64] = (self.tasks[40][0],*self.tasks[64][1:])
        with self.assertRaisesRegex(ValueError,"motif"):
            validate(self.tasks,self.families)

    def test_distance_boundary(self):
        for d in (32,1):
            self.tasks[64] = tuple(bytes([255])*d+t[d:] for t in self.tasks[0])
            if d==32:
                self.assertEqual(validate(self.tasks,self.families)[64],32)
            else:
                with self.assertRaisesRegex(ValueError,"near duplicate"):
                    validate(self.tasks,self.families)
