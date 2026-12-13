import io
import json
import sys
import unittest

from dnl.agent import Belief
from dnl.dsl import Expr, INPUTS, tables
from dnl.private_env import World, episode, metrics, targets


class ReferenceTests(unittest.TestCase):
    def test_primitives(self):
        x, y = Expr("x0"), Expr("x1")
        for op, expected in [
            ("add", [(a+b)%8 for a,b,_ in INPUTS]),
            ("sub", [(a-b)%8 for a,b,_ in INPUTS]),
            ("xor", [a^b for a,b,_ in INPUTS]),
            ("rotl1", [2*(a%4)+a//4 for a,_,_ in INPUTS]),
        ]:
            self.assertEqual(Expr(op, (x,) if op == "rotl1" else (x,y)).table(),
                             bytes(expected))
        for n in range(8):
            self.assertEqual(Expr(str(n)).table(), bytes([n])*512)

    def test_fixture(self):
        rules = tables()
        self.assertEqual(len(set(rules)), 86)
        x, y, z = map(Expr, ("x0", "x1", "x2"))
        fixture = (Expr("add",(x,y)), Expr("xor",(y,z)), Expr("rotl1",(x,)))
        w = World([rules.index(e.table()) for e in fixture], 2)
        self.assertEqual(w.query((1,2,3)), (3,1,2))
        self.assertEqual(w.query((7,0,4)), (7,4,7))

    def test_invalid(self):
        for args in [("add", (Expr("1"),)), ("8", ()), ("bad", ()), ("x0", [1])]:
            with self.assertRaises(ValueError):
                Expr(*args)

    def test_charges(self):
        w = World((0,1,2), 1)
        for x in [(True,0,0), (0,8,0), (0,1)]:
            with self.assertRaises(ValueError):
                w.query(x)
        w.query(INPUTS[0])
        for x in INPUTS[:2]:
            with self.assertRaises(ValueError):
                w.query(x)
        self.assertEqual(len(w.seen), 1)

    def test_entropy(self):
        b = Belief()
        b.pools = [(0, tables().index(Expr("x0").table())), (0,), (0,)]
        self.assertEqual(b.entropy(0), 0)
        self.assertEqual(b.entropy(64), 1)

    def test_costs(self):
        self.assertEqual(metrics([512], 3)["cost"], 0)
        self.assertEqual(metrics([0,512,0,512], 3)["sustained"], 3)
        self.assertEqual(metrics([460,461], 1)["first90"], 1)
        for v in (511,512):
            m = metrics([0,v], 1)
            self.assertEqual(m["cost"], 1)
            self.assertEqual(m["final_exact"], v == 512)
        self.assertEqual(metrics([0,512], 2)["auc"], .75)
        self.assertEqual(metrics([0], 2)["cost"], 2)

    def test_last_response_and_replay(self):
        for policy in ("active","random"):
            logs = [io.StringIO(), io.StringIO()]
            for log in logs:
                row = episode(targets(7001,1)[0], policy, 1001, 1, log)
                self.assertEqual(row["queries"], 1)
                events = list(map(json.loads, log.getvalue().splitlines()))
                self.assertEqual([e["q"] for e in events], [0,1,1])
                self.assertLess(sum(events[-1]["sizes"]), 258)
            self.assertEqual(logs[0].getvalue(), logs[1].getvalue())

    def test_agent_imports(self):
        import subprocess
        subprocess.run([sys.executable, "-c",
                        "import sys,dnl.agent; assert 'dnl.private_env' not in sys.modules"],
                       check=True)
