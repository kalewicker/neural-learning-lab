import io
import json
import secrets
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dnl import private_env as env
from dnl.journal import journal
from dnl.wire import receive, send


class Boundaries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"test.sqlite"
        self.args = (env.targets(7001, 1)[0], "active", 1001, 32)

    def test_read_boundary(self):
        cost = 86*3*513
        for limit, queries in [(cost-1, 0), (cost, 1)]:
            row = env.episode(*self.args, io.StringIO(), max_reads=limit)
            self.assertEqual(row["queries"], queries)
            self.assertEqual(row["reads"], cost*queries)
            self.assertEqual(row["stop_reason"], "read_limit")
            self.assertEqual(row["cost"], 32)

    def test_recovery(self):
        baseline = io.StringIO()
        expected = env.episode(*self.args, baseline)
        dispatched = []
        lookup = env.World.query

        def observe(world, action):
            dispatched.append(action)
            return lookup(world, action)

        def interrupt(stream, kind, value):
            if kind == "vector":
                raise InterruptedError
            send(stream, kind, value)

        with patch.object(env.World, "query", observe):
            with self.assertRaises(InterruptedError), journal(self.path, "a", False) as ledger:
                with patch.object(env, "send", interrupt):
                    env.episode(*self.args, io.StringIO(), ledger=ledger)
            self.assertEqual(len(dispatched), 1)
            with journal(self.path, "a", True) as ledger:
                restored = io.StringIO()
                self.assertEqual(env.episode(*self.args, restored, ledger=ledger), expected)
            self.assertEqual(baseline.getvalue(), restored.getvalue())
            self.assertEqual(len(dispatched), expected["queries"])
            self.assertEqual(len(set(dispatched)), len(dispatched))

    def test_incompatible_or_corrupt(self):
        with journal(self.path, "a", False) as ledger:
            ledger.record({"event": 1})
        with self.assertRaises(ValueError), journal(self.path, "b", True):
            pass
        with self.assertRaises(ValueError), journal(self.path, "a", True) as ledger:
            ledger.record({"event": 2})
        db = sqlite3.connect(self.path)
        with db:
            db.execute("DELETE FROM events")
        db.close()
        with self.assertRaises(ValueError), journal(self.path, "a", True):
            pass

    def test_wire(self):
        for kind, message in [
            ("snapshot", '{"prediction":[0,0,0],"sizes":[1,1,1],"reads":0,"secret":1}'),
            ("snapshot", '{"prediction":[0,0,0],"sizes":[1,1,1],"reads":0,"reads":0}'),
            ("snapshot", '{"prediction":[0,86,0],"sizes":[1,1,1],"reads":0}'),
            ("command", '"stop" '*200), ("command", '"score"'),
            ("vector", '[true,0,1]'), ("vector", '[1,2,3,4]'),
        ]:
            with self.assertRaises(ValueError):
                receive(io.StringIO(message+"\n"), kind)

    def test_isolation(self):
        secret = secrets.token_hex(16)
        messages = []
        def capture(stream, kind, value):
            messages.append((kind, value))
            send(stream, kind, value)
        log = io.StringIO()
        with patch.object(env.World, "secret", secret, create=True), patch.object(
            env, "send", capture
        ), patch.dict("os.environ", {"DNL_SECRET": secret}):
            env.episode(*self.args, log)
        replies = [tuple(e["output"]) for e in map(json.loads,log.getvalue().splitlines())
                   if e["event"] == "response"]
        self.assertEqual(messages, [m for reply in replies for m in (
            ("command", "query"), ("vector", reply))] + [("command", "stop")])
        self.assertNotIn(secret, repr(messages)+log.getvalue())

    def test_public_package_only(self):
        original = env.shutil.copyfile
        def probe(src, dest):
            original(src, dest)
            if src.name == "agent.py":
                with dest.open("a") as f:
                    f.write("\nimport importlib.util, os\n"
                            "assert importlib.util.find_spec('dnl.private_env') is None\n"
                            "assert 'DNL_SECRET' not in os.environ\n")
        with patch.object(env.shutil, "copyfile", probe), patch.dict(
            "os.environ", {"DNL_SECRET": "private"}
        ):
            env.episode(*self.args, io.StringIO())
