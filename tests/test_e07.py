import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from e07_worker import BIND, patterns, cost, signature
from e07 import M, U, T, V, forks, conditions
sys.path.pop(0)


class ChainTests(unittest.TestCase):
    def test_public_grammar(self):
        self.assertEqual(len(set(patterns(3,1))),90)
        self.assertEqual(len(set(BIND)),144)
        self.assertIn(M,patterns(3,1))
        self.assertEqual(cost(T),8)
        self.assertEqual(cost(U),cost(M))
        self.assertEqual(cost(V),cost(T))

    def test_alias_removal_and_rescue(self):
        alias = "nxa??r?"
        self.assertEqual(signature(alias),signature(T))
        self.assertEqual(len(set(map(signature,[M,U,T,V]))),4)
        result = forks([M],[alias])
        self.assertEqual(result["remove"],[M,V])
        self.assertEqual(result["rescue"],[M,T,V])
        self.assertEqual(result["native"],result["sham"])

    def test_other_discovery_preserved(self):
        self.assertEqual(forks([M],[U])["remove"],[M,U,V])
        self.assertEqual(forks([M],[U])["rescue"],[M,U,T,V])
        self.assertEqual(forks([],[])["transplant"],[V])

    def test_immutable_clones(self):
        lib = [M]
        runs = conditions(lib,[],7101,4)
        self.assertEqual(dict(runs)["deprived"],[U])
        self.assertEqual(dict(runs)["access"],[M])
        self.assertEqual(dict(runs)["intact"],[M,U])
        self.assertEqual(lib,[M])
