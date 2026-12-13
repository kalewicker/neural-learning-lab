"""Public Z/8Z scalar grammar. Vector rules pack three scalar behaviors."""
from dataclasses import dataclass
from functools import cache
from itertools import product

INPUTS = tuple(product(range(8), repeat=3))
ARITY = {"add": 2, "sub": 2, "xor": 2, "rotl1": 1}


def vector(x):
    if type(x) not in (tuple, list) or len(x) != 3 or any(
        type(i) is not int or not 0 <= i < 8 for i in x
    ):
        raise ValueError("expected three 3-bit integers")
    return tuple(x)


@dataclass(frozen=True, order=True)
class Expr:
    op: str
    args: tuple = ()

    def __post_init__(self):
        leaves = ("x0", "x1", "x2", *map(str, range(8)))
        if type(self.args) is not tuple or len(self.args) != ARITY.get(
            self.op, 0 if self.op in leaves else -1
        ) or not all(isinstance(a, Expr) for a in self.args):
            raise ValueError("invalid scalar expression")

    def table(self):
        if not self.args:
            if self.op.startswith("x"):
                return bytes(x[int(self.op[1])] for x in INPUTS)
            return bytes([int(self.op)]) * len(INPUTS)
        left = self.args[0].table()
        if self.op == "rotl1":
            return bytes(((v << 1) & 7) | (v >> 2) for v in left)
        fn = {"add": int.__add__, "sub": int.__sub__, "xor": int.__xor__}[self.op]
        return bytes(fn(a, b) & 7 for a, b in zip(left, self.args[1].table()))


@cache
def catalogue():
    """One simplest representative per behavior, depth at most one."""
    leaves = tuple(Expr(x) for x in ("x0", "x1", "x2", *map(str, range(8))))
    expressions = list(leaves)
    for op, arity in sorted(ARITY.items(), key=lambda item: item[1]):
        for args in product(leaves, repeat=arity):
            if op in ("add", "xor") and args[0] > args[1]:
                continue
            expressions.append(Expr(op, args))
    representatives = {}
    for expr in expressions:
        representatives.setdefault(expr.table(), expr)
    return tuple(sorted(representatives.items()))


def tables():
    return tuple(t for t, _ in catalogue())
