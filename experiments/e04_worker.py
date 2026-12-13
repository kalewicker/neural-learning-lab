"""E04 public worker. Compile expression trees into pure scalar Python callables."""
import itertools
import json
import operator
import random
import sys
import time
from dnl.dsl import catalogue, vector

OPS = {"add":operator.add, "sub":operator.sub, "xor":operator.xor}
Q_OP = random.Random(7400).choice(list(OPS))


def rot(x):
    return ((x << 1) & 7) | (x >> 2)


def compile_expr(expr):
    if not expr.args:
        if expr.op.startswith("x"):
            return operator.itemgetter(int(expr.op[1]))
        return lambda x, c=int(expr.op): c
    return combine(expr.op, *map(compile_expr,expr.args))


def combine(op, a, b=None):
    if op=="rotl1":
        return lambda x: rot(a(x))
    fn = OPS[op]
    return lambda x: fn(a(x), b(x)) & 7


def macro(name,a,b,c):
    if name=="I":
        return combine("xor",combine("rotl1",a),combine("add",b,c))
    if name=="M":
        return lambda x: rot(a(x)) ^ ((b(x)+c(x)) & 7)
    if name=="N":
        return lambda x: (rot(a(x)) - b(x) - c(x)) & 7
    fn = OPS[Q_OP]
    return lambda x: rot(fn(a(x),b(x)^c(x)) & 7)


def grammar(arm):
    lib = "" if arm in ("P","P2") else arm
    base = [(1+len(e.args),compile_expr(e)) for _,e in catalogue()]
    leaves = [f for size,f in base if size==1]
    primitive = base+[(n+1,combine("rotl1",f)) for n,f in base]
    for op in OPS:
        for i,(n,a) in enumerate(base):
            for j,(m,b) in enumerate(base):
                if op=="sub" or i<=j:
                    primitive.append((1+n+m,combine(op,a,b)))
    templates = []
    for family in ["",*lib]:
        group = primitive if not family else [
            (6,macro(family,*args)) for args in itertools.product(leaves,repeat=3)]
        for wrap in (0,1):
            for n,f in group:
                templates.append(((4 if family else n)+wrap,n+wrap,
                                  int(family not in ("","I")),combine("rotl1",f) if wrap else f))
    return sorted(templates,key=lambda t:t[0])


class Search:
    def __init__(self,templates,limit):
        self.templates = templates
        self.limit = limit
        self.index = self.work = self.calls = 0

    def update(self,xs,ys):
        pos = len(xs)-1
        while self.index<len(self.templates):
            _,cost,call,fn = self.templates[self.index]
            while pos<len(xs):
                if self.work+cost>self.limit:
                    return False
                self.work += cost
                self.calls += call
                if fn(xs[pos])!=ys[pos]:
                    break
                pos += 1
            else:
                return True
            pos = 0
            self.index += 1
        return False


def solve(templates,arm):
    start = time.process_time_ns()
    definition = 0 if arm in ("P","P2") else 6*len(arm)
    limit = (600000 if arm=="P2" else 300000)-definition
    searches = [Search(templates,limit) for _ in range(3)]
    xs,ys = [],[]
    ok = True
    for q in range(33):
        if q:
            x,y = json.loads(input())
            xs.append(vector(x))
            ys.append(vector(y))
            ok = all(s.update(xs,[y[j] for y in ys]) for j,s in enumerate(searches))
        print(json.dumps([ok,[s.index for s in searches],[s.work for s in searches],
                          [s.calls for s in searches],time.process_time_ns()-start]),flush=True)
        if not ok:
            return


if __name__=="__main__":
    arm = sys.argv[1]
    start = time.process_time_ns()
    templates = grammar(arm)
    print(json.dumps([len(templates),time.process_time_ns()-start]),flush=True)
    while json.loads(input())=="begin":
        solve(templates,arm)
