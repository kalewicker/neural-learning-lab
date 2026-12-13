"""Public bounded learner. No project imports, private identifiers or rewards."""
import base64
import json
import math
import random
import sys
import time

import numpy as np

X = np.eye(8)[np.indices((8,8,8)).reshape(3,-1).T].reshape(512,24)


def entropy(p):
    return -(p*np.log2(np.maximum(p,1e-300))).sum(axis=-1)


class Ensemble:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.params = [rng.normal(0,math.sqrt(2/24),(3,24,64)),np.zeros((3,1,64)),
                       rng.normal(0,math.sqrt(2/64),(3,64,24)),np.zeros((3,1,24))]
        self.m = [np.zeros_like(w) for w in self.params]
        self.v = [np.zeros_like(w) for w in self.params]

    def forward(self, x):
        w,b,u,c = self.params
        h = np.maximum(0,x@w+b)
        z = (h@u+c).reshape(3,len(x),3,8)
        p = np.exp(z-z.max(axis=-1,keepdims=True))
        return h,p/p.sum(axis=-1,keepdims=True)

    def predict(self):
        _,p = self.forward(X)
        avg = p.mean(axis=0)
        return avg,(entropy(avg)-entropy(p).mean(axis=0)).sum(axis=-1)

    def update(self, xs, ys):
        n = len(xs)
        x = X[xs]
        h,p = self.forward(x)
        dz = (p-np.eye(8)[ys]).reshape(3,n,24)/(3*n)
        dh = (dz@self.params[2].transpose(0,2,1))*(h>0)
        grads = [x.T@dh,dh.sum(1,keepdims=True),h.transpose(0,2,1)@dz,dz.sum(1,keepdims=True)]
        scale = np.maximum(1,np.sqrt(sum((g*g).sum((1,2),keepdims=True) for g in grads)))
        for w,m,v,g in zip(self.params,self.m,self.v,grads):
            g = g/scale
            m *= .9
            m += .1*g
            v *= .999
            v += .001*g*g
            w *= 1-3e-4*1e-4
            w -= 3e-4*(m/(1-.9**n))/(np.sqrt(v/(1-.999**n))+1e-8)


class Search:
    def __init__(self, order, k):
        self.order,self.k = order,k
        self.cursor = self.reads = 0
        self.pool = np.array([],dtype=int)

    def advance(self, tables, xs, ys):
        if xs:
            self.reads += len(self.pool)
            self.pool = self.pool[tables[self.pool,xs[-1]]==ys[-1]]
        # Examine no more fresh IDs than empty slots, with vectorized support checks.
        while len(self.pool)<self.k and self.cursor<len(self.order):
            ids = self.order[self.cursor:self.cursor+self.k-len(self.pool)]
            self.cursor += len(ids)
            self.reads += len(ids)*len(xs)
            if xs:
                ids = ids[(tables[ids[:,None],xs]==ys).all(axis=1)]
            if len(ids):
                self.pool = np.concatenate((self.pool,ids))

    def scores(self,tables,remaining):
        values = tables[self.pool[:,None],remaining]
        hist = np.bincount((values+8*np.arange(len(remaining))).ravel(),
                           minlength=8*len(remaining)).reshape(-1,8)
        return entropy(hist/len(self.pool))


def pack(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def run(tables,policy,k,limit,seed):
    start = time.process_time_ns()
    order = list(range(3971))
    random.Random(seed+10000).shuffle(order)
    pools = [Search(np.array(order[:limit]),k) for _ in range(3)]
    shuffled = list(range(512))
    random.Random(seed).shuffle(shuffled)
    net = Ensemble(seed) if policy in ("N","H") or (policy,k,limit)==("R",128,3971) else None
    direct = net is not None and policy!="H"
    xs,ys = [],[]
    selection = 0
    reason = None
    for q in range(33):
        e = {}
        if reason is None:
            for j,p in enumerate(pools):
                p.advance(tables,xs,[y[j] for y in ys])
            if any(not len(p.pool) for p in pools):
                reason = "search_limit"
            elif all(len(p.pool)==1 and p.cursor==3971 for p in pools):
                reason = "identified"
            elif q==32:
                reason = "cap"
        if net:
            if xs:
                net.update(xs,ys)
            probs,js = net.predict()
            e.update(neural=pack(probs.argmax(-1).astype("u1")),js=pack(js.astype("<f8")))
        action = None
        if q<32 and (reason is None or direct):
            remaining = np.array([i for i in range(512) if i not in xs])
            action = next(i for i in shuffled if i not in xs)
            if policy!="R":
                scores = np.zeros(len(remaining))
                if policy in ("S","H"):
                    for p in pools:
                        if len(p.pool)>1:
                            selection += len(p.pool)*len(remaining)
                            scores += p.scores(tables,remaining)
                if policy=="N":
                    scores = js[remaining]
                if policy=="H":
                    scores = .5*(scores/9+js[remaining]/(3*math.log2(3)))
                if scores.max()>0:
                    action = int(remaining[np.argmax(scores>=scores.max()-1e-12)])
            if net:
                e["pre"] = probs[action].tolist()
        e.update(x=action,reason=reason,selection=selection,reads=sum(p.reads for p in pools),
                 cursors=[p.cursor for p in pools],pools=[p.pool.tolist() for p in pools],
                 cpu=time.process_time_ns()-start)
        print(json.dumps(e),flush=True)
        if action is None:
            return
        reply = json.loads(input())
        if type(reply)!=list or len(reply)!=3 or any(type(v)!=int or not 0<=v<8 for v in reply):
            raise ValueError("bad reply")
        xs.append(action)
        ys.append(reply)


if __name__=="__main__":
    tables = np.fromfile("public.bin",dtype="u1").reshape(3971,512)
    while (config:=json.loads(input())) is not None:
        run(tables,*config)
