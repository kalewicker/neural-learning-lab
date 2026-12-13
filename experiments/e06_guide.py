"""Public production scorer. No private task identifiers or generator."""
import itertools
import math
import random
import time

import numpy as np
from e05_worker import canonical, compile_tree, grammar, size
from dnl.dsl import INPUTS

TOKENS = [*map(str,range(8)),"x0","x1","x2","rotl1","add","sub","xor","call"]
CTX = [None]+[(op,j) for op,n in zip(TOKENS[11:],(1,2,2,2,3)) for j in range(n)]


def productions(t,ctx=None):
    yield 16*CTX.index(ctx)+TOKENS.index(t[0])
    for j,c in enumerate(t[1:]):
        yield from productions(c,(t[0],j))


def rewrite(t,body):
    if body and size(t)==6:
        p,args = canonical(t)
        if p==body:
            return ("call",*args)
    return (t[0],*(rewrite(c,body) for c in t[1:]))


def language(lib):
    entries = grammar(lib)
    leaves = [e[-1] for e in entries if e[0]==1]
    extra = [("call",*args) for args in itertools.product(leaves,repeat=3)]
    it = iter(extra+[("rotl1",t) for t in extra])
    trees = [e[-1] if e[-1] else next(it) for e in entries]
    tokens = [list(productions(t)) for t in trees]
    costs = np.array(list(map(len,tokens)))
    assert all(k==e[0] for k,e in zip(costs,entries))
    return entries,trees,costs,np.array(sum_flat(tokens)),np.r_[0,np.cumsum(costs)[:-1]]


def sum_flat(rows):
    return list(itertools.chain.from_iterable(rows))


def encode(xs,ys):
    prefix = np.eye(8)[np.array(xs)].reshape(1,3,24)
    y = np.eye(8)[ys]
    return np.concatenate([np.broadcast_to(prefix,(len(y),3,24)),y],axis=2)


class Network:
    def __init__(self,seed,vocab):
        self.rng = np.random.default_rng(seed)
        self.vocab = vocab
        self.weights = []
        for n,m in [(32,64),(128+len(CTX),64),(64,16)]:
            self.weights.extend([self.rng.normal(0,math.sqrt(2/n),(n,m)),np.zeros(m)])

    def forward(self,x):
        w,b,u,c,v,d = self.weights
        z = np.maximum(0,x@w+b)
        pooled = np.concatenate([z.mean(1),z.max(1)],axis=1)
        a = np.concatenate([np.repeat(pooled,len(CTX),axis=0),np.tile(np.eye(len(CTX)),(len(x),1))],axis=1)
        h = np.maximum(0,a@u+c)
        logits = h@v+d
        logits[:,self.vocab:] = -np.inf
        p = np.exp(logits-logits.max(axis=1,keepdims=True))
        p /= p.sum(axis=1,keepdims=True)
        return p.reshape(len(x),len(CTX),16),(z,a,h)

    def gradient(self,x,y):
        p,(z,a,h) = self.forward(x)
        w,b,u,c,v,d = self.weights
        delta = ((p*y.sum(axis=2,keepdims=True)-y)/y.sum()).reshape(-1,16)
        dh = (delta@v.T)*(h>0)
        dp = (dh@u.T)[:,:128].reshape(len(x),len(CTX),128).sum(axis=1)
        top = z==z.max(axis=1,keepdims=True)
        dz = (dp[:,None,:64]/3+dp[:,None,64:]*top/top.sum(1,keepdims=True))*(z>0)
        return [x.reshape(-1,32).T@dz.reshape(-1,64),dz.sum(axis=(0,1)),
                a.T@dh,dh.sum(axis=0),h.T@delta,delta.sum(axis=0)]

    def fit(self,x,y):
        m = [np.zeros_like(w) for w in self.weights]
        v = [np.zeros_like(w) for w in self.weights]
        step = 0
        for _ in range(30):
            for ids in self.rng.permutation(len(x)).reshape(-1,48):
                step += 1
                for w,g,a,b in zip(self.weights,self.gradient(x[ids],y[ids]),m,v):
                    a *= .9
                    a += .1*g
                    b *= .999
                    b += .001*g*g
                    w -= .003*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)


def fit(mode,seed,lib,teachers,entries,xs):
    if mode=="size":
        return None,None
    primitive = [e for e in entries if not e[2]]
    ids = teachers+random.Random(seed+12000).choices(range(len(primitive)),k=216)
    body = canonical_tuple(lib[0]) if lib else None
    targets = [list(productions(rewrite(primitive[j][-1],body))) for j in ids]
    labels = np.zeros((len(ids),len(CTX)*16))
    for row,t in zip(labels,targets):
        np.add.at(row,t,1)
    labels = labels.reshape(len(ids),len(CTX),16)
    ys = [[primitive[j][3](x) for x in xs] for j in ids]
    vocab = 15+len(lib)
    if mode in ("global","context"):
        counts = labels.sum(axis=0)+1
        if mode=="global":
            counts = np.tile(labels.sum(axis=(0,1))+1,(len(CTX),1))
        counts[:,vocab:] = 0
        model = counts/counts.sum(axis=1,keepdims=True)
    else:
        if mode=="shuffled":
            perm = list(range(len(ids)))
            random.Random(seed+13000).shuffle(perm)
            labels = labels[perm]
        model = Network(seed,vocab)
        model.fit(encode(xs,ys),labels)
    return model,dict(ids=ids,targets=targets,ys=ys,visits=sum(primitive[j][1] for j in ids)*3)


def canonical_tuple(t):
    return (t[0],*(canonical_tuple(c) for c in t[1:]))


def probabilities(model,xs,ys):
    if isinstance(model,Network):
        return model.forward(encode(xs,np.array(ys).T))[0]
    return np.repeat(model[None,:,:],3,axis=0)


def ranking(probs,costs,tokens,starts,lo):
    surprise = -np.log(np.maximum(probs.ravel(),1e-300))
    score = .65*costs+np.add.reduceat(surprise[tokens],starts)/costs
    order = np.arange(len(costs))
    movable = order[lo:][(order[lo:]+1)%10!=0]
    order[movable] = movable[np.argsort(score[movable],kind="stable")]
    return order.tolist()
