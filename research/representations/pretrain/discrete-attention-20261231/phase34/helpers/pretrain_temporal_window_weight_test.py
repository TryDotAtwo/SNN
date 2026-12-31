"""Independent finite exact tied temporal weight controls."""
from fractions import Fraction as F
from random import Random
from itertools import product
from collections import Counter
from temporal_positions import Trace
from temporal_opt import Objective,Candidate as Kernel
from temporal_weight import *
import json
def run():
    R=Random(1264);S=Counter()
    for rep in range(80):
        J=R.randrange(1,5);bands=[(R.randrange(1,8),R.randrange(0,12))for j in range(J)]
        tr=[Trace([(R.randrange(3),R.randrange(4),F(1,4))for _ in range(R.randrange(4,25))])]
        a=F(R.randrange(1,6),R.randrange(1,4));G=[(d,q)for d,t in enumerate(tr)for q in t.Q]
        fixed={g:F(R.randrange(1,5),7)for g in G}if rep%2 else None
        ticket={g:F(R.randrange(1,5),7)for g in G}if rep%2 else None
        anchor=tuple(F(R.randrange(0,5),2)for j in range(J))
        C=[Candidate(k,tuple(F(R.randrange(0,7),2)for j in range(J)),R.randrange(0,6))for k in range(12)]
        B=Bank(tr,bands,a,anchor,fixed,ticket)
        O=Objective(tr,a,fixed,ticket,anchor=tuple((l,r,w)for (l,r),w in zip(bands,anchor)))
        V=[]
        for c in C:
            z=B.score(c);p=O.score(Kernel(c.key,tuple((l,r,w)for (l,r),w in zip(bands,c.W)),c.bits))
            assert z==p;V.append(z);S['grouped_weight_scores']+=1
        v,k,u,L=optimize(B,C);assert v==u==max(V);S['exact_weight_optima']+=1
        v,k,u,L=optimize(B,C,node_cap=0);assert v<=max(V)<=u;S['weight_honest_cutoffs']+=1
        # Independent all-corners exact linear-fractional extrema with
        # arbitrary positive normalized slopes, zeros allowed.
        for _ in range(3):
            u=[F(R.randrange(0,9),R.randrange(1,7))for j in range(J)]
            v=[F(R.randrange(0,9),R.randrange(1,7))for j in range(J)]
            x=[sorted((F(R.randrange(0,9),3),F(R.randrange(0,9),3)))for j in range(J)]
            L0,H0=zip(*x);p,q=box_range(u,v,L0,H0);z=[factor(u,v,w)for w in product(*x)]
            assert p==min(z)and q==max(z);S['exact_weight_box_vertices']+=len(z)
    return dict(S)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
