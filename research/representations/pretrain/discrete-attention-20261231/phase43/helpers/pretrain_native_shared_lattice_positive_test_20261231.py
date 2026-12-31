"""Shared integer lattice correctness and same prior tied-candidate
control. No new natural data, no fitting performance claim."""
from fractions import Fraction as F
from itertools import product
from random import Random
from time import perf_counter
from collections import defaultdict
import json
import pretrain_native_shared_lattice_20261231 as C
import pretrain_native_shared_lattice_deploy_20261231 as D
import pretrain_native_shared_lattice_stack_20261231 as S
import pretrain_native_relative_kernel_20261231 as W
import pretrain_native_relative_packed_20261231 as P0
import pretrain_native_rational_relative_20261231 as A
import pretrain_native_rational_relative_deploy_20261231 as R

def fmt(x):
    if isinstance(x,F):return dict(numerator=x.numerator,denominator=x.denominator)
    if isinstance(x,dict):return {k:fmt(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [fmt(v) for v in x]
    return x
def rank(cols):
    E={}
    for v in cols:
        z=list(map(F,v))
        for i,b in sorted(E.items()):
            c=z[i]
            if c:z=[x-c*y for x,y in zip(z,b)]
        i=next((i for i,x in enumerate(z) if x),None)
        if i is not None:E[i]=tuple(x/z[i] for x in z)
    return len(E)
def rank_kernel(M):
    # independent scalar Hankel window span, not lattice metadata.
    r=M.r;cols=[]
    for k in range(M.K):
        V=[M.values(q,k,2*r) for q in range(M.Q)]
        for d in range(r):cols.append(tuple(V[q][d+j] for q in range(M.Q) for j in range(r)))
    return rank(cols)
def compare_kernel(M,Z,scales,T):
    for k in range(M.K):
        x=Z.dense(Z.U[k]);V=[M.values(q,k,T) for q in range(M.Q)]
        for d in range(T):
            for q,r in enumerate(Z.R):assert F(sum(w*x[i] for i,w in r))/scales[q]==V[q][d]
            x,_=Z.advance(x)
def kernel_of(M):
    T=A.Analysis(A.Realization(M.P,M.U,M.R,M.prior));return R.Kernel.from_analysis(T)
rng=Random(100913);ct=defaultdict(int);t0=perf_counter()
# SAME prior 7 independent tied source candidates / 96-step exogenous
# tape from pretrain_native_relative_batch_test_20261231.py, not new fit.
n=12;A0=3;B=W.Model(tuple(((i,1),) for i in range(n)),tuple(((i,1),) for i in range(n)),
                     tuple(tuple((j,1+(i==j)) for j in range(n)) for i in range(n)),tuple((1,1,1) for i in range(n)))
P1=list(B.P);P1[0]=((0,1),(1,1));U1=list(B.U);U1[0]=((0,2),)
R1=list(B.R);R1[3]=tuple((j,2 if j==7 else w) for j,w in R1[3])
U2=list(B.U);U2[0]=B.U[0]+((n,1),);R2=list(B.R);R2[3]=B.R[3]+((n,1),);pr=list(B.prior);pr[2]=(2,1,1)
models=(B,W.Model(tuple(P1),B.U,B.R,B.prior),W.Model(B.P,tuple(U1),B.R,B.prior),
        W.Model(B.P,B.U,tuple(R1),B.prior),W.Model(B.P+((),),B.U,B.R,B.prior),
        W.Model(B.P+(((n,1),),),tuple(U2),tuple(R2),B.prior),W.Model(B.P,B.U,B.R,tuple(pr)))
tape=tuple((j%n,j%3,(7*j+3)%n,(j*j+1)%3) for j in range(96));H=len(tape)
t=perf_counter();wires=[]
for m in models:
    V,_=P0.representation_plans(m,H,H)
    a,v=min(V,key=lambda x:(x[0]['model_bytes'],x[0]['state_bytes'],x[0]['core_ops_upper'],x[0]['representation'],x[0]['backend']))
    wires.append(len(W.pack(v))*8)
price_seconds=perf_counter()-t
assert [x//8 for x in wires]==[93,93,110,93,93,102,97]
t=perf_counter();r=S.score_positive_shared(models,tape,wires,return_probabilities=True);shared_seconds=perf_counter()-t
assert r['winner']==3
# Prior actual source reference same tape, independent history of each
# positive integer original graph, exact readout without functional merge.
t=perf_counter();B0=[P0.History(m,H) for m in models]
for i,(k,y,q,z) in enumerate(tape):
    for j,o in enumerate(B0):
        o.step(k,y);v=o.counts(q);assert F(v[z],sum(v))==r['probabilities'][j][i];ct['positive_shared_exact_probabilities']+=1
history_seconds=perf_counter()-t
# Strong unmerged positive representation and same out-sum quotient
# actual structural planning, not repeated full long replay.
X,off=S.stack_positive(models);V,meta=P0.representation_plans(X,H,H*len(models))
print(json.dumps(fmt(dict(controls=dict(ct),positive=dict(copy=r['copy'],plan=r['plan'],scratch=r['scratch'],read_forests=r['read_forests'],
       winner=r['winner'],price_seconds=price_seconds,shared_seconds=shared_seconds,full_seconds=price_seconds+shared_seconds,
       loop_seconds=r['loop_seconds'],independent_history_seconds=history_seconds,
       strong_positive_unmerged_plans=meta,score_records=r['score_records']),total_seconds=perf_counter()-t0))),flush=True)
