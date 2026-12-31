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
t=perf_counter();kernels,structural=S.positive_kernels(models);analysis_seconds=perf_counter()-t
t=perf_counter();wires=[]
for m in models:
    V,_=P0.representation_plans(m,H,H)
    a,v=min(V,key=lambda x:(x[0]['model_bytes'],x[0]['state_bytes'],x[0]['core_ops_upper'],x[0]['representation'],x[0]['backend']))
    wires.append(len(W.pack(v))*8)
price_seconds=perf_counter()-t
assert [x//8 for x in wires]==[93,93,110,93,93,102,97] # prior actual prices, recomputed
t=perf_counter();r=S.score_shared(kernels,tape,wires,return_probabilities=True,share_reads=True);joint_seconds=perf_counter()-t
assert r['status']=='certified' and r['winner']==3
# independent query law on same tape and code, using per-candidate
# compiled exact raw-history recurrence (prior source graph equality
# established by earlier integer pipeline controls).
t=perf_counter();P=[R.History(x,H) for x in kernels]
for i,(k,y,q,z) in enumerate(tape):
    for l,o in enumerate(P):
        o.step(k,y);assert o.law(q)[z]==r['probabilities'][l][i];ct['joint_candidate_exact_probabilities']+=1
hist_seconds=perf_counter()-t;hist_bytes=sum(len(o.snapshot()) for o in P)
K,off,S0=S.stack(kernels);Z,J,P=C.compile_lattice(K);assert Z.n==rank_kernel(K)
compare_kernel(K,Z,P['scales'],2*K.r+3)
ct['joint_minimal_rank_check']=Z.n
# Actual alternative exact range computed ONLY for this saved design
# comparison; report full extra work and no speed assertion.
G=D.WidthProof(Z);lo=G.coarse(H);x,rm=G.exact(H)
assert all(a<=c<=d<=b for (a,b),(c,d) in zip(lo,x))
batch=dict(stack=r['stack'],plan=r['plan'],scratch=r['deployed_scratch'],winner=r['winner'],score_records=r['score_records'],structural_recurrence=structural,read_forests=r['read_forests'],
           model_wire_bits=wires,analysis_seconds=analysis_seconds,per_candidate_price_seconds=price_seconds,
           joint_eval_seconds=joint_seconds,joint_full_seconds=analysis_seconds+price_seconds+joint_seconds,
           independent_history_seconds=hist_seconds,independent_history_state_bytes=hist_bytes,
           lattice_rank=J['rank'],lattice_compile=J,exact_range=rm|dict(coarse_payload_bits=D.payload_bits(Z,lo),exact_payload_bits=D.payload_bits(Z,x)),
           normalization_count_proxy=r['normalization_count_proxy'],score_integer_bits=r['score_integer_bits'],
           direct_row_core_counterfactual=r['deployed_scratch']['integer_core_ops']+sum(f['uses']*(f['star_core_ops']-f['tree_core_ops']) for f in r['read_forests']))
print(json.dumps(fmt(dict(controls=dict(ct),batch=batch,total_seconds=perf_counter()-t0))),flush=True)
