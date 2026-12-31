"""General exact kernel, physical packing, series and all-use controls."""
from fractions import Fraction as F
from random import Random
from collections import defaultdict
from time import perf_counter
import json,hashlib,sys
import pretrain_native_relative_kernel_20261231 as C
import pretrain_native_relative_packed_20261231 as P
import pretrain_native_relative_series_20261231 as S
import pretrain_native_relative_learn_20261231 as L

rng=Random(941073);ct=defaultdict(int);start=perf_counter()
def rand_model(n,K,Q,A):
    p=tuple(tuple((j,w) for j in range(n) if (w:=rng.randrange(3)) and rng.randrange(2)) for i in range(n))
    u=tuple(tuple((j,w) for j in range(n) if (w:=rng.randrange(3)) and rng.randrange(2)) for i in range(K))
    r=tuple(tuple((j,w) for j in range(n) if (w:=rng.randrange(3)) and rng.randrange(2)) for i in range(Q))
    return C.Model(p,u,r,tuple(tuple(rng.randrange(1,4) for i in range(A)) for q in range(Q)))
def event(M):
    return (None,None) if not rng.randrange(5) else (rng.randrange(M.K),rng.randrange(M.A))
def inspect(M,H):
    w=C.pack(M);assert C.unpack(w)==M
    M0,_=C.trim(M);G=C.Growth(M0);a=P.Packed(M0,H);b=P.History(M0,H);hist=[]
    Q,_=C.common_quotient((M0,));q=P.Packed(Q[0],H)
    for t in range(H):
        e=event(M0);hist.append(e)
        for z in (a,b,q):z.step(*e)
        k=rng.randrange(M.Q);v,_=C.explicit_counts(M,hist,k)
        assert a.counts(k)==b.counts(k)==q.counts(k)==v
        assert all(x>0 for x in v)
        if G.polynomial:
            vals=a.logical();assert all(sum(vals[i][0] for i in V)<=G.bounds(t+1)[g] for g,V in enumerate(G.groups))
        ct['exact_history_packed_quotient_checks']+=1
    a1=P.Packed.restore(M0,a.snapshot());b1=P.History.restore(M0,b.snapshot())
    assert all(a1.counts(k)==b1.counts(k)==a.counts(k) for k in range(M.Q));ct['state_roundtrips']+=2
    z=P.Packed(M0,0,grow=True)
    for e in [(None,None)]*3+hist:z.step(*e)
    for k in range(M.Q):assert z.counts(k)==a.counts(k)
    ct['shift_and_dynamic_width_checks']+=M.Q
    for k in range(M.K):
        for q0 in range(M.Q):
            for d in range(5):assert C.kernel(M,q0,k,d)==C.kernel(Q[0],q0,k,d)
    ct['all_model_wire_roundtrip']+=1
for j in range(14):
    M=rand_model(rng.randrange(1,6),3,3,3);inspect(M,10)
    W=C.exponential_witness(M)
    if W:
        q,k=W['query'],W['key'];a,l=W['progression_offset'],W['progression_period']
        for m in range(4):assert C.kernel(M,q,k,a+l*m)>=1<<m
        n=W['pair_trim_states'];max0=W['initial_record']
        for d in range(n,2*n+8):
            b=max(max0,C.kernel(M,q,k,d));assert b<=W['record_jump_bound']*max0;max0=b
        ct['exponential_witness_controls']+=1
# Independent coefficients of arbitrary delayed positive products;
# no chosen periods as masks, compare exact all-lag rational identity.
def coefficients(a,p,c,H):
    V=[0]*H
    if a<H:V[a]=c
    for l in p:
        for i in range(l,H):V[i]+=V[i-l]
    return V
for j in range(9):
    T=[]
    for k in range(rng.randrange(1,5)):
        T.append((rng.randrange(2),rng.randrange(2),rng.randrange(4),tuple(rng.randrange(1,5) for i in range(rng.randrange(0,5))),rng.randrange(1,4)))
    M,m=S.compile_series(T,2,2,((1,2),(2,1)));assert C.Growth(M).polynomial
    A,b=S.decompose(M);assert S.equal(T,A,2,2)['equal']
    assert S.read_series(S.series_wire(T,2,2,M.prior))==M
    for q in range(2):
        for k in range(2):
            v=[0]*24
            for q0,k0,a,p,c in T:
                if (q0,k0)==(q,k):v=[x+y for x,y in zip(v,coefficients(a,p,c,24))]
            for d,x in enumerate(v):assert C.kernel(M,q,k,d)==x;ct['independent_series_coefficients']+=1
    inspect(M,11);ct['all_lag_series_equalities']+=1
# Exact rational identity distinguish false equality beyond finite horizon.
assert not S.equal(((0,0,0,(),1),),((0,0,0,(7,),1),),1,1)['equal'];ct['nonidentical_series']=1
# Explicit observational positive aggregation across *different* operators,
# not equality of recurrent states by an accidental sample.
a=C.Model((((1,1),),((0,1),)),(((0,1),),((1,1),)),(((0,1),(1,1)),),((1,1),))
b=C.Model((((0,1),),((1,1),)),a.U,a.R,a.prior)
Q,m=C.common_quotient((a,b));assert m['after']==1 and Q[0]==Q[1]
for k in range(a.K):
    for d in range(20):assert C.kernel(a,0,k,d)==C.kernel(b,0,k,d)==C.kernel(Q[0],0,k,d)
ct['common_positive_quotient']=1
# Fixed arbitrary horizon 1024, independent of crossover. General
# polynomial product with several different periods and positive prior.
T=((0,0,0,(2,3,4),1),(0,1,1,(3,),2),(1,0,0,(),1),(1,1,2,(2,2),1))
M,m=S.compile_series(T,2,2,((1,1),(1,2)));H=1024;o,plan=P.plan(M,H,queries=H)
hist=[];laws=[];t=perf_counter()
for j in range(H):
    e=event(M);hist.append(e);o.step(*e);laws.append(o.counts(j%M.Q))
run=perf_counter()-t;direct=P.History(o.M,H);t=perf_counter()
for j,e in enumerate(hist):direct.step(*e);assert direct.counts(j%M.Q)==laws[j]
history_time=perf_counter()-t;ct['long_horizon_exact_queries']=H
# Strong same-law direct sparse recurrent reference (unpacked integers).
X={};ops=0;t=perf_counter()
for j,e in enumerate(hist):
    X,z=L.advance(o.M,X,*e);ops+=z;v,z=L.read(o.M,X,j%M.Q);ops+=z;assert v==laws[j]
sparse_time=perf_counter()-t
def deep(o,seen=None):
    if seen is None:seen=set()
    if id(o) in seen:return 0
    seen.add(id(o));n=sys.getsizeof(o)
    if isinstance(o,dict):return n+sum(deep(k,seen)+deep(v,seen) for k,v in o.items())
    if isinstance(o,(tuple,list,set,frozenset)):return n+sum(deep(x,seen) for x in o)
    if hasattr(o,'__dict__') and not isinstance(o,type):return n+deep(vars(o),seen)
    return n
long=dict(plan=plan,packed_or_selected=o.report(),history=direct.report(),deployed_wire=len(C.pack(o.M)),
          loop_cpu_seconds=run,history_matched_cpu_seconds=history_time,sparse_matched_cpu_seconds=sparse_time,sparse_core_ops=ops,
          retained_python_object_size_approx=dict(packed=deep(o),history=deep(direct),sparse=deep((o.M,X))),
          sparse_state_integer_bits=sum(x.bit_length() for v in X.values() for x in v),sparse_state_records=len(X)*o.M.A)
# Strong all-use tied candidate set on a sparse independent-component
# recording tape. No language quality inference; compare same exact score
# and actual wire. Include topology, feature, query and state birth edits.
n=12;A=3;B=C.Model(tuple(((i,1),) for i in range(n)),tuple(((i,1),) for i in range(n)),
                    tuple(tuple((j,1+(i==j)) for j in range(n)) for i in range(n)),tuple((1,1,1) for i in range(n)))
P1=list(B.P);P1[0]=((0,1),(1,1));U1=list(B.U);U1[0]=((0,2),)
R1=list(B.R);R1[3]=tuple((j,2 if j==7 else w) for j,w in R1[3])
U2=list(B.U);U2[0]=B.U[0]+((n,1),);R2=list(B.R);R2[3]=B.R[3]+((n,1),)
pr=list(B.prior);pr[2]=(2,1,1)
models=(B,C.Model(tuple(P1),B.U,B.R,B.prior),C.Model(B.P,tuple(U1),B.R,B.prior),
        C.Model(B.P,B.U,tuple(R1),B.prior),C.Model(B.P+((),),B.U,B.R,B.prior),
        C.Model(B.P+(((n,1),),),tuple(U2),tuple(R2),B.prior),C.Model(B.P,B.U,B.R,tuple(pr)))
tape=tuple((j%n,j%3,(7*j+3)%n,(j*j+1)%3) for j in range(96))
t=perf_counter();r=L.score_tape(models,tape,require_polynomial=True,return_probabilities=True)
base_time=perf_counter()-t
assert r['status']=='certified';directs=[];exact=[]
for i,M in enumerate(models):
    p,c=L.direct_tape(M,tape);directs.append(c);assert p==r['probabilities'][i]
    v=F(1,1<<(8*len(r['deployed'][i]['wire'])))
    for x in p:v*=x
    exact.append(v)
assert r['winner']==max(range(len(models)),key=lambda i:(exact[i],-i))
ct['all_use_sparse_candidates']=len(models);ct['all_use_exact_probability_checks']=len(models)*len(tape)
batch=dict(winner=r['winner'],quotient=r['quotient'],core_ops=r['reference_and_score_ops']+sum(x['core_ops'] for x in r['candidate_reports']),
           direct_ops=sum(directs),candidate_reports=r['candidate_reports'],source_model_wires=[len(C.pack(x)) for x in models],
           deployed_model_wires=[len(x['wire']) for x in r['deployed']],score_records=r['exact_score_records'],
           score_integer_bits=r['exact_score_integer_bits'],reference_peak_records=r['reference_peak_records'],seconds=base_time)
# Dense arbitrary candidate rows, no guarantee sparse delta benefit.
M=rand_model(5,3,3,3);N=rand_model(5,3,3,3);tape=tuple((*event(M),rng.randrange(3),rng.randrange(3)) for i in range(14))
r=L.score_tape((M,N),tape,return_probabilities=True)
for i,o0 in enumerate((M,N)):assert r['probabilities'][i]==L.direct_tape(o0,tape)[0]
ct['dense_all_use_controls']=2
# Exact complete edit neighborhood cardinality (no fit).
m=C.Model((((0,1),),),(((0,1),),),((),),((1,1),))
assert len(tuple(L.single_edits(m,2)))==3*2
ct['complete_one_cell_neighborhood']=1
print(json.dumps(dict(controls=dict(ct),long=long,batch=batch,dense_reports=r['candidate_reports'],total_seconds=perf_counter()-start)),flush=True)
