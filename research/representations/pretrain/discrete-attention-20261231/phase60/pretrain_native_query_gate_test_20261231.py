"""Source-only QCG API control; no PrOnto files."""
from fractions import Fraction as F
from itertools import product
from time import perf_counter
import numpy as np,json
from raw_query_context import encode
from raw_query_context_copy import ContextFrame,Model as Global
import raw_query_gate as G
import raw_query_gate_train as T
t=perf_counter()
base=b'QCT1'+encode({97:3,256:2},1,((97,encode({98:2},1,((98,encode({97:2},0)),))), (98,encode({97:4},0))))
I=G.Index(base);assert I.n==4
M=G.Model(I,2,((1,1),(3,1),G.OFF,(1,2)));w=M.pack();assert G.Model.read(w).pack()==w
B=G.Model.global_model(I,2,(2,1));assert G.Model.read(B.pack()).pack()==B.pack()
A=G.Model.global_model(I,0,G.OFF);assert A.pack()==base
def brute(f,M):
    N=f.f.count_intervals(M.K);D=[F(1)]+[F(0)]*f.L
    for i,(d,s,l) in enumerate(f.rows[:-1]):
        a,b=M.rows[f.ids[i]]
        D[i+1]+=D[i]*F(l,d)*(F(a,a+b) if N else 1)
        if N:
            for j,k,n,_ in f.out[i]:
                if not M.K or k<=M.K:D[j]+=D[i]*F(b,a+b)*F((d-s)*n,d*N)
    d,s,_=f.rows[-1];return D[-1]*F(s,d)
n=0;upper=0;prefix=0;affine=0;frames=[]
for x,q in ((b'ababa',b'abab'),(b'aaaa',b'aa'),(b'',b'ab'),(b'ba',b''),(b'baab',b'ba')):
    f=G.GateFrame(I,x,q);frames.append(f)
    for X in (A,B,M,M.change(K=0)):
        assert F(*f.exact(X))==brute(f,X);n+=1
        p,l=f.next_law(X);assert sum(l,F(0))==1 and p*l[-1]==F(*f.exact(X))
        for c in (97,98,99):
            g=G.GateFrame(I,x,q+bytes([c]));p1,_=g.next_law(X);assert p*l[c]==p1;prefix+=1
    # Existing QCC exact law equality, no actual data replay.
    old=ContextFrame(x,q,I.root);assert F(*old.exact(Global(base,2,2,1)))==F(*f.exact(B));n+=1
    for S in ((0,),(1,2),tuple(range(I.n))):
        U=F(*f.upper(M,S))
        for row in ((1,0),(1,1),(1,3)):
            r=tuple(row if i in S else a for i,a in enumerate(M.rows));Z=M.change(rows=r)
            assert F(*f.exact(Z))<=U;upper+=1
    if x:
        fp,V,_=f.profile(M)
        # Per-position affinity independently from tied context edit.
        # Recompute exact forward with per-position gates in one frame.
        N=f.f.count_intervals(M.K)
        def at(gs):
            D=[F(1)]+[F(0)]*f.L
            for i,(d,s,l) in enumerate(f.rows[:-1]):
                a,b=gs[i];D[i+1]+=D[i]*F(a,a+b)*F(l,d)
                for j,k,n,_ in f.out[i]:
                    if not M.K or k<=M.K:D[j]+=D[i]*F(b,a+b)*F((d-s)*n,d*N)
            d,s,l=f.rows[-1];return D[-1]*F(s,d)
        gs=tuple(M.rows[u] for u in f.ids[:-1]);old=at(gs)
        from math import exp
        for i,(u,a,c,skip) in enumerate(V):
            for g in (0,1,2):
                r=(3-g,g);z=list(gs);z[i]=r;q=at(z)/old
                v=exp(skip)+(1-G.rate(r))*exp(a)+G.rate(r)*exp(c)
                assert abs(v-float(q))<=1e-9*max(1.,float(q));affine+=1
# Mapping tree branch genuinely roundtrip with enough declared rows.
T0=encode({97:1},0)
for _ in range(79):T0=encode({},1,((97,T0),))
I2=G.Index(b'QCT1'+T0);MS=G.Model(I2,1,(G.OFF,)*40+((1,1),)*40);w2=MS.pack();assert G.Model.read(w2).pack()==w2
# Actual mapping code exact minima compared, no raw corpus.
pool=tuple(sorted(set(MS.rows),key=lambda r:(G.gatewire(r),r)));mp=tuple(pool.index(r) for r in MS.rows)
sizes=[len(G.dense(mp,len(pool))),len(G.sparse(mp,I2.parents,False)),len(G.sparse(mp,I2.parents,True))];assert sizes[2]<sizes[0]
# Max-sum labeling equals exhaustive proxy objective with fixed pool.
R=(G.OFF,(1,1));U=np.asarray([[0.,4.],[9.,0.],[0.,30.],[0.,20.]])
def objective(xs,kind):
    if kind==0:return sum(U[i,x] for i,x in enumerate(xs))-8*len(G.put(xs[0]))-sum(8*(len(G.put(i))+len(G.put(x))) for i,x in enumerate(xs) if i and xs[I.parents[i]]!=x)
    return max(sum(U[i,x] for i,x in enumerate(xs))-8*len(G.put(d))-sum(8*(len(G.put(i))+len(G.put(x))) for i,x in enumerate(xs) if x!=d) for d in range(len(R)))
for no,method in enumerate((T.tree_label,T.global_label)):
    r,_=method(I,R,U);x=tuple(R.index(a) for a in r);assert objective(x,no)==max(objective(z,no) for z in product(range(len(R)),repeat=I.n))
P=T.Plan(I,frames,B,T.Budget(20))
rows=list(B.rows);rows[1]=G.OFF;Z=B.change(rows=rows);a,D=P.affected(Z);assert a==(1,)
assert all(f.exact(Z)==P.P[i] for i,f in enumerate(frames) if i not in D)
print(json.dumps(dict(scope='source-only constructed checkpoint compatibility and proper law control',exact_checks=n,upper_checks=upper,prefix_checks=prefix,single_position_FP_formula_checks=affine,
    tree_mapping_sizes=sizes,tree_proposal_DP_checks=2,affected_frames=len(D),seconds=perf_counter()-t)))

