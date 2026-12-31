"""Exact temporal counts/hull/FIT controls, no data or CP."""
from fractions import Fraction as F
from random import Random
from itertools import product
from collections import Counter
from temporal_positions import *
from temporal_hull import Extrema
from temporal_opt import Candidate,Objective,optimize,sweep
import json,time

def brute_counts(rows,t,l,r):
    q,y,b=rows[t];v=[x for s,x in enumerate(rows[:t])if l<=t-s<=r and x[0]==q]
    return len(v),sum(x[1]==y for x in v)
def counts_controls():
    R=Random(1147);L=Counter()
    for _ in range(70):
        T=R.randrange(2,60);rows=[(R.randrange(4),R.randrange(6),F(1,6))for t in range(T)];tr=Trace(rows)
        B=[(R.randrange(1,15),R.randrange(0,24))for j in range(6)]
        A=RingCounters(B);I=PostingIndex(max(r for l,r in B));V=[tr.counts(l,r)for l,r in B]
        for t,(q,y,b) in enumerate(rows):
            H=I.multi_hist(q,B);S=A.multi_hist(q,B)
            for j,(l,r) in enumerate(B):
                n,c=brute_counts(rows,t,l,r)
                assert (V[j][0][t],V[j][1][t])==(n,c)==tr.row_rank(t,l,r)==A.scalar(q,y,l,r)==I.scalar(q,y,l,r)
                h={z:brute_counts(rows[:t]+[(q,z,b)],t,l,r)[1]for z in range(6)};h={z:k for z,k in h.items()if k}
                assert H[j]==S[j]==I.hist(q,l,r)==A.hist(q,l,r)==(n,h)
                L['exact_offline_online_interval_cells']+=1
            A.observe(q,y);I.observe(q,y)
        for x,z in zip(B,B[1:]):
            n,c=tr.delta_band(x,z);a,b=tr.counts(*x);p,q=tr.counts(*z)
            assert tuple(u-v for u,v in zip(p,a))==n and tuple(u-v for u,v in zip(q,b))==c;L['exact_tied_band_edits']+=1
        a,b=R.randrange(T),R.randrange(T);n,c=tr.delta_window(a,b);x,y=tr.window(a);u,v=tr.window(b)
        assert n==tuple(i-j for i,j in zip(u,x))and c==tuple(i-j for i,j in zip(v,y));L['exact_tied_window_edits']+=1
        for k in ('multi_shared','multi_independent','posting_copies','histogram_rank_queries'):L[k]+=I.log[k]
        F0=I.footprint();assert F0['posting_allocated']<=2*F0['posting_live']
    return dict(L)

def hull_controls():
    R=Random(223);L=Counter()
    for _ in range(55):
        T=R.randrange(5,70);rows=[(R.randrange(3),R.randrange(4),F(1,4))for t in range(T)];tr=Trace(rows);H=Extrema(tr)
        for t in range(T):
            near=R.randrange(1,5);lo=R.randrange(near,near+7);hi=lo+R.randrange(0,T+1)
            D=F(R.randrange(1,7),R.randrange(1,4));A=D*F(R.randrange(1,5),5);w=F(R.randrange(1,7),R.randrange(1,5))
            V=[]
            for W in range(lo,hi+1):
                n,c=tr.row_rank(t,near,W);V.append((A+w*c)/(D+w*n))
            z=H.bound(t,near,lo,hi,A,D,w,force='hull');v=H.bound(t,near,lo,hi,A,D,w,force='scan')
            assert z==v==(min(V),max(V));L['exact_sparse_hull_extrema']+=1
    # Dense q and wide rank ranges: auto must see cheaper sparse hull vs
    # enumerating target/age pairs; independently direct-check subset.
    T=1500;tr=Trace([(0,(t*7)%11%2,F(1,2))for t in range(T)]);H=Extrema(tr)
    rows=[]
    for t in range(T):
        i,j,k=tr.starts(t,1,1,T);rows.append((t,i,j,k,F(1,2),F(1),F(1)))
    direct=sum(j-i+1 for t,i,j,k,A,D,w in rows)
    z=time.perf_counter();V=H.batch(rows);sec=time.perf_counter()-z
    assert H.log['hull_rows']>0
    for t in range(0,T,137):
        r=rows[t];assert V[t]==H.scan(*r)
    L['auto_hull_rows']=H.log['hull_rows']
    return dict(L,wide_trace={'rows':T,'direct_rank_cells':direct,'ledger':dict(H.log),'seconds':sec,'scope':'manufactured wide interval, subset exact direct checks'})

def brute_score(traces,K,alpha,bits,fixed=None,ticket=None,anchor=None):
    S=F(2)**-bits
    for d,tr in enumerate(traces):
        G={}
        for t,(q,y,b) in enumerate(tr.rows):
            A=alpha*b;D=alpha
            for l,r,w in K:
                n,c=brute_counts(tr.rows,t,l,r);A+=w*c;D+=w*n
            p=A/D
            if anchor is not None:
                A=alpha*b;D=alpha
                for l,r,w in anchor:
                    n,c=brute_counts(tr.rows,t,l,r);A+=w*c;D+=w*n
                p/=A/D
            G[q]=G.get(q,F(1))*p
        for q,z in G.items():
            S*=(F(0)if fixed is None else fixed[d,q])+(F(1)if ticket is None else ticket[d,q])*z
    return S
def objective_controls():
    R=Random(551);L=Counter()
    for rep in range(70):
        tr=[Trace([(R.randrange(3),R.randrange(2),F(1,2))for _ in range(R.randrange(5,20))])for d in range(1+rep%2)]
        a=F(R.randrange(1,5),R.randrange(1,4));G=[(d,q)for d,t in enumerate(tr)for q in t.Q]
        fixed={g:F(R.randrange(1,5),7)for g in G}if rep%2 else None
        ticket={g:F(R.randrange(1,5),7)for g in G}if rep%2 else None
        anchor=((1,3,F(1)),)if rep%3==1 else None
        if rep<45:
            near=R.randrange(1,4);C=[Candidate(i,((near,W,F(1)),),R.randrange(0,5))for i,W in enumerate(sorted(set(R.randrange(near,25)for _ in range(11))))]
        else:
            C=[Candidate(i,tuple((R.randrange(1,9),R.randrange(0,14),F(R.randrange(0,5),2))for _ in range(2)),R.randrange(0,5))for i in range(11)]
        O=Objective(tr,a,fixed,ticket,anchor)
        z,l,u=O.bound(C)
        for c in C:
            V=O.factors(c.K,cache=False);assert all(x<=v<=y for x,v,y in zip(l,V,u));L['rectangle_factor_enclosures']+=len(V)
            assert O.score(c).fraction()==brute_score(tr,c.K,a,c.bits,fixed,ticket,anchor)
        T0=O.refined(C,l,u,force='hull')
        if T0 is not None:
            z0,l0,u0=T0
            for c in C:
                V=O.factors(c.K,cache=False);assert all(x<=v<=y for x,v,y in zip(l0,V,u0));L['tight_factor_enclosures']+=len(V)
            if z0<z:L['strictly_tighter_objectives']+=1
        direct=max(brute_score(tr,c.K,a,c.bits,fixed,ticket,anchor)for c in C)
        O=Objective(tr,a,fixed,ticket,anchor);v,c,z,M=optimize(O,C,force='hull')
        assert v.fraction()==z.fraction()==direct and M['complete'];L['exact_global_finite_optima']+=1
        O=Objective(tr,a,fixed,ticket,anchor);v,c,z,M=optimize(O,C,node_cap=0)
        assert v.fraction()<=direct<=z.fraction()
        L['honest_budget_cutoffs']+=1
        if rep<45:
            O=Objective(tr,a,fixed,ticket,anchor);z,c,M=sweep(O,C,force='sweep')
            assert z.fraction()==direct;L['exact_rank_jump_sweep_optima']+=1
    return dict(L)
def nonunimodal():
    # Search finite math counterexample only, no corpus. Need not assume
    # smooth likelihood or binary-search global W.
    for n in range(5,10):
        for x in product((0,1),repeat=n):
            tr=Trace([(0,y,F(1,2))for y in x])
            V=[brute_score([tr],((1,W,F(1)),),F(1),0)for W in range(n)]
            for j in range(1,n-1):
                if V[j]<V[j-1] and V[j]<V[j+1]:
                    return {'witness':list(x),'strict_valley_W':j,'exact_scores':[str(v)for v in V]}
    assert False
def run():return {'counts':counts_controls(),'hull':hull_controls(),'likelihood':objective_controls(),'nonunimodal':nonunimodal()}
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
