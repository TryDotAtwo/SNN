"""Independent exact finite controls. No raw corpus."""
from shared_rat_graph import *
from shared_rat_opt import Objective,optimize,select,variation
from random import Random
from math import comb
from collections import Counter
import json,time

def direct_rat(r,x):
    # Literal sums, not sparse Horner.
    y=sum(c*x**k for k,c in r.p)
    for p,m in r.d:y/=sum(c*x**k for k,c in p)**m
    return F(y)
def literal(g,x):
    Z=F(0);V=tuple(g.dom)
    for a in product(*(g.dom[v]for v in V)):
        b=dict(zip(V,a));w=F(1)
        for f in g.factors:w*=direct_rat(f.values[tuple(b[v]for v in f.scope)],x)
        Z+=w
    return Z
def literal_elasticity(g,x):
    V=tuple(g.dom);Z=N=F(0)
    def mean(p):
        q=sum(c*x**k for k,c in p)
        return sum(k*c*x**k for k,c in p)/q
    for a in product(*(g.dom[v]for v in V)):
        b=dict(zip(V,a));w=F(1);e=F(0)
        for f in g.factors:
            r=f.values[tuple(b[v]for v in f.scope)]
            if not r.p:w=F(0);break
            w*=direct_rat(r,x);e+=mean(r.p)-sum(m*mean(p)for p,m in r.d)
        Z+=w;N+=w*e
    return None if not Z else N/Z
def brute_score(queries,x,bits):
    z=F(2)**(-bits)
    for g,w in queries:z*=literal(g,x)**w
    return z
def random_graph(R,domains,n=5):
    V=list(domains);F0=[]
    for _ in range(n):
        S=tuple(R.sample(V,R.randrange(0,min(3,len(V))+1)))
        B={}
        # A row conditional on all variables except last; selected local
        # outcome indexes. If scalar, generic positive monomial.
        if not S:
            B[()]=Rat.mono(F(R.randrange(1,5),R.randrange(1,5)),R.randrange(-2,3))
        else:
            r=S[-1]
            for a in product(*(domains[v]for v in S[:-1])):
                W=[(F(R.randrange(0,5),R.randrange(1,5)),R.randrange(-2,3))for y in domains[r]]
                if not any(c for c,k in W):W[0]=(F(1),0)
                for i,y in enumerate(domains[r]):B[a+(y,)]=row(W,(i,))
        F0.append(Factor(S,B))
    return F0
def graph_controls():
    R=Random(337);S=Counter();X=[F(1,4),F(2,3),F(1),F(3,2),F(4)]
    for _ in range(70):
        D={v:tuple(range(R.randrange(2,4)))for v in range(R.randrange(1,5))}
        W=random_graph(R,D,R.randrange(1,6));G=Graph(D,W)
        E=dict(D);v=R.choice(list(E));E[v]=(R.choice(E[v]),);H=Graph(E,W)
        A=Rational();r=G.symbolic(A)[0];s=H.symbolic(A)[0]
        for g in (G,H):
            I=path_elasticity(g,X[0],X[-1])[0]
            for x in X:
                u=literal_elasticity(g,x)
                assert (u is None and I is None)or(I is not None and I[0]<=u<=I[1])
                S['path_elasticity_enclosures']+=1
        for x in X:
            d=literal(G,x);a=literal(H,x)
            assert G.numeric(x)[0]==direct_rat(r,x)==d
            assert H.numeric(x)[0]==a==direct_rat(s,x)
            if d:
                assert 0<=a/d<=1
            S['latent_graph_scores']+=2
        if r.p:
            Q=[(H,1),(G,-1)]
            if s.p:Q.append((H,1));Q.append((G,-1))
            C=[(i,x,R.randrange(0,4))for i,x in enumerate(X)]
            z,w,L=select(Q,C,None,None)
            a,b,M=select(Q,C,force='scalar')
            expected=max(brute_score(Q,x,b)for k,x,b in C)
            c,d,K=select(Q,C,analysis_budget=None,force='bounds')
            assert z.fraction()==a.fraction()==c.fraction()==expected
            S['partition_grid_optima']+=1
            S['uncompiled_interval_grid_optima']+=1
        # Selected outcome groups may have zeros, summed group law exact.
        V=[(F(R.randrange(0,5),R.randrange(1,5)),R.randrange(-4,5))for _ in range(7)]
        if not any(c for c,k in V):V[0]=(F(1),0)
        r1=row(V,range(0,7,2));r2=row(V,range(1,7,2));a=Rational()
        assert a.add(r1,r2)==RONE
        for x in X:assert direct_rat(r1,x)+direct_rat(r2,x)==1
        S['normalized_group_rows']+=1
    return dict(S)
def lcm_controls():
    R=Rational();D=poly(((0,1),(1,1)));u=Rat(ONE,((D,3),));v=Rat(ONE,((D,4),))
    z=R.add(u,v);assert dict(z.d)[D]==4
    assert direct_rat(z,F(7,3))==direct_rat(u,F(7,3))+direct_rat(v,F(7,3))
    # Sharp support degree obstruction: only one selected normalized
    # context/path; variable K, pairwise distinct normalizer linear roots.
    K=13
    A=Factor(('h',),{(i,):Rat.constant(F(1,K))for i in range(1,K+1)})
    B=Factor(('h',),{(i,):row(((1,0),(i,1)),(0,))for i in range(1,K+1)})
    g=Graph({'h':tuple(range(1,K+1))},(A,B));r=g.symbolic()[0]
    assert len(r.d)==K and all(m==1 for p,m in r.d)
    # Nonzero numerator at each distinct pole of the denominator.
    for j in range(1,K+1):assert sum(c*F(-1,j)**i for i,c in r.p)!=0
    for x in (F(1,7),F(1),F(4,3)):assert direct_rat(r,x)==sum(F(1,K)/(1+j*x)for j in range(1,K+1))
    C=[(i,F(2)**i,0)for i in range(-32,33)]
    z,w,L=select([(g,1)],C,compile_budget=0)
    assert w[1]==C[0][1] and z.fraction()==literal(g,C[0][1])
    assert L['method']=='interval_replay'and L['replay']['path_monotone']==1 and L['replay']['numeric']['distinct_replays']==1
    return {'lcm_not_product':True,'one_use_degree_obstruction':K,
            'monotone_uncompiled_grid':len(C),'monotone_uncompiled_replays':L['replay']['numeric']['distinct_replays'],
            'uncompiled_ledger':L}
def event_rat(D,H):
    # Evidence of Binomial(D,p=x/(1+x)) count in H, exact positive law.
    V=poly((k,comb(D,k))for k in H);return Rat(V,((poly(((0,1),(1,1))),D),))
def objectives_controls():
    R=Random(431);S=Counter()
    X=[(i,F(2)**i,0)for i in range(-19,20)]
    # One-root maximum and valley. Repeated corpus power changes no degree.
    peak=Objective([(event_rat(2,(1,)),1)])
    a=Arithmetic();D=peak.derivative(a)
    assert D==poly(((0,1),(1,-1)))and variation(D,F(1,100),F(100),a)==(1,1,-1)
    z,w,L=optimize(peak,X,None)
    assert w[1]==1 and z.fraction()==F(1,2) and L['descartes_peak']==1 and L['evaluated']<len(X)
    S['peak_evaluated']=L['evaluated']
    valley=Objective([(event_rat(2,(0,2)),1)])
    z,w,L=optimize(valley,X,None)
    assert w[1]in(X[0][1],X[-1][1]) and L['descartes_valley']==1 and L['evaluated']==2
    S['valley_evaluated']=L['evaluated']
    q=Objective([(event_rat(2,(1,)),1000003)])
    assert q.log['derivative_degree_bound']==peak.log['derivative_degree_bound']==1
    assert len(q.derivative(Arithmetic()))==len(D)
    S['large_repeated_power_degree']=q.log['derivative_degree_bound']
    # Multimodal event count support and changing code costs/feasible grid.
    Y=[(j,F(j,5),0)for j in range(1,31)]
    multiroot=Objective([(event_rat(9,(1,7)),1)])
    z,w,L=optimize(multiroot,Y,None)
    assert z.fraction()==max(direct_rat(event_rat(9,(1,7)),x)for k,x,b in Y)
    assert L.get('split_intervals',0)>0
    S['multiroot_split']=L['split_intervals']
    for _ in range(100):
        H=[];rows=[]
        for j in range(R.randrange(1,5)):
            n=R.randrange(1,9);h=R.sample(list(range(n+1)),R.randrange(1,n+2));r=event_rat(n,h)
            w=R.randrange(1,4)
            rows.append((r,w));H.append((r,w))
            # In some cases a conditional partition quotient of overlapping
            # evidence events would cancel a common factor.
            if R.randrange(3)==0:
                H.append((r,-1));rows.append((r,-1))
        C=[(i,F(i,7),R.randrange(0,4))for i in range(1,R.randrange(5,23))]
        D=Objective(rows)
        z,w,L=optimize(D,C,None)
        def expected(x,b):
            z=F(2)**(-b)
            for r,w in H:z*=direct_rat(r,x)**w
            return z
        assert z.fraction()==max(expected(x,b)for k,x,b in C)
        zz,ww,repr0=optimize(Objective(rows),C,0)
        assert zz==z
        S['variable_price_grid_optima']+=1
        S['budget_fallback_optima']+=1
        S['monotone_certificates']+=L.get('elasticity_monotone',0)+L.get('descartes_monotone',0)
        S['one_root_certificates']+=L.get('descartes_peak',0)+L.get('descartes_valley',0)
    return dict(S)
def chain_graph(n,obs):
    # Hidden binary Markov program, varying prior/conditioned emitting outcome.
    # Same normalizer signature across permuted transition contexts.
    D={t:(0,1)for t in range(n)}
    A=[Factor((0,),{(j,):Rat.constant(F(1,2))for j in range(2)})]
    for t in range(1,n):
        B={}
        for i,j in product((0,1),repeat=2):B[i,j]=row(((1,0),(1,1)),(int(i==j),))
        A.append(Factor((t-1,t),B))
    for t,y in enumerate(obs):
        B={}
        for i in D[t]:
            W=((2,-1),(1,1))
            B[i,]=row(W,(int(i==y),))
        A.append(Factor((t,),B))
    return Graph(D,A)
def chain_control():
    n=10;g=chain_graph(n,[int((t*7)%11<5)for t in range(n)])
    X=[(i,F(2)**i,0 if i==0 else 3)for i in range(-16,17)]
    r=g.symbolic()[0]
    d1=poly(((0,1),(1,1)));d2=poly(((0,1),(2,F(1,2))))
    assert dict(r.d)=={d1:n-1,d2:n}
    for x in (F(1,3),F(1),F(2)):assert g.numeric(x)[0]==literal(g,x)==direct_rat(r,x)
    t=time.perf_counter();a,w,L=select([(g,1)],X);dt=time.perf_counter()-t
    t=time.perf_counter();b,v,M=select([(g,1)],X,force='scalar');dr=time.perf_counter()-t
    c,u,N=select([(g,1)],X,compile_budget=0)
    assert a==b==c and N['method']=='interval_replay'and N['compile_refused']
    return {'states':n,'grid':len(X),'same_normalizer_transition_exponent':n-1,
            'same_normalizer_emit_exponent':n,'selected':str(w[1]),'selection_method':L['method'],
            'symbolic_and_search':L,'scalar':M,'refusal':N,'cpu_seconds_compiled':dt,
            'cpu_seconds_scalar':dr,'scope':'single manufactured finite graph; no data/model/GPU'}
def run():return {'graph':graph_controls(),'denominator':lcm_controls(),'optimum':objectives_controls(),'chain':chain_control()}
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
