"""General semantic operation identification cost certificates.
Exact rational TV and chi-square upper (KL<=chi²), adaptive testing lower.
No assumed empirical uncertainty; caller supplies actual admissible experiment laws/costs.
"""
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from bound_frontier import layout,row,frontier,TV

def chi2(P,Q):
    """Exact upper on KL(P||Q), None if support not covered."""
    A=tuple(map(F,P));B=tuple(map(F,Q));assert len(A)==len(B)and all(x>=0 for x in (*A,*B))and sum(A)==sum(B)==1
    if any(p and not q for p,q in zip(A,B)):return None
    return sum(((p-q)**2/q for p,q in zip(A,B)if q),F(0))
def vector_tv(P,Q):
    assert len(P)==len(Q)and all(x>=0 for x in (*P,*Q))and sum(P)==sum(Q)==1
    return sum((abs(p-q)for p,q in zip(P,Q)),F(0))/2

def latent_mixture_bound(weights,channels0,channels1):
    """Same actual latent selector distribution; actual proper full witness channel
    rows (finite complete observations). Joint latent+witness gives upper on observed law."""
    W=tuple(map(F,weights));assert len(W)==len(channels0)==len(channels1)and sum(W)==1 and min(W)>=0
    assert channels0 and all(len(r)==len(channels0[0])for r in (*channels0,*channels1))
    tv=F(0);c=F(0);finite=True
    for w,p,q in zip(W,channels0,channels1):
        if not w:continue
        tv+=w*vector_tv(p,q);z=chi2(p,q)
        if z is None:finite=False
        else:c+=w*z
    P=tuple(sum(w*a for w,a in zip(W,v))for v in zip(*channels0));Q=tuple(sum(w*a for w,a in zip(W,v))for v in zip(*channels1))
    R=chi2(P,Q);v=vector_tv(P,Q);assert v<=tv
    if finite and R is not None:assert R<=c
    return dict(latent_tv_upper=tv,latent_kl_upper_chi2=c if finite else None,
                observable_tv=v,observable_kl_upper_chi2=R)

def dag_visits(D,outputs,t0=F(0),t1=F(1),entry_cap=None):
    """Two legal endpoint/interpolated models same sampled-node topology and raw emitters.
    Exact parent tuple visit mass under P, one draw per actual node, including repeated
    refs. Ancestor pruning only for consumer's emitted variables. Bound applies to ANY
    shared proper terminal raw emitter, finite or infinite, via data processing."""
    t0=F(t0);t1=F(t1);assert 0<=t0<=1 and 0<=t1<=1
    P={():F(1)};T=F(0);K=F(0);finite=True;visits=[];work=0;peak=1
    for i,A,B in layout(D,set(outputs)):
        n=D.N[i];G=defaultdict(F)
        for u,w in P.items():
            z=dict(zip(A,u));G[tuple(z[p]for p in n.parents)]+=w
        tv=F(0);c=F(0);fin=True
        # Parent repeated refs retained literally but same assigned state values.
        R={}
        for k,w in G.items():
            z=dict(zip(n.parents,k));a=row(D,i,z,t0);b=row(D,i,z,t1);R[k]=a
            tv+=w*vector_tv(a,b);d=chi2(a,b)
            if d is None:fin=False
            else:c+=w*d
        T+=tv;K+=c;finite&=fin
        Z=defaultdict(F)
        for u,w in P.items():
            z=dict(zip(A,u));k=tuple(z[p]for p in n.parents)
            for j,p in enumerate(R[k]):
                if p:
                    z[i]=j;Z[tuple(z[x]for x in B)]+=w*p;work+=1
                    if entry_cap is not None and len(Z)>entry_cap:return dict(status='unresolved frontier cap',nodes=len(visits),peak=peak)
        assert sum(Z.values())==1;P=dict(Z);peak=max(peak,len(P))
        visits.append(dict(node=i,parents=n.parents,visited_rows=len(G),visit_mass=G,tv=tv,kl_upper_chi2=c if fin else None))
    return dict(status='complete',latent_tv_upper=min(F(1),T),latent_kl_upper_chi2=K if finite else None,
                visits=visits,peak=peak,transition_terms=work,output_distribution=P)

def observed_partition(P,emitters):
    """Actual observed finite disjoint exhaustive outcome channels (per output).
    If merely a projection of richer raw output, these are bounds for that projection
    only, NOT upper bounds on full raw distinguishability."""
    E=tuple(emitters);Z=defaultdict(F)
    for s,w in P.items():
        assert len(s)==len(E)
        rows=[E[i][x]for i,x in enumerate(s)]
        assert all(sum(r)==1 and min(r)>=0 for r in rows)
        for y in product(*(range(len(r))for r in rows)):
            p=w
            for r,j in zip(rows,y):p*=r[j]
            if p:Z[y]+=p
    assert sum(Z.values())==1;return dict(Z)

def compare_observed(P,Q):
    K=sorted(set(P)|set(Q));a=[P.get(k,F(0))for k in K];b=[Q.get(k,F(0))for k in K]
    return vector_tv(a,b),chi2(a,b)

def cost_lower(actions,error):
    """Adaptive pairwise identification under fixed conditional experiment law
    (or uniform per-history upper). Each action=(positive full cost, TV upper,
    finite KL upper or None). Both hypotheses error<=error, a.s. stopping.
    Expected cost bound under P via transcript chain, Pinsker rational.
    No arbitrary prior. None means no finite positive bound from that metric."""
    e=F(error);assert 0<=e<F(1,2);A=tuple((F(c),F(v),None if d is None else F(d))for c,v,d in actions);assert A
    assert all(c>0 and 0<=v<=1 and(d is None or d>=0)for c,v,d in A)
    gap=1-2*e;rt=max(F(v)/c for c,v,d in A)
    if not rt:return dict(status='indistinguishable under all allowed actions',tv_rate=rt)
    bt=gap/rt
    finite=all(d is not None for c,v,d in A);rk=max((F(d)/c for c,v,d in A),default=F(0))if finite else None
    if finite and rk==0:return dict(status='indistinguishable under all allowed actions',tv_rate=rt,kl_rate=rk)
    bk=2*gap*gap/rk if rk is not None else None
    return dict(status='necessary expected cost',tv_rate=rt,kl_rate=rk,
                tv_cost_lower=bt,kl_cost_lower=bk,total_lower=max(bt,bk)if bk is not None else bt)

def selftest():
    # Rare supported row, same proper finite terminal witness laws.
    R=latent_mixture_bound((F(999,1000),F(1,1000)),((F(1,2),F(1,2)),(F(51,100),F(49,100))),
        ((F(1,2),F(1,2)),(F(1,2),F(1,2))))
    assert R['latent_tv_upper']==F(1,100000)
    B=cost_lower([(F(1),R['latent_tv_upper'],R['latent_kl_upper_chi2'])],F(1,10));assert B['tv_cost_lower']==80000
    # Shared diamond latent DAG, tied stochastic op endpoints.
    from bound_dag import DAG,Node
    from semantic_algebra import Operator
    O=(Operator(b'f',(0,),0),Operator(b'g',(0,0),0));L={(0,b'x'):(F(1,3),F(2,3))}
    T0={(0,(i,)):(F(2,3),F(1,3))if not i else(F(1,3),F(2,3))for i in range(2)}
    T1={(0,(i,)):(F(3,5),F(2,5))if not i else(F(2,5),F(3,5))for i in range(2)}
    for I in product(range(2),repeat=2):
        T0[1,I]=T1[1,I]=(F(3,4),F(1,4))if I[0]==I[1]else(F(1,4),F(3,4))
    N=(Node(0,(),b'x',True),Node(0,(0,),0),Node(0,(0,),0),Node(0,(1,2),1),Node(0,(0,),0))
    D=DAG((2,),O,N,L,T0,tables1=T1);A=dag_visits(D,{3});P,_,_=frontier(D,{3},t=F(0));Q,_,_=frontier(D,{3},t=F(1))
    assert A['output_distribution']==P and len(A['visits'])==4
    C=(((F(3,4),F(1,4)),(F(1,4),F(3,4))),)
    v,c=compare_observed(observed_partition(P,C),observed_partition(Q,C))
    assert v<=A['latent_tv_upper']
    # KL <= accumulated row chi², not generally observable chi² <= that sum.
    import math
    PP=observed_partition(P,C);QQ=observed_partition(Q,C)
    kl=sum(float(x)*math.log(float(x/QQ[k]))for k,x in PP.items()if x)
    assert kl<=float(A['latent_kl_upper_chi2'])+1e-12
    # Exact duplicate parent visit support only diagonal, not independent square.
    O2=(Operator(b'h',(0,0),0),);T={(0,I):(F(1,2),F(1,2))for I in product(range(2),repeat=2)}
    H=DAG((2,),O2,(Node(0,(),b'x',True),Node(0,(0,0),0)),L,T)
    Z=dag_visits(H,{1});assert set(Z['visits'][1]['visit_mass'])=={(0,0),(1,1)}
    return dict(rare_row_tv_lower=str(B['tv_cost_lower']),rare_row_chi2_lower=str(B['kl_cost_lower']),
                actual_output_tv=str(v),latent_tv_upper=str(A['latent_tv_upper']),nodes=4,
                repeated_visit_correlated=True)
if __name__=='__main__':print(selftest())
