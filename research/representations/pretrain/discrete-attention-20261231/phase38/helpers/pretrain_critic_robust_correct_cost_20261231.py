"""Exact finite robust cost-to-correct-answer reference. Constructed controls only.

All probabilities and costs are rational. No raw corpus or fitted model.
Vertex enumeration is deliberately a small exact oracle, not a scalable LP.
"""
from fractions import Fraction as F
from itertools import combinations,product
from collections import defaultdict,Counter
import random

def law(p):
    p={x:F(v) for x,v in p.items() if v}
    assert p and min(p.values())>0 and sum(p.values(),F(0))==1
    return p

def lam(p,q):
    p,q=law(p),law(q)
    return min(q.get(x,F(0))/a for x,a in p.items())

def push(p,f):
    q=defaultdict(F)
    for x,v in p.items():q[f(x)]+=v
    return law(q)

def mass(p,A):
    return sum((p.get(x,F(0)) for x in A),F(0))

def mean(p,c):
    return sum((v*c.get(x,F(0)) for x,v in p.items()),F(0))

def trial_total(p,mu,A):
    a=mass(p,A)
    return F(mu)/a if a else None # None = infinite, if positive cost

def joint_trial(rows,A):
    # rows=(output, cost, probability), including random costs for one output
    assert sum((F(w) for _,_,w in rows),F(0))==1
    mu=sum((F(c)*w for _,c,w in rows),F(0))
    p=sum((F(w) for x,_,w in rows if x in A),F(0))
    assert mu>0
    return mu,mu/p if p else None

def efficiency(p,mp,q,mq):
    assert mp>0 and mq>0
    return lam(p,q)*mp/mq

def worst_verifier_ratio(p,q,ap,aq,lo,hi):
    """Exact finite cost box: common verifier c(x) in [lo(x),hi(x)]."""
    X=set(p)|set(q);p=law(p);q=law(q)
    assert ap>0 and aq>0
    l={x:F(lo.get(x,0)) for x in X};w={x:F(hi.get(x,0))-l[x] for x in X}
    assert min(l.values())>=0 and min(w.values())>=0
    A=F(ap)+mean(p,l);B=F(aq)+mean(q,l)
    # Include all q-positive p-null cost widths; other coordinates sorted
    # descending q/p. One prefix attains the fractional optimum.
    z={x:w[x]+l[x] for x in X if x not in p};v=l|z
    av=A;bv=B+sum((q.get(x,0)*w[x] for x in z),F(0))
    best=bv/av;bestc=v.copy()
    for x in sorted(p,key=lambda x:q.get(x,F(0))/p[x],reverse=True):
        av+=p[x]*w[x];bv+=q.get(x,F(0))*w[x];v[x]=hi.get(x,0)
        if bv/av>best:best=bv/av;bestc=v.copy()
    resid=B-best*A+sum((w[x]*max(F(0),q.get(x,0)-best*p.get(x,0)) for x in X),F(0))
    assert resid==0
    assert (aq+mean(q,bestc))/(ap+mean(p,bestc))==best
    return best,bestc

def solve(A,b):
    # square exact elimination
    R=[list(map(F,r))+[F(v)] for r,v in zip(A,b)];n=len(R)
    for k in range(n):
        j=next((j for j in range(k,n) if R[j][k]),None)
        if j is None:return None
        R[k],R[j]=R[j],R[k];v=R[k][k];R[k]=[x/v for x in R[k]]
        for j in range(n):
            if j==k:continue
            v=R[j][k]
            if v:R[j]=[a-v*b for a,b in zip(R[j],R[k])]
    return tuple(r[-1] for r in R)

def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))

def maxmin(M):
    """Rows=arms, columns=adversarial outcomes. Exact vertex oracle."""
    M=[list(map(F,r)) for r in M];n=len(M);m=len(M[0])
    assert n and m and all(len(r)==m for r in M)
    # u=(beta_0,...,beta_n-1,r); inequalities A u >= 0.
    A=[tuple(F(i==j) for j in range(n))+(F(0),) for i in range(n)]
    A += [tuple(M[i][j] for i in range(n))+(F(-1),) for j in range(m)]
    eq=(F(1),)*n+(F(0),);best=None
    for I in combinations(A,n):
        x=solve([eq,*I],[1]+[0]*n)
        if x is not None and all(dot(a,x)>=0 for a in A):
            if best is None or x[-1]>best[-1] or (x[-1]==best[-1] and x<best):best=x
    assert best is not None
    beta=best[:-1];v=best[-1]
    assert sum(beta,F(0))==1 and min(beta)>=0
    assert min(sum((beta[i]*M[i][j] for i in range(n)),F(0)) for j in range(m))==v
    return v,beta

def optimal_mixture(p,mp,Q,mu):
    p=law(p);Q=[law(q) for q in Q];mu=list(map(F,mu));mp=F(mp)
    assert len(Q)==len(mu) and mp>0 and min(mu)>0
    X=tuple(p);M=[[mp*q.get(x,F(0))/(c*p[x]) for x in X] for q,c in zip(Q,mu)]
    v,beta=maxmin(M)
    dv,gamma=maxmin([[-M[i][j] for i in range(len(Q))] for j in range(len(X))])
    assert v==-dv
    assert max(dot(row,gamma) for row in M)==v
    z=sum((b/c for b,c in zip(beta,mu)),F(0));alpha=tuple(b/(c*z) for b,c in zip(beta,mu))
    assert sum(alpha,F(0))==1
    q=defaultdict(F)
    for a,r in zip(alpha,Q):
        for x,y in r.items():q[x]+=a*y
    mq=dot(alpha,mu)
    assert mq==1/z and efficiency(p,mp,q,mq)==v
    return v,alpha,beta,gamma,law(q),mq

def ceil(x):return -((-x.numerator)//x.denominator)

def positive_round(p,D):
    K=sum(x>0 for x in p);assert 0<K<=D and sum(p,F(0))==1
    M=D-K+1;k=[ceil(M*x) if x else 0 for x in p]
    assert sum(k)<=D
    j=next(i for i,v in enumerate(k) if v);k[j]+=D-sum(k)
    q=[F(v,D) for v in k]
    assert all(y>=F(M,D)*x for x,y in zip(p,q))
    return q

def step(p,M):
    n=len(p);r=[sum((p[i]*M[i][j] for i in range(n)),F(0))for j in range(n)]
    z=sum(r,F(0));return z,[v/z for v in r] if z else None

def word_laws(init,T,H,D):
    p={};q={}
    for w in product(range(len(T)),repeat=H):
        a,b=list(init),list(init);x=y=F(1)
        for t,k in enumerate(w):
            u,a=step(a,T[k]);v,b=step(b,T[k]);x*=u;y*=v
            assert u and v
            if t+1<H:b=positive_round(b,D)
        p[w]=x;q[w]=y
    return law(p),law(q)

def uniform_parts(R,n):
    a=[R.randrange(1,8) for _ in range(n)];s=sum(a);return [F(x,s) for x in a]

def test():
    R=random.Random(20261231);C=Counter()
    # Min pointwise ratio is exact min over ALL success events. Trials
    # include random cost correlated with output; renewal expectation check
    # finite prefix + exact geometric tail, no simulation.
    for _ in range(72):
        n=R.randrange(2,6);X=tuple(range(n))
        p=law(dict(zip(X,uniform_parts(R,n))))
        raw=[R.randrange(0,8) for _ in X];raw[0]+=1
        q=law({i:F(v,sum(raw)) for i,v in enumerate(raw)})
        # Add random P-null Q outcome on half cases.
        if R.randrange(2):q=law({**{i:v*F(6,7)for i,v in q.items()},n:F(1,7)})
        mp=F(R.randrange(1,12),R.randrange(1,7));mq=F(R.randrange(1,12),R.randrange(1,7))
        K=tuple(set(p)|set(q));vals=[]
        for k in range(1,len(K)+1):
            for a in combinations(K,k):
                s=mass(p,a)
                if not s:continue
                t=mass(q,a);vals.append(t/s)
                old=trial_total(p,mp,a);new=trial_total(q,mq,a)
                assert (new is not None and new<=old)==(t/s>=mq/mp)
                # Any cost/outcome correlation; split each outcome into
                # deterministic two positive cost modes, expectation exact.
                rows=[]
                for i,v in p.items():
                    c=F(i+1,2);rows.extend([(i,c,v/3),(i,c+F(2,3),2*v/3)])
                u,total=joint_trial(rows,a);assert total==u/s
                f=1-s;N=4;assert sum((u*f**j for j in range(N)),F(0))+f**N*total==total
                C['events_and_correlated_renewal']+=1
        assert min(vals)==lam(p,q)
        f=lambda x:x%2
        pp,qq=push(p,f),push(q,f);assert lam(pp,qq)>=lam(p,q);C['semantic_projection']+=1
        # Cost box optimum exact against every corner.
        lo={i:F(R.randrange(0,4),3) for i in K}
        hi={i:lo[i]+F(R.randrange(0,5),2) for i in K}
        v,c=worst_verifier_ratio(p,q,mp,mq,lo,hi);z=[]
        for u in product((0,1),repeat=len(K)):
            d={i:(hi[i]if b else lo[i])for i,b in zip(K,u)}
            z.append((mq+mean(q,d))/(mp+mean(p,d)));C['verifier_box_corners']+=1
        assert v==max(z);C['verifier_boxes']+=1
    # Exact complementarity example and random primal/dual/cost mixture.
    p={0:F(1,2),1:F(1,2)}
    q=[{0:F(1)},{1:F(1)}];mu=[F(3,5),F(3,5)]
    assert all(efficiency(p,F(1),r,c)==0 for r,c in zip(q,mu))
    v,a,b,g,r,m=optimal_mixture(p,F(1),q,mu);assert v==F(5,3) and a==b==(F(1,2),F(1,2))and r==p
    C['complementary_arms']=1
    for _ in range(30):
        n=R.randrange(2,5);m=R.randrange(2,5);p=law(dict(enumerate(uniform_parts(R,n))))
        mu=[F(R.randrange(1,7),R.randrange(1,5)) for _ in range(m)]
        Q=[law(dict(enumerate(uniform_parts(R,n)))) for _ in range(m)]
        mp=F(R.randrange(1,7),R.randrange(1,5));v,a,b,g,r,mq=optimal_mixture(p,mp,Q,mu)
        assert v>=max(efficiency(p,mp,x,c) for x,c in zip(Q,mu))
        # Verify a finite rational grid of trial/cost choices never beats LP.
        for k in product(range(5),repeat=m):
            if sum(k)!=4:continue
            A=[F(t,4) for t in k];x=defaultdict(F)
            for t,q in zip(A,Q):
                for i,w in q.items():x[i]+=t*w
            assert efficiency(p,mp,x,dot(A,mu))<=v;C['mixture_grid']+=1
        C['exact_primal_dual']+=1
    # Joint finite-horizon domination transfers through a stopped-answer map.
    for _ in range(32):
        n=R.randrange(2,5);D=R.randrange(n,n+6);H=R.randrange(1,6)
        init=uniform_parts(R,n);r=[uniform_parts(R,2*n)for _ in range(n)]
        T=[[[r[i][k*n+j]for j in range(n)]for i in range(n)]for k in range(2)]
        p,q=word_laws(init,T,H,D);bound=F(D-n+1,D)**(H-1)
        assert all(q[w]>=bound*a for w,a in p.items());C['rounded_word_paths']+=len(p)
        f=lambda w:next((i+1 for i,x in enumerate(w) if x),H+1)
        a,b=push(p,f),push(q,f)
        assert lam(a,b)>=lam(p,q)>=bound
        # Certify same answer-event cost at cost ratio bound (not raw argmax).
        assert efficiency(a,F(1),b,bound)>=1;C['rounded_stopped_projection']+=1
    return dict(C)
if __name__=='__main__':print(test())
