"""Finite nonnegative rational relative kernel: observable
denominator differences, exact eventual periodic minimum, positive
common realization + polynomial-growth signed correction recurrence."""
from fractions import Fraction as F
from math import lcm,comb,ceil
from copy import deepcopy
from random_relative_dyadic import uv,zint,qwire,Refused
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def mv(A,x):return tuple(dot(r,x)for r in A)
def trim_poly(a):
    a=list(a)
    while a and not a[-1]:a.pop()
    return tuple(a)
def subpoly(a,b):
    return trim_poly(tuple((a[i]if i<len(a)else 0)-(b[i]if i<len(b)else 0)for i in range(max(len(a),len(b)))))
def mulpoly(a,b):
    if not a or not b:return ()
    c=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return trim_poly(c)
def divpoly(a,b):
    a=list(trim_poly(a));b=trim_poly(b)
    if not b:raise ZeroDivisionError()
    q=[F(0)]*max(0,len(a)-len(b)+1)
    while len(a)>=len(b):
        k=len(a)-len(b);x=a[-1]/b[-1];q[k]=x
        for i,y in enumerate(b):a[k+i]-=x*y
        a=list(trim_poly(a))
    return trim_poly(q),tuple(a)
def gcdpoly(a,b):
    a,b=trim_poly(a),trim_poly(b)
    while b:a,b=b,divpoly(a,b)[1]
    return tuple(x/a[-1]for x in a)if a else ()
def xpmod(n,p):
    a=(F(1),);x=divpoly((F(0),F(1)),p)[1]
    while n:
        if n&1:a=divpoly(mulpoly(a,x),p)[1]
        n>>=1
        if n:x=divpoly(mulpoly(x,x),p)[1]
    return a
def solve(A,b):
    n=len(A[0])if A else 0;M=[list(map(F,r))+[F(x)]for r,x in zip(A,b)];p=0;V=[]
    for j in range(n):
        k=next((k for k in range(p,len(M))if M[k][j]),None)
        if k is None:continue
        M[p],M[k]=M[k],M[p];q=M[p][j];M[p]=[x/q for x in M[p]]
        for k in range(len(M)):
            if k!=p and M[k][j]:
                q=M[k][j];M[k]=[x-q*y for x,y in zip(M[k],M[p])]
        V.append(j);p+=1
    if any(not any(r[:n])and r[n]for r in M):return None
    x=[F(0)]*n
    for i,j in enumerate(V):x[j]=M[i][n]
    return tuple(x)
def minimal(P,r,u):
    n=len(P);S=[];x=u
    for _ in range(2*n):
        S.append(dot(r,x));x=mv(P,x)
    if not any(S):return (F(1),),()
    for d in range(1,n+1):
        c=solve(tuple(tuple(S[i+j]for j in range(d))for i in range(n)),tuple(-S[i+d]for i in range(n)))
        if c is not None:return c+(F(1),),tuple(S[:d])
    raise RuntimeError("finite realization recurrence")
def cyclotomic(p):
    if any(x.denominator!=1 for x in p):return None
    if len(p)==1:return (0,1,0)
    r=len(p)-1;e=next(i for i,x in enumerate(p)if x);p=p[e:];L=1;m=0
    if len(p)==1:return e,1,0
    for d in range(1,2*r*r+1):
        j=0
        while len(p)>1:
            a=gcdpoly(p,subpoly(xpmod(d,p),(F(1),)))
            if len(a)<=1:break
            q,z=divpoly(p,a)
            if z:raise RuntimeError("exact cyclotomic divisor")
            p=q;j+=1
        if j:L=lcm(L,d);m=max(m,j)
        if len(p)==1:return e,L,m
    return None
def extend(p,S,n):
    S=list(S)
    if len(p)==1:return (F(0),)*n
    r=len(p)-1
    while len(S)<n:S.append(-dot(p[:-1],S[-r:]))
    return tuple(S[:n])
def interpolate(V):
    # Exact Newton forward differences, polynomial in residue index.
    V=list(V);B=(F(1),);P=()
    for j in range(len(V)):
        P=subpoly(P,tuple(-V[0]*v for v in B));V=[b-a for a,b in zip(V,V[1:])]
        B=tuple(v/F(j+1)for v in mulpoly(B,(F(-j),F(1))))
    return P
def root_bound(P):
    if len(P)<=1:return 0
    return ceil(1+max((abs(v/P[-1])for v in P[:-1]),default=F(0)))
def peval(p,x):
    y=F(0)
    for a in reversed(p):y=y*x+a
    return y
def positive_trim(P,u,r):
    n=len(P);R={j for j,v in enumerate(u)if v};O={j for j,v in enumerate(r)if v}
    while True:
        T=R|{i for i in range(n)if any(P[i][j]for j in R)}
        if T==R:break
        R=T
    while True:
        T=O|{j for j in range(n)if any(P[i][j]for i in O)}
        if T==O:break
        O=T
    K=tuple(sorted(R&O))
    return tuple(tuple(P[i][j]for j in K)for i in K),tuple(u[i]for i in K),tuple(r[i]for i in K)
def common_realization(P,U,r,choice,A,L,max_baseline_states=None):
    # Age selector one-hot states with finite preperiod A and cycle L.
    n=len(P);a=A+L;K=len(U);m=n*a*len(set(choice))
    if max_baseline_states is not None and m>max_baseline_states:raise Refused("baseline pre-trim state cap")
    # Build direct sum and trim each block separately before combining.
    V=[]
    def nxt(z):return z+1 if z+1<a else A
    for k,u in enumerate(U):
        if k not in choice:continue
        # Work on actual positive reachable/read-live graph, preserving
        # finite deterministic age automaton exactly.
        Q=[[F(0)]*(n*a)for _ in range(n*a)]
        for z in range(a):
            dz=nxt(z)
            for i in range(n):
                for j in range(n):Q[dz*n+i][z*n+j]=P[i][j]
        v=tuple(u[i]if z==0 else F(0)for z in range(a)for i in range(n))
        q=tuple(r[i]if choice[z]==k else F(0)for z in range(a)for i in range(n))
        B=positive_trim(Q,v,q)
        if B[1]:V.append(B)
    sizes=tuple(len(u)for P,u,r in V);N=sum(sizes);B=[[F(0)]*N for _ in range(N)];u=[];r=[];at=0
    for Q,v,w in V:
        d=len(v);u.extend(v);r.extend(w)
        for i in range(d):B[at+i][at:at+d]=Q[i]
        at+=d
    return tuple(map(tuple,B)),tuple(u),tuple(r),m,sizes
class Kernel:
    def __init__(self,P,U,R,prior):
        self.P=tuple(tuple(map(F,r))for r in P);self.U=tuple(tuple(map(F,u))for u in U);self.R=tuple(tuple(map(F,r))for r in R);self.prior=tuple(tuple(map(F,p))for p in prior);self.d=len(self.P);self.k=len(self.U);self.q=len(self.R);self.v=len(self.prior[0])if self.prior else 0
        if not self.d or not self.k or not self.q or self.v<2 or len(self.prior)!=self.q or any(len(r)!=self.d or min(r)<0 for r in self.P+self.U+self.R)or any(len(p)!=self.v or min(p)<0 or not sum(p)for p in self.prior):raise ValueError("finite positive kernel with positive query prior total")
    def wire(self):
        return b'RPK1'+b''.join(map(uv,(self.d,self.k,self.q,self.v)))+b''.join(qwire(x)for G in(self.P,self.U,self.R,self.prior)for r in G for x in r)
    def direct(self,items,q):
        S=list(self.prior[q])
        # Exact raw-history fallback, no uncharged history if retained.
        V=[tuple(F(0)for _ in self.P)for _ in range(self.v)]
        for k,y in items:
            V=[tuple(a+(self.U[k][i]if c==y else 0)for i,a in enumerate(mv(self.P,x)))for c,x in enumerate(V)]
        return tuple(a+dot(self.R[q],x)for a,x in zip(S,V))
class Query:
    def __init__(self,B,u,r,p,E,A,L,m,choice,meta):
        self.P=B;self.u=u;self.r=r;self.p=p;self.E=E;self.A=A;self.L=L;self.m=m;self.choice=choice;self.meta=meta
        self.d=len(u);self.n=len(p)-1
    def wire(self):
        return b'RQK1'+uv(self.d)+uv(self.n)+uv(len(self.E))+b''.join(qwire(x)for r in self.P for x in r)+b''.join(qwire(x)for x in self.u+self.r+self.p)+b''.join(qwire(x)for r in self.E for x in r)
def compile_query(K,q,max_age_states=None,max_baseline_states=None,max_recurrence=None):
    r=K.R[q];P=K.P;U=K.U;D=[];cert=[]
    for k,u in enumerate(U):
        p,s=minimal(P,r,tuple(x-y for x,y in zip(u,U[0])));z=cyclotomic(p)
        if z is None:return None,dict(bad=True,q=q,key=k,reference=0,recurrence=tuple(map(str,p)))
        D.append((p,s));cert.append(z)
    e=max(x[0]for x in cert);L=lcm(*(x[1]for x in cert));m=max(x[2]for x in cert);U0=e+L*max(1,m)
    if max_age_states is not None and U0>max_age_states:raise Refused("initial exact period/polynomial materialization cap")
    # Compare residue polynomials. Their finitely many roots give
    # a certified eventual minimizer table, not fitted cutoff.
    S=tuple(extend(p,s,U0)for p,s in D);polys=[];c=0
    denominator=lcm(*(x.denominator for p,s in D for x in s))
    coeff=max((abs(x)for s in S for x in s[:e]),default=F(0))
    for off in range(L):
        V=tuple(interpolate(tuple(s[e+off+L*j]for j in range(m)))if m else()for s in S);polys.append(V);coeff=max(coeff,max((sum(map(abs,v),F(0))for v in V),default=F(0)))
        for i,a in enumerate(V):
            for b in V[:i]:c=max(c,root_bound(subpoly(a,b)))
    # Start cycle at e+L*(c+1); each residue index >= c+1.
    A=e+L*(c+1)if m else e
    if max_age_states is not None and A+L>max_age_states:raise Refused("certified minimum age mask cap")
    n=A+L*m
    if max_recurrence is not None and n>max_recurrence:raise Refused("correction recurrence dimension cap")
    S=tuple(extend(p,s,max(A+L,n))for p,s in D)
    # Actual baseline minimum index per finite age state.
    choice=tuple(min(range(K.k),key=lambda k:(S[k][d],k))for d in range(A+L))
    # Check the tail mask against exact polynomial ordering at first cycle.
    for off,V in enumerate(polys):
        i=A+((e+off-A)%L)
        j=(i-e-off)//L
        z=min(range(K.k),key=lambda k:(peval(V[k],j),k))
        if choice[i]!=z:raise RuntimeError("certified tail min")
    pp=[F(0)]*(n+1)
    for j in range(m+1):pp[A+j*L]=F((-1)**(m-j)*comb(m,j))
    eps=tuple(tuple(s[d]-min(v[d]for v in S)for d in range(n))for s in S)
    if any(p<0 for r in eps for p in r):raise RuntimeError("positive correction")
    # Zero correction can drop its entire recurrence even if an
    # overlong common certificate was chosen for the minimum mask.
    if not any(x for r in eps for x in r):pp=[F(1)];eps=((),)*K.k
    B,b,r0,before,sizes=common_realization(P,U,r,choice,A,L,max_baseline_states)
    Q=Query(B,b,r0,tuple(pp),eps,A,L,m,choice,dict(bad=False,recurrence_certificates=tuple(cert),pretrim_states=before,live_blocks=sizes,certified_root_bound=c,delta_common_denominator=denominator,delta_coefficient_upper=str(coeff),delta_degree=max(0,m-1)))
    return Q,Q.meta
def compile(K,**limits):
    Q=[];R=[]
    for q in range(K.q):
        V,M=compile_query(K,q,**limits);R.append(M)
        if V is None:return None,tuple(R)
        Q.append(V)
    return tuple(Q),tuple(R)
