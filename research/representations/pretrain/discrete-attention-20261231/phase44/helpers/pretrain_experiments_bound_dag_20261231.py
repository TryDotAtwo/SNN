"""Exact sampled bound-handle DAG semantics and tied operation edits.
Unlike tree marginal contraction, every latent node draws once, repeated references share it.
Nonnegative Bernstein polynomial factors; exact scalar direct fallback.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from math import comb,prod
import time
import sympy as sp

# Nonnegative Bernstein polynomial on common normalized edit λ∈[0,1].
def bern(v):
    return (F(v),) if not isinstance(v,tuple) else tuple(map(F,v))
def elevate(a,n):
    a=tuple(a);d=len(a)-1;assert d<=n
    if d==n:return a
    return tuple(sum((a[i]*F(comb(d,i)*comb(n-d,k-i),comb(n,k))
                       for i in range(max(0,k-(n-d)),min(d,k)+1)),F(0))for k in range(n+1))
def add(a,b):
    if not any(a):return b
    if not any(b):return a
    n=max(len(a),len(b))-1;a=elevate(a,n);b=elevate(b,n);return tuple(x+y for x,y in zip(a,b))
def mul(a,b):
    if not any(a)or not any(b):return (F(0),)
    d=len(a)-1;e=len(b)-1
    if d==0:return tuple(a[0]*x for x in b)
    if e==0:return tuple(b[0]*x for x in a)
    z=[F(0)]*(d+e+1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):
                if y:z[i+j]+=x*y*F(comb(d,i)*comb(e,j),comb(d+e,i+j))
    return tuple(z)
def value(a,t):
    t=F(t);assert 0<=t<=1;a=tuple(a)
    while len(a)>1:a=tuple((1-t)*x+t*y for x,y in zip(a,a[1:]))
    return a[0]
def affine(a,b):
    a=F(a);b=F(b);assert a>=0 and b>=0
    return (a,)if a==b else(a,b)

@dataclass(frozen=True)
class Node:
    sort:int
    parents:tuple
    # Leaf has a common raw-code key; op nodes use symbol index; parents repeated permitted.
    key:object
    leaf:bool=False

@dataclass(frozen=True)
class Factor:
    scope:tuple
    table:dict

class BudgetExceeded(Exception):pass
class Ledger:
    def __init__(self,entries=None,coeffs=None,deadline=None):
        self.entry_cap=entries;self.coeff_cap=coeffs;self.deadline=deadline
        self.max_entries=0;self.max_coeffs=0;self.joins=0;self.sums=0;self.factor_rows=0;self.degree=0
    def check(self,T):
        if self.deadline is not None and time.perf_counter()>=self.deadline:raise BudgetExceeded('deadline')
        n=len(T);c=sum(len(v)for v in T.values());self.max_entries=max(self.max_entries,n);self.max_coeffs=max(self.max_coeffs,c)
        if T:self.degree=max(self.degree,max(len(v)-1 for v in T.values()))
        if self.entry_cap is not None and n>self.entry_cap:raise BudgetExceeded('factor entries')
        if self.coeff_cap is not None and c>self.coeff_cap:raise BudgetExceeded('coefficient cells')
    def report(self):
        return dict(max_factor_entries=self.max_entries,max_factor_coeffs=self.max_coeffs,joins=self.joins,
                    sums=self.sums,initial_rows=self.factor_rows,max_degree=self.degree)
def join(A,B,L):
    S=tuple(sorted(set(A.scope)|set(B.scope)));common=tuple(sorted(set(A.scope)&set(B.scope)))
    ia=[A.scope.index(i)for i in common];ib=[B.scope.index(i)for i in common]
    D=defaultdict(list)
    for q,v in B.table.items():D[tuple(q[i]for i in ib)].append((q,v))
    z={};cells=0;ca=[S.index(i)for i in A.scope];cb=[S.index(i)for i in B.scope]
    for p,u in A.table.items():
        for q,v in D.get(tuple(p[i]for i in ia),()):
            L.joins+=1
            k=[None]*len(S)
            for i,x in zip(ca,p):k[i]=x
            for i,x in zip(cb,q):k[i]=x
            w=mul(u,v)
            if any(w):
                z[tuple(k)]=w;cells+=len(w)
                if L.coeff_cap is not None and cells>L.coeff_cap:raise BudgetExceeded('coefficient cells')
            # Fail closed before growing another factor unboundedly.
            if L.entry_cap is not None and len(z)>L.entry_cap:raise BudgetExceeded('factor entries')
        if L.deadline is not None and time.perf_counter()>=L.deadline:raise BudgetExceeded('deadline')
    L.check(z);return Factor(S,z)
def eliminate(F0,var,L):
    k=F0.scope.index(var);z={};S=tuple(i for i in F0.scope if i!=var)
    for p,v in F0.table.items():
        q=p[:k]+p[k+1:];z[q]=add(z.get(q,(F(0),)),v);L.sums+=1
        if L.deadline is not None and time.perf_counter()>=L.deadline:raise BudgetExceeded('deadline')
    z={k:v for k,v in z.items()if any(v)};L.check(z);return Factor(S,z)
def product_factors(A,L):
    A=list(A)
    if not A:return Factor((),{():(F(1),)})
    while len(A)>1:
        A.sort(key=lambda f:(len(f.table),len(f.scope),f.scope));B,C=A[:2];A[0:2]=[join(B,C,L)]
    return A[0]

class DAG:
    """Known finite causal topology, learned stochastic transition tables shared by op id.
    Endpoint models may change tied lex/op distributions, every actual node once.
    Output factors are explicit raw event probabilities per latent state.
    """
    def __init__(self,dim,ops,nodes,lex0,tables0,lex1=None,tables1=None):
        self.dim=tuple(dim);self.ops=tuple(ops);self.N=tuple(nodes);self.L0=lex0;self.T0=tables0
        self.L1=lex0 if lex1 is None else lex1;self.T1=tables0 if tables1 is None else tables1
        for i,n in enumerate(self.N):
            assert 0<=n.sort<len(self.dim)and all(0<=p<i for p in n.parents)
            if n.leaf:
                assert not n.parents
                for L in (self.L0,self.L1):self.check_row(L[n.sort,n.key],n.sort)
            else:
                o=self.ops[n.key];assert tuple(self.N[p].sort for p in n.parents)==o.args and n.sort==o.out
                for I in product(*(range(self.dim[self.N[p].sort])for p in n.parents)):
                    for T in (self.T0,self.T1):self.check_row(T[n.key,I],n.sort)
    def check_row(self,v,t):
        assert len(v)==self.dim[t]and all(x>=0 for x in v)and sum(v)==1
    def ancestors(self,outputs):
        A=set(outputs);Q=list(A)
        while Q:
            i=Q.pop()
            for p in self.N[i].parents:
                if p not in A:A.add(p);Q.append(p)
        return tuple(sorted(A))
    def factors(self,events,L,t=None):
        # events mapping output node -> tuple/list of fixed emitter event vectors.
        # More than one event on same node means declared conditional product of emissions.
        A=self.ancestors(events);F0=[];degrees=[]
        for i in A:
            n=self.N[i];S=tuple(sorted(set(n.parents)|{i}));T={};cells=0
            for z in product(*(range(self.dim[self.N[j].sort])for j in S)):
                a=dict(zip(S,z));v=a[i]
                if n.leaf:x=self.L0[n.sort,n.key][v];y=self.L1[n.sort,n.key][v]
                else:
                    I=tuple(a[j]for j in n.parents);x=self.T0[n.key,I][v];y=self.T1[n.key,I][v]
                p=affine(x,y)if t is None else ((1-t)*x+t*y,)
                if any(p):
                    T[z]=p;cells+=len(p)
                    if L.entry_cap is not None and len(T)>L.entry_cap:raise BudgetExceeded('factor entries')
                    if L.coeff_cap is not None and cells>L.coeff_cap:raise BudgetExceeded('coefficient cells')
                if L.deadline is not None and time.perf_counter()>=L.deadline:raise BudgetExceeded('deadline')
            L.factor_rows+=len(T);L.check(T);F0.append(Factor(S,T))
            degrees.append(max((len(p)-1 for p in T.values()),default=0))
        for i,V in events.items():
            assert 0<=i<len(self.N)
            for v in V:
                assert len(v)==self.dim[self.N[i].sort]and all(0<=x<=1 for x in v)
                T={(j,):(F(x),)for j,x in enumerate(v)if x};L.check(T);F0.append(Factor((i,),T))
        return F0,A,sum(degrees)
    def score(self,events,ledger=None,t=None):
        if t is not None:t=F(t);assert 0<=t<=1
        L=Ledger()if ledger is None else ledger;A,U,deg=self.factors(events,L,t)
        order=[];remaining=set(U)
        while remaining:
            def cost(v):
                S=set(i for f in A if v in f.scope for i in f.scope)
                return prod(self.dim[self.N[i].sort]for i in S),len(S),v
            v=min(remaining,key=cost);order.append(v);remaining.remove(v)
            Y=[f for f in A if v in f.scope];A=[f for f in A if v not in f.scope]
            A.append(eliminate(product_factors(Y,L),v,L))
        p=product_factors(A,L).table.get((),(F(0),))
        assert all(x>=0 for x in p)and len(p)-1<=deg
        return p,dict(**L.report(),actual_nodes=len(U),degree_bound=deg,elimination_order=order)
    def direct(self,events,t,assignment_cap=None,deadline=None):
        """Independent exhaustive exact fallback, not forced if resource infeasible."""
        U=self.ancestors(events);N=prod(self.dim[self.N[i].sort]for i in U)
        if assignment_cap is not None and N>assignment_cap:raise BudgetExceeded('direct assignments')
        t=F(t);assert 0<=t<=1;z=F(0)
        for v in product(*(range(self.dim[self.N[i].sort])for i in U)):
            if deadline is not None and time.perf_counter()>=deadline:raise BudgetExceeded('deadline')
            a=dict(zip(U,v));p=F(1)
            for i in U:
                n=self.N[i];j=a[i]
                if n.leaf:x=self.L0[n.sort,n.key][j];y=self.L1[n.sort,n.key][j]
                else:
                    I=tuple(a[k]for k in n.parents);x=self.T0[n.key,I][j];y=self.T1[n.key,I][j]
                p*=((1-t)*x+t*y)
                if not p:break
            if p:
                for i,V in events.items():
                    for b in V:p*=b[a[i]]
                z+=p
        return z,N

def work_proxy(D,events,grid_count):
    """Dense structural coefficient-operation proxy, not walltime or exact sparse work.
    Actual scopes/dimensions and changed operator incidences; full prep cost included."""
    U=D.ancestors(events);A=[]
    for i in U:
        n=D.N[i];S=frozenset(n.parents)|{i}
        if n.leaf:d=int(D.L0[n.sort,n.key]!=D.L1[n.sort,n.key])
        else:
            d=int(any(D.T0[n.key,I]!=D.T1[n.key,I]for I in product(*(range(D.dim[D.N[p].sort])for p in n.parents))))
        A.append((frozenset(S),d))
    A.extend((frozenset((i,)),0)for i,V in events.items()for _ in V)
    def size(S):return prod(D.dim[D.N[i].sort]for i in S)
    scalar=sum(size(S)for S,d in A);poly=sum(size(S)*(d+1)for S,d in A)
    remaining=set(U)
    while remaining:
        j=min(remaining,key=lambda v:(size(set(i for S,d in A if v in S for i in S)),v));remaining.remove(j)
        B=[(S,d)for S,d in A if j in S];A=[(S,d)for S,d in A if j not in S]
        while len(B)>1:
            B.sort(key=lambda V:(size(V[0]),len(V[0])))
            S,d=B.pop(0);T,e=B.pop(0);C=S|T
            scalar+=size(C);poly+=size(C)*(d+1)*(e+1);B.append((C,d+e))
        S,d=B[0];scalar+=size(S);poly+=size(S)*(d+1)**2;A.append((S-{j},d))
    # Final constant-factor product and degree evaluation.
    d=sum(d for S,d in A);scalar+=max(0,len(A)-1);poly+=(d+1)**2*max(0,len(A)-1)
    return dict(dense_scalar_proxy=scalar*grid_count,dense_poly_proxy=poly+grid_count*d*(d+1)//2,degree=d)

def select_grid(problems,grid,price,mode='auto',entry_cap=None,coeff_cap=None,assignment_cap=None,deadline=None):
    """Exact finite all-use learning over actual permitted ticket-edit grid.
    Candidate price(t) actual code bits. No partial admission if incomplete.
    Auto compares dense structural scalar vs coefficient work proxies; budget fallback exact.
    Algebraic coefficient work may exceed repeated scalar; no runtime dominance claim.
    """
    Q=tuple(problems);T=tuple(map(F,grid));assert T and all(0<=t<=1 for t in T)
    assert mode in ('auto','poly','direct')
    poly=[];reports=[];fallback=0;decisions=[]
    for D,E,m in Q:
        w=work_proxy(D,E,len(T));use=mode=='poly'or(mode=='auto'and w['dense_poly_proxy']<w['dense_scalar_proxy'])
        decisions.append(dict(**w,selected='poly'if use else'scalar'))
        if use:
            try:p,r=D.score(E,Ledger(entry_cap,coeff_cap,deadline));poly.append(p);reports.append(r)
            except BudgetExceeded:poly.append(None);reports.append(None);fallback+=1
        else:poly.append(None)
    best=None;done=0;direct=0
    for t in T:
        if deadline is not None and time.perf_counter()>=deadline:return dict(status='unresolved',done=done,total=len(T))
        z=F(1)
        try:
            for (D,E,m),p in zip(Q,poly):
                if p is not None:v=value(p,t)
                else:
                    try:v=D.score(E,Ledger(entry_cap,coeff_cap,deadline),t)[0][0]
                    except BudgetExceeded:v,_=D.direct(E,t,assignment_cap,deadline)
                    direct+=1
                z*=v**m
        except BudgetExceeded:return dict(status='unresolved',done=done,total=len(T))
        b=price(t);assert isinstance(b,int)and b>=0;paid=z/(1<<b)
        if best is None or paid>best[0]:best=(paid,t,z,b)
        done+=1
    return dict(status='complete',best=best,done=done,total=len(T),poly_profiles=sum(p is not None for p in poly),
                fallback_profiles=fallback,direct_replays=direct,reports=reports,decisions=decisions)

def copy_tensor(n):
    D=sp.zeros(n*n,n)
    for i in range(n):D[i*n+i,i]=1
    return D
def transform_copy(T):
    T=sp.Matrix(T);assert T.rows==T.cols and T.det()!=0;n=T.rows
    return sp.kronecker_product(T,T)*copy_tensor(n)*T.inv()
def canonical_copy_gauge(T):
    T=sp.Matrix(T);assert T.rows==T.cols and T.det()!=0;n=T.rows
    ok=sp.kronecker_product(T,T)*copy_tensor(n)==copy_tensor(n)*T
    perm=all(sum(T[:,j])==1 and all(x in (0,1)for x in T[:,j])for j in range(n))
    assert ok==perm
    return ok

def selftest():
    from semantic_algebra import Operator
    # Same sampled leaf used twice by one unknown opaque op: no independent draw.
    O=(Operator(b'f',(0,0),0),Operator(b'g',(0,),0))
    L={(0,b'x'):(F(1,2),F(1,2))};T={(0,I):tuple(F(j==(I[0]==I[1]))for j in range(2))for I in product(range(2),repeat=2)}
    for i in range(2):T[1,(i,)]=tuple(F(i==j)for j in range(2))
    N=(Node(0,(),b'x',True),Node(0,(0,0),0),Node(0,(0,),1)) # last node irrelevant to output
    D=DAG((2,),O,N,L,T);p,r=D.score({1:[(F(0),F(1))]});assert p==(F(1),)and r['actual_nodes']==2
    # Diamond reused latent parent; all-use edit across two actual child op nodes.
    T1=dict(T)
    for i in range(2):T1[1,(i,)]=(F(1,4),F(3,4))if i==0 else(F(3,4),F(1,4))
    N=(Node(0,(),b'x',True),Node(0,(0,),1),Node(0,(0,),1),Node(0,(1,2),0))
    D=DAG((2,),O,N,L,T,tables1=T1);E={3:[(F(0),F(1))]};p,r=D.score(E);assert r['degree_bound']==2 and len(p)==3
    K=0
    for i in range(17):
        t=F(i,16);v,_=D.direct(E,t);w,_=D.score(E,t=t);assert value(p,t)==v==w[0];K+=1
    R=select_grid([(D,E,5)],[F(i,16)for i in range(17)],lambda t:0)
    Q=select_grid([(D,E,5)],[F(i,16)for i in range(17)],lambda t:0,mode='direct');assert R['best']==Q['best']
    H=select_grid([(D,E,5)],[F(i,16)for i in range(17)],lambda t:0,mode='poly',coeff_cap=1,assignment_cap=16)
    assert H['best']==R['best']and H['fallback_profiles']==1
    V=sp.Matrix([[sp.Rational(3,4),sp.Rational(1,4)],[sp.Rational(1,4),sp.Rational(3,4)]])
    assert not canonical_copy_gauge(V)and canonical_copy_gauge([[0,1],[1,0]])
    C=transform_copy(V);p0=sp.Matrix([sp.Rational(1,2)]*2)
    assert C*p0==sp.Matrix([sp.Rational(5,16),sp.Rational(3,16),sp.Rational(3,16),sp.Rational(5,16)])
    assert C!=copy_tensor(2)
    return dict(exact_grid_checks=K,degree=r['degree_bound'],actual_nodes=r['actual_nodes'],poly_report=r,
                repeated_handle_exact=True,copy_gauge_nonpermutation_rejected=True,finite_fallback=True)
if __name__=='__main__':print(selftest())
