"""Code-paid joint program-library branch certificates.

Each branch is either an actual finite program offer or an optimistic
super-arm of a structural subtree. It may match a set of source onsets,
requires common live definitions, and at least one physical program
record fee. Actual libraries map to selected super-arms, coverage and
code lower safe under stated additive mandatory physical tariff.

At each source onset adding any nonnegative proper direct arms can
improve raw by at most saturation reward u_i. Count each onset once.
For any 0<=alpha_i<=u_i:
  u_i*1[k_i>0] <= (u_i-alpha_i)+alpha_i*k_i.
The additive remainder is exact max-weight closure (mandatory shared
definition/header dependencies). This is a rigorous upper, including
forced active/inactive branch choices. Identical incidence rows quotient.
Optional exact rational cutting-plane dual proposals; every actual
upper independently replayed by exact mincut, dual lower by explicit
convex combination witness. No probabilities or hidden target fitting.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,deque
from itertools import combinations
from heapq import heappush,heappop
from reward_transducer_search import Meter,Refuse

@dataclass(frozen=True)
class Branch:
    key:object
    support:tuple
    definitions:tuple=()
    fee:F=F(0)
    group:object=None
    def __post_init__(self):
        object.__setattr__(self,'support',tuple(dict.fromkeys(self.support)));object.__setattr__(self,'definitions',tuple(dict.fromkeys(self.definitions)));object.__setattr__(self,'fee',F(self.fee))
        if self.fee<0:raise ValueError('nonnegative actual branch fee lower')

@dataclass(frozen=True)
class Closure:
    branches:frozenset
    upper:F
    const:F
    slopes:tuple
    additive:F

class Problem:
    def __init__(self,weights,definitions,branches):
        self.weights={i:F(w)for i,w in weights.items()};self.defs={d:F(x)for d,x in definitions.items()};self.branches=tuple(branches);self.ids={b.key:i for i,b in enumerate(self.branches)}
        if len(self.ids)!=len(self.branches)or any(x<0 for x in tuple(self.weights.values())+tuple(self.defs.values()))or any(any(i not in self.weights for i in b.support)or any(d not in self.defs for d in b.definitions)for b in self.branches):raise ValueError('actual branch coverage/mandatory physical tariff')
        self.n=len(self.branches);self.dkeys=tuple(self.defs);self.di={d:j for j,d in enumerate(self.dkeys)}
        X=defaultdict(list)
        for j,b in enumerate(self.branches):
            for i in b.support:X[i].append(j)
        G=defaultdict(F)
        for i,w in self.weights.items():
            if w and X[i]:G[tuple(X[i])]+=w
        self.cover=tuple(sorted(G));self.u=tuple(G[x]for x in self.cover);self.total=sum(self.u,F(0));self.by=[[]for _ in self.branches]
        for j,C in enumerate(self.cover):
            for b in C:self.by[b].append(j)
        groups=defaultdict(set)
        for i,b in enumerate(self.branches):
            if b.group is not None:groups[b.group].add(i)
        self.groups={i:frozenset(S-{i})for S in groups.values()for i in S}
    def cost(self,S):
        S=frozenset(S);D={d for i in S for d in self.branches[i].definitions}
        return sum((self.branches[i].fee for i in S),F(0))+sum((self.defs[d]for d in D),F(0))
    def coverage(self,S):
        S=frozenset(S);return sum((w for C,w in zip(self.cover,self.u)if any(i in S for i in C)),F(0))-self.cost(S)
    def affine(self,S,alpha):
        k=tuple(sum(i in S for i in C)-1 for C in self.cover);c=self.total-self.cost(S);return c,k,c+sum((a*x for a,x in zip(alpha,k)),F(0))
    def valid(self,S):
        S=set(S);return all(not S&self.groups.get(i,frozenset())for i in S)
    def force(self,on,off):
        on=frozenset(on);off=frozenset(off)
        if not on<=set(range(self.n))or not off<=set(range(self.n))or on&off:raise ValueError('forced branch domain')
        return on,off
    def closure(self,alpha,meter,on=(),off=()):
        A=tuple(map(F,alpha));on,off=self.force(on,off)
        if len(A)!=len(self.u)or any(not 0<=a<=u for a,u in zip(A,self.u)):raise ValueError('dual alpha box')
        W=[sum((A[j]for j in self.by[i]),F(0))-b.fee for i,b in enumerate(self.branches)]+[-self.defs[d]for d in self.dkeys]
        deps=[(i,self.n+self.di[d])for i,b in enumerate(self.branches)for d in b.definitions]
        S,V=maxclosure(W,deps,meter,on,off);X=frozenset(i for i in S if i<self.n);c,k,U=self.affine(X,A)
        v0=V+self.total-sum(A,F(0))
        if U!=v0:raise AssertionError('exact closure tariff replay')
        return Closure(X,U,c,k,V)
    def zero(self,on=(),off=()):
        """alpha=0 exact (all branch+definition weights nonpositive)."""
        on,off=self.force(on,off);A=(F(0),)*len(self.u);c,k,U=self.affine(on,A);return Closure(on,U,c,k,-self.cost(on))

def maxclosure(weights,deps,meter,on=(),off=()):
    """Exact rational Edmonds-Karp. Infinite edge strictly above all
    finite absolute weight capacities, so no valid optimum cuts it."""
    W=tuple(map(F,weights));n=len(W);s=n;t=n+1;G=[[]for _ in range(n+2)];large=1+sum(map(abs,W),F(0));edge_count=0
    def edge(a,b,v):
        nonlocal edge_count
        G[a].append([b,len(G[b]),v]);G[b].append([a,len(G[a])-1,F(0)]);edge_count+=2
    for i,w in enumerate(W):
        if w>0:edge(s,i,w)
        elif w<0:edge(i,t,-w)
    for a,b in deps:edge(a,b,large)
    for i in on:edge(s,i,large)
    for i in off:edge(i,t,large)
    meter.charge(0,edge_count+n+2);flow=F(0)
    while True:
        P=[None]*(n+2);P[s]=(-1,-1);Q=deque([s])
        while Q and P[t]is None:
            a=Q.popleft()
            for j,e in enumerate(G[a]):
                meter.charge();b,r,v=e
                if v>0 and P[b]is None:P[b]=(a,j);Q.append(b)
                if P[t]is not None:break
        if P[t]is None:
            X=frozenset(i for i in range(n)if P[i]is not None);break
        v=None;b=t
        while b!=s:
            a,j=P[b];q=G[a][j][2];v=q if v is None else min(v,q);b=a
        b=t
        while b!=s:
            meter.charge();a,j=P[b];e=G[a][j];e[2]-=v;G[b][e[1]][2]+=v;b=a
        flow+=v
    if not set(on)<=X or X&set(off)or any(a in X and b not in X for a,b in deps):raise AssertionError('maximum closure feasibility')
    V=sum((W[i]for i in X),F(0));U=sum((w for w in W if w>0),F(0))-flow
    if V!=U:raise AssertionError('exact cut/closure value')
    return X,V

@dataclass(frozen=True)
class Certificate:
    alpha:tuple
    upper:F
    dual_lower:F|None
    closure:Closure
    optimal_dual:bool
    cuts:int
    route:str
    on:frozenset=frozenset()
    off:frozenset=frozenset()
    problem_id:int=0

def combination_lower(P,cuts,theta):
    T=tuple(map(F,theta))
    if len(T)!=len(cuts)or any(t<0 for t in T)or sum(T)!=1:return None
    z=sum((t*c.const for t,c in zip(T,cuts)),F(0))
    for i,u in enumerate(P.u):z+=u*min(F(0),sum((t*c.slopes[i]for t,c in zip(T,cuts)),F(0)))
    return z

def tighten(P,meter,on=(),off=(),incumbent=None,lp=True):
    """Exact valid dual upper at ANY stage. Rational LP is only a proposal
    for alpha; exact closure replays upper. Independent convex-combination
    witness gives lower and certifies optimal dual if equal. No claim
    equality to integer weighted coverage unless separately established."""
    on,off=P.force(on,off);z=P.zero(on,off);best=z;A=(F(0),)*len(P.u);D={z.branches:z};lower=combination_lower(P,(z,),(F(1),));route='saturation'
    if incumbent is not None and best.upper<=incumbent:return Certificate(A,best.upper,lower,best,lower==best.upper,len(D),route,on,off,id(P))
    def add(a):
        nonlocal best,A
        q=P.closure(a,meter,on,off);D[q.branches]=q
        if q.upper<best.upper:A=tuple(a);best=q
        return q
    try:
        q=add(P.u);route='additive closure'
        if all(len(C)==1 for C in P.cover):
            # No overlap: alpha=u gives exact integer coverage objective,
            # hence also minimum dual; dual certificate from q at all u
            # if its affine slopes<=0 (selected or skipped singular group).
            lower=max(lower,combination_lower(P,(q,),(F(1),)))
            return Certificate(A,best.upper,lower,best,lower==best.upper,len(D),route,on,off,id(P))
        if incumbent is not None and best.upper<=incumbent:return Certificate(A,best.upper,lower,best,lower==best.upper,len(D),route,on,off,id(P))
        # Uniform split among actually overlapping branch support incidence:
        # valid alpha, source-derived symmetry, no expected probabilities.
        add(tuple(u/len(C)for u,C in zip(P.u,P.cover)));route='incidence split'
        if not lp or incumbent is not None and best.upper<=incumbent:return Certificate(A,best.upper,lower,best,lower==best.upper,len(D),route,on,off,id(P))
        import sympy as sp
        from sympy.solvers.simplex import linprog
        Q=lambda x:sp.Rational(x.numerator,x.denominator)if isinstance(x,F)else sp.Rational(x)
        def ff(x):return F(int(x.p),int(x.q))if hasattr(x,'p')else F(int(x))
        while True:
            cuts=tuple(D.values());g=len(P.u);n=len(cuts);cells=(g+n)*(g+1);meter.charge(max(1,cells),max(1,cells));route='rational cut proposals'
            # Master min t s.t. const_j+slope_j alpha <= t.
            shift=P.cost(range(P.n))
            # All variables nonnegative, alpha upper as explicit rows.
            # t'=t+shift>=0 since every closure affine>=-total cost.
            # Avoid nondefault bound transformations in solver.
            LL=[list(c.slopes)+[-1]for c in cuts]+[[int(i==j)for i in range(g)]+[0]for j in range(g)]
            rr=[-Q(c.const+shift)for c in cuts]+[Q(u)for u in P.u]
            m,x=linprog([0]*g+[1],LL,rr)
            a=tuple(ff(v)for v in x[:g])
            if any(not 0<=v<=u for v,u in zip(a,P.u)):raise Refuse('LP alpha not feasible')
            old=len(D);q=add(a)
            # A dual LP proposes convex combination theta. Recompute only
            # the independently valid convex-combination lower, never trust
            # solver optimality by itself.
            cuts=tuple(D.values());n=len(cuts);cells=(g+1)*(n+g);meter.charge(max(1,cells),max(1,cells))
            # gamma=-beta>=0, -sum(theta*slope)-gamma<=0.
            M=[[-c.slopes[i]for c in cuts]+[-int(i==j)for j in range(g)]for i in range(g)]
            obj=[-Q(c.const)for c in cuts]+[Q(u)for u in P.u]
            v,y=linprog(obj,M,[0]*g,A_eq=[[1]*n+[0]*g],b_eq=[1])
            t=combination_lower(P,cuts,tuple(ff(x)for x in y[:n]))
            if t is not None:lower=max(lower,t)
            if lower>best.upper:raise AssertionError('dual witness vs exact closure upper')
            if lower==best.upper or len(D)==old or incumbent is not None and best.upper<=incumbent:break
    except (Refuse,MemoryError):route+='; partial'
    except Exception as e:
        if isinstance(e,AssertionError):raise
        # Solver refusal/unsupported symbolic simplex is not a semantic
        # exclusion; existing exact closure certificate remains valid.
        route+='; LP unresolved '+type(e).__name__
    return Certificate(A,best.upper,lower,best,lower==best.upper,len(D),route,on,off,id(P))

def conditional(P,cert,meter,branches=None,incumbent=F(0),on=(),off=()):
    """Actual forced-active bound at shared feasible dual alpha.
    Unprocessed/refused branches retain global upper (never false prune)."""
    on,off=P.force(on,off)
    if cert.problem_id!=id(P)or not cert.on<=on or not cert.off<=off:raise ValueError('same certificate domain or restriction required')
    J=tuple(range(P.n))if branches is None else tuple(branches);R={};done=True
    try:
        for i in J:
            if i in off:continue
            if i in cert.closure.branches:R[i]=cert.upper;continue
            q=P.closure(cert.alpha,meter,on|{i},off);R[i]=min(cert.upper,q.upper)
    except Refuse:done=False
    for i in J:
        if i not in off:R.setdefault(i,cert.upper)
    return R,tuple(i for i,u in R.items()if u<=incumbent),done

@dataclass(frozen=True)
class Selection:
    selected:frozenset
    lower:F
    upper:F
    complete:bool
    evaluated:int
    nodes:int

def exact_select(P,cert,meter,evaluate):
    """Finite actual program offers (not unresolved super-arms). evaluate
    returns directed actual full raw+actual CP paid score (lo,hi) for a
    group-valid subset. Closure bound must use actual mandatory lower.
    Full tied candidate subset search, cap partial. No scalar/global
    program grammar claim."""
    if cert.problem_id!=id(P)or cert.on or cert.off:raise ValueError('unrestricted bound certificate for full finite selection')
    best=F(0);bestS=frozenset();upper=F(0);seen=set();H=[];serial=0;nodes=0;complete=True
    def check(S):
        nonlocal best,bestS,upper
        S=frozenset(S)
        if S in seen or not P.valid(S):return
        meter.charge(1,len(seen)+len(H)+1);lo,hi=map(F,evaluate(S));seen.add(S);upper=max(upper,hi)
        if lo>best:best=lo;bestS=S
    def push(on,off):
        nonlocal serial
        if not P.valid(on):return
        C=P.closure(cert.alpha,meter,on,off);U=min(cert.upper,C.upper)
        if U>best:serial+=1;meter.charge(0,len(H)+len(seen)+1);heappush(H,(-U,serial,frozenset(on),frozenset(off),C.branches))
    try:
        check(());push(frozenset(),frozenset())
        while H:
            neg,_,on,off,S=heappop(H);nodes+=1
            if -neg<=best:continue
            check(S)
            D=set(range(P.n))-on-off
            if not D:check(on);continue
            # Source potential priority only. No standalone prune:
            # shared definition fees can make a joint birth positive.
            i=max(D,key=lambda i:(sum(P.u[j]for j in P.by[i])-P.branches[i].fee,-i))
            push(on|{i},off|P.groups.get(i,frozenset()));push(on,off|{i})
    except Refuse:complete=False
    return Selection(bestS,best,max(best,upper,F(0)if complete else cert.upper),complete,len(seen),nodes)


def priced(P,multiplier):
    """Nonnegative declared code price, e.g. actual amortization 1/Q.
    Not inferred from raw data; no claim code/NLL predicts task accuracy."""
    x=F(multiplier)
    if x<0:raise ValueError('declared nonnegative resource price')
    return Problem(P.weights,{d:x*v for d,v in P.defs.items()},tuple(Branch(b.key,b.support,b.definitions,x*b.fee,b.group)for b in P.branches))

def raw_budget_upper(cert,multiplier,budget):
    """If actual code<=budget and mandatory tariff lower<=actual code,
    max raw gain <= max(raw-λ lower_code)+λ budget. Any λ>=0 safe."""
    x=F(multiplier);C=F(budget)
    if x<0 or C<0:raise ValueError('declared resource contract')
    return cert.upper+x*C

