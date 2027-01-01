"""General same-path code-parse joint moments and explicit slot owners.

For one observed capture, product of arbitrary nonnegative weighted
occurrence counts = sum over assignments of each marked argument to
an actually selected atom edge. Distinct mode restricts to injective
assignments of arguments to physical occurrences. Repeated identical
features group by exact vector; count-state transition uses binomial
number of remaining distinguishable argument labels. Exact sparse DAG
fallback, no enumeration of complete segmentation paths or hidden
graph worlds. First/binary/explicit joint use fast native Chart routes.

Across distinct observed capture slots, multiply moments ONLY if owner
declares independent conditional code draws given same deterministic
source dictionary. Same physical occurrence indicator alias idempotent
in explicit joint, not incorrectly treated as another independent draw.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm,comb,gcd
from itertools import product
from contextlib import closing
from collections import defaultdict
from collections.abc import Mapping
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from bayesian_marked_forest import guard
from soft_atom_code import Chart,Occurrence

def _pow(x,n,I):
    z=1
    while n:
        if n&1:z=I.mul(z,x)
        n//=2
        if n:x=I.mul(x,x)
    return z

def _comb(n,k,I):
    q=min(k,n-k)
    if q<=0:return 1
    I.admit(q*max(1,n.bit_length())+1);I.L.charge(q);return I.record(comb(n,k))

@dataclass(frozen=True)
class Feature:
    """One actual weighted occurrence-count feature."""
    chart:object
    terms:tuple # canonical (occurrence ID,positive Fraction)
    def __post_init__(self):
        if not isinstance(self.chart,Chart)or type(self.terms)is not tuple:raise ValueError("actual observed weighted feature")
        self.chart.check();last=-1
        for j,p in self.terms:
            if type(j)is not int or not last<j<len(self.chart.edges)or not isinstance(p,F)or p<=0:raise ValueError("actual canonical positive occurrence feature")
            guard(self.chart.L,p);last=j

def feature(C,spec):
    C.check();L=C.L;Q={}
    if isinstance(spec,Feature):
        if spec.chart is not C:raise ValueError("actual same observed code chart feature")
        return spec
    if type(spec)is int:
        if not 0<=spec<len(C.bank.atoms):raise ValueError("actual physical atom ID")
        return Feature(C,tuple((e.id,F(1))for e in C.edges if e.atom==spec))
    if isinstance(spec,Occurrence):
        return Feature(C,((C._edge(spec).id,F(1)),))
    if not isinstance(spec,Mapping):raise ValueError("actual atom ID, occurrence or sparse weighted physical feature map")
    for e,w in spec.items():
        j=C._edge(e).id
        if type(w)is not int and not isinstance(w,F):raise ValueError("actual exact nonnegative feature weight")
        w=F(w);guard(L,w);L.charge()
        if w<0:raise ValueError("actual positive feature count")
        if w:Q[j]=Q.get(j,F(0))+w;guard(L,Q[j])
    return Feature(C,tuple(sorted(Q.items())))

def _integer(f,I):
    d=1
    for j,w in f.terms:
        # Pre-admit conservative LCM product, exact reduced integer.
        d=I.mul(d//gcd(d,w.denominator),w.denominator);I.L.charge()
    return d,{j:I.mul(w.numerator,d//w.denominator)for j,w in f.terms}

def _single(C,g):
    I=C.I;d,G=_integer(g,I);z=0
    for e,w in G.items():z=I.add(z,I.mul(w,C.numerator(e)))
    return I.ratio(z,I.mul(C.Z,d))

def _pair(C,g,h,distinct):
    if not g.terms or not h.terms:return F(0)
    I=C.I;H=Arena(C.L)
    try:
        H.add(len(g.terms)+len(h.terms)+2*(C.n+1));d,G=_integer(g,I);e,H0=_integer(h,I)
        P=C._dp(0,C.n,feature=G,base=C.F);S=C._dp(0,C.n,reverse=True,feature=G,base=C.R);z=0
        for j,w in H0.items():
            k=C.edges[j]
            a=I.add(I.mul(P[k.start],C.backward(k.end)),I.mul(C.F[k.start],S[C.n-k.end]))
            if not distinct and j in G:a=I.add(a,I.mul(I.mul(C.F[k.start],C.backward(k.end)),G[j]))
            z=I.add(z,I.sh(I.mul(a,w),k.shift))
        return I.ratio(z,I.mul(C.Z,I.mul(d,e)))
    finally:H.close()

def moment(C,terms,*,distinct=False):
    """Exact ordinary product E[prod_j(sum_e g_j(e) I_e)] or
    distinct physical-occurrence assignment product. Any finite arity.
    Automatic direct joint / first / binary / grouped sparse DP."""
    C.check();I=C.I;L=C.L;Q=tuple(terms);H=Arena(L)
    try:
        H.add(len(Q))
        if not Q:return F(1)
        if all(isinstance(e,Occurrence)for e in Q):return C.joint(Q,distinct=distinct)
        G=tuple(feature(C,q)for q in Q);H.add(sum(1+len(q.terms)for q in G))
        if any(not q.terms for q in G):return F(0)
        if len(G)==1:return _single(C,G[0])
        if len(G)==2:return _pair(C,*G,distinct)
        # Group actual equal weighted feature vectors. All argument
        # labels remain distinguishable via exact binomial counts.
        R={};M=[];W=[];den=1
        for f in G:
            k=f.terms;j=R.get(k)
            if j is None:
                j=len(M);H.add(2);R[k]=j;M.append(0);d,w=_integer(f,I);H.add(len(w)+1);W.append((d,w))
            M[j]+=1
        M=tuple(M);K=len(M);goal=M;zero=(0,)*K;unit=K+3
        for m,(d,w)in zip(M,W):den=I.mul(den,_pow(d,m,I))
        # Positive sparse DP, actual reached count states only. Direct
        # literal edges fallback; named live map records retired at
        # last use. Same exact chart gauge, no path enumeration.
        H.add(C.n+1+unit);V=[{}for _ in range(C.n+1)];V[0][zero]=1
        def put(j,k,x):
            if not x:return
            D=V[j]
            if k in D:D[k]=I.add(D[k],x)
            else:H.add(unit);D[k]=x
        def transitions(s,edge):
            A=tuple((i,w[edge])for i,(d,w)in enumerate(W)if edge in w and s[i]<M[i]);L.charge(K)
            yield s,1
            if distinct:
                for i,w in A:
                    S=list(s);S[i]+=1;yield tuple(S),I.mul(M[i]-s[i],w)
                return
            # Cartesian of ACTUAL feasible selected-count increments,
            # streamed one choice at a time under owner resource cap.
            T=Arena(L)
            try:
                T.add(sum(M[i]-s[i]+1 for i,w in A))
                for v in product(*(range(M[i]-s[i]+1)for i,w in A)):
                    if not any(v):continue
                    P=list(s);q=1;L.charge(len(A))
                    for (i,w),n in zip(A,v):
                        if not n:continue
                        q=I.mul(q,I.mul(_comb(M[i]-s[i],n,I),_pow(w,n,I)));P[i]+=n
                    yield tuple(P),q
            finally:T.close()
        for i in range(C.n):
            D=V[i]
            for s,p in D.items():
                for j in range(i+1,C.n+1):put(j,s,I.sh(p,C._literal_shift(j-i)))
                for e in C.start[i]:
                    z=I.sh(p,e.shift)
                    with closing(transitions(s,e.id))as Y:
                        for k,q in Y:put(e.end,k,I.mul(z,q))
            H.drop(unit*len(D));D.clear();L.charge()
        return I.ratio(V[-1].get(goal,0),I.mul(C.Z,den))
    finally:H.close()

def _qmul(a,b,I):
    # Exact cross cancellation before potentially wide multiply.
    x,y=a.numerator,a.denominator;z,w=b.numerator,b.denominator
    c=gcd(x,w);d=gcd(z,y)
    return I.ratio(I.mul(x//c,z//d),I.mul(y//d,w//c))

class EventFactors:
    """One actual owner of several observed capture slots. Each edge
    local ID addresses a physical slot and actual occurrence. Explicit
    independence is needed for products across different charts.
    Borrow charts/bank; owner separately charges their actual state.
    """
    def __init__(self,owner,charts,L,*,independent_slots=False,owner_certified=False):
        if owner_certified is not True or owner is None or type(independent_slots)is not bool:raise ValueError("actual complete observed event slot owner")
        self.owner=owner;self.L=L;self.I=None;self.charts=tuple(charts);self.independent=independent_slots;self.H=Arena(L);self.refs=[];self.slots={};self.valid=False
        try:
            self.H.add(len(self.charts))
            for j,C in enumerate(self.charts):
                if not isinstance(C,Chart)or C.L is not L or j and C.bank is not self.charts[0].bank or C.slot in self.slots:raise ValueError("actual distinct physical slot and same fixed source dictionary")
                C.check();self.H.add(2+2*len(C.edges));self.slots[C.slot]=j;self.refs.extend((j,e.id)for e in C.edges)
            from soft_atom_code import Int
            self.I=Int(L);self.refs=tuple(self.refs);self.valid=True
        except BaseException:self.close();raise
    def close(self):
        self.valid=False;self.refs=();self.charts=();self.slots={};self.H.close()
    def check(self):
        if not self.valid:raise ValueError("actual live event-factor owner")
        for C in self.charts:C.check()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def occurrences(self):
        self.check()
        for i,(j,e)in enumerate(self.refs):
            C=self.charts[j];x=C.edges[e]
            yield i,C.slot,C.ns,x,C.marginal(x)
    def donor(self,i):
        """Actual retained raw capture, typed namespace, exact
        occurrence offsets; caller renders complete raw output."""
        self.check()
        if type(i)is not int or not 0<=i<len(self.refs):raise ValueError("actual local event occurrence ID")
        j,e=self.refs[i];C=self.charts[j];x=C.edges[e]
        return C.slot,C.ns,C.raw,x
    def joint(self,ids,*,distinct=False):
        """Actual event-local occurrence indicator monomial.
        Duplicate physical IDs idempotent unless distinct=True."""
        self.check();D={};seen=set();H=Arena(self.L)
        try:
            for i in ids:
                if type(i)is not int or not 0<=i<len(self.refs):raise ValueError("actual offered event-local occurrence ID")
                if i in seen:
                    if distinct:return F(0)
                    continue
                H.add(2);seen.add(i);j,e=self.refs[i];D.setdefault(j,[]).append(e);self.L.charge()
            if len(D)>1 and not self.independent:raise Refused("no declared independent code-parse draws across these slots")
            z=F(1)
            for j,Q in D.items():z=_qmul(z,self.charts[j].joint(Q,distinct=distinct),self.I)
            return z
        finally:H.close()
    def count_moment(self,terms,*,distinct=False):
        """Each term (actual slot key, atom/occurrence/weighted
        feature). Arbitrary products within slot via moment, distinct
        slots only under explicit independence. No latent entity claim."""
        self.check();D={};H=Arena(self.L)
        try:
            for s,q in terms:
                if s not in self.slots:raise ValueError("actual event-owned capture slot")
                j=self.slots[s];H.add(2);D.setdefault(j,[]).append(q)
            if len(D)>1 and not self.independent:raise Refused("no declared independent code-parse draws across these slots")
            z=F(1)
            for j,Q in D.items():z=_qmul(z,moment(self.charts[j],Q,distinct=distinct),self.I)
            return z
        finally:H.close()

