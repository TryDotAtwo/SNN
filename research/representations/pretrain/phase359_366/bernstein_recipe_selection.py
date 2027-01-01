"""Exact all-rate paid selector for general shared positive donor weights.

Actual fixed accepted mixture and complete prior recipe assignment
support. For a single shared rate 0<=lambda<1 each arbitrary-arity
assignment weight is prod_s ((1-lambda)+lambda*f_s(value)), f_s>=0.
Per-recipe H,N are positive same-degree Bernstein polynomials. Empty
recipe is exactly unchanged old fallback. B is the actual strongest
ACCEPTED complete target interval (not a target leak or original
base law); new ratio=1 + (sum alpha_j*(H_j/N_j-H_j(0)/N_j(0)))/B.

Compile all active recipe ratios per event to ONE common positive P/Q
when admitted (shared lambda preserved). Bernstein restriction by
positive de Casteljau, ratio coefficient hull exact on whole box.
Independent recipe hull fallback same-law upper if product not admitted.
Exact directed point with COMMON B endpoints, actual full CP price.

Stern-Brocot open cells: Farey-neighbor endpoints a/b,c/d, mediant
(a+c)/(b+d) is the componentwise minimum positive numerator and
denominator over every interior reduced rational. Actual physical
ULEB-rate tariff can therefore strengthen certification if owner
proves all other active CP fields fixed/monotone. No arbitrary grid;
only split open paid decision. Keep explicit unresolved frontier and
point interval on refusal. No raw loader/model acceptance claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappush,heappop
from math import comb
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from prequential_group_evidence import REFUSALS


def exact(x):
    if type(x)is not int and not isinstance(x,F):raise ValueError('actual rational positive Bernstein coefficient')
    return F(x)

@dataclass(frozen=True)
class Term:
    h:tuple
    n:tuple
    normalized:bool=False # False: coefficient on x^k(1-x)^(d-k), no binomial
    def __post_init__(self):
        h,n=tuple(map(exact,self.h)),tuple(map(exact,self.n))
        if type(self.normalized)is not bool or len(h)!=len(n)or any(not 0<=a<=b for a,b in zip(h,n))or any(n)and not n[0]:raise ValueError('actual nonnegative same-support donor coefficients and positive neutral count')
        object.__setattr__(self,'h',h);object.__setattr__(self,'n',n)
    @property
    def active(self):return bool(self.n and self.n[0])

@dataclass(frozen=True)
class Event:
    B:tuple # strongest accepted complete target interval
    terms:tuple

@dataclass(frozen=True)
class Ratio:
    P:tuple # normalized Bernstein coefficients, same degree
    Q:tuple

@dataclass(frozen=True)
class Row:
    B:tuple
    baseline:F
    terms:tuple # (actual recipe weight,Ratio) active only
    merged:object # joint weighted dynamic Ratio or None same-law upper fallback

@dataclass(frozen=True)
class Point:
    rate:F
    cp:bytes
    raw:tuple
    paid:tuple


class Algebra:
    def __init__(self,L,W,G):self.L=L;self.W=W;self.G=G
    def _charge(self,n=1):self.W.charge(n,kind='actual positive Bernstein coefficient arithmetic');self.G.charge(n)
    def norm(self,P):
        d=len(P)-1;R=[];z=1
        for i,x in enumerate(P):
            self._charge();R.append(self.L.qdiv(x,z))
            if i<d:z=self.L.mul(z,d-i)//(i+1)
        return tuple(R)
    def power(self,P):
        d=len(P)-1;R=[];z=1
        for i,x in enumerate(P):
            self._charge();R.append(self.L.qmul(x,z))
            if i<d:z=self.L.mul(z,d-i)//(i+1)
        return tuple(R)
    def multiply(self,A,B):
        if not A or not B:raise ValueError('actual nonempty same-degree Bernstein product')
        H=Arena(self.G);L=self.L
        try:
            H.add(len(A)+len(B)-1);R=[F(0)]*(len(A)+len(B)-1)
            for i,a in enumerate(A):
                for j,b in enumerate(B):
                    self._charge()
                    if a and b:R[i+j]=L.qadd(R[i+j],L.qmul(a,b))
            return tuple(R)
        finally:H.close()
    def mix(self,A,B,k):return self.L.qadd(self.L.qmul(1-k,A),self.L.qmul(k,B))
    def evaluate(self,A,x):
        H=Arena(self.G)
        try:
            H.add(len(A));V=list(A)
            for n in range(len(V)-1,0,-1):
                for j in range(n):self._charge();V[j]=self.mix(V[j],V[j+1],x)
            return V[0]
        finally:H.close()
    def split(self,A,x):
        H=Arena(self.G)
        try:
            H.add(3*len(A));V=list(A);L=[V[0]];R=[V[-1]]
            for n in range(len(V)-1,0,-1):
                for j in range(n):self._charge();V[j]=self.mix(V[j],V[j+1],x)
                L.append(V[0]);R.append(V[n-1])
            return tuple(L),tuple(reversed(R))
        finally:H.close()
    def restrict(self,A,a,b):
        if a==b:
            z=self.evaluate(A,a);return (z,)*len(A)
        if a:
            _,A=self.split(A,a);b=self.L.qdiv(b-a,1-a)
        if b<1:A,_=self.split(A,b)
        return A
    def hull(self,R,a,b):
        P=self.restrict(R.P,a,b);Q=self.restrict(R.Q,a,b);lo=hi=None
        for p,q in zip(P,Q):
            self._charge()
            if not q:
                if p:raise ArithmeticError('actual same-support positive Bernstein ratio coefficients')
                continue
            z=self.L.qdiv(p,q);lo=z if lo is None else min(lo,z);hi=z if hi is None else max(hi,z)
        if lo is None:raise Refused('actual positive open-cell denominator unresolved')
        return lo,hi
    def ratio(self,R,x):
        q=self.evaluate(R.Q,x)
        if not q:raise Refused('actual strict baseline assignment reserve denominator')
        return self.L.qdiv(self.evaluate(R.P,x),q)
    def merge(self,T):
        """All recipes share lambda. Convert normalized=>non-binomial
        basis, multiply positive denominators only once per product,
        sum positive hit terms, normalize back. Same actual ratio.
        """
        if not T:return Ratio((F(0),),(F(1),))
        L=self.L;H=Arena(self.G)
        try:
            count=sum(len(r.Q)-1 for p,r in T)+1;H.add(4*(len(T)+1)*count)
            A=tuple((p,self.power(r.P),self.power(r.Q))for p,r in T);P=[(F(1),)];S=[None]*(len(A)+1);S[-1]=(F(1),)
            for p,h,n in A:P.append(self.multiply(P[-1],n))
            for j in range(len(A)-1,-1,-1):S[j]=self.multiply(A[j][2],S[j+1])
            V=[F(0)]*len(P[-1])
            for j,(p,h,n)in enumerate(A):
                z=self.multiply(self.multiply(h,P[j]),S[j+1]);self._charge(len(z))
                for k,x in enumerate(z):V[k]=L.qadd(V[k],L.qmul(p,x))
            return Ratio(self.norm(tuple(V)),self.norm(P[-1]))
        finally:H.close()


def mediant(a,b):
    a,b=map(F,(a,b))
    if not 0<=a<b<=1 or b.numerator*a.denominator-a.numerator*b.denominator!=1:raise ValueError('actual Farey-neighbor open cell')
    return F(a.numerator+b.numerator,a.denominator+b.denominator)


class Panel:
    def __init__(self,events,weights,graph_limits,arithmetic_limits,W,*,source_token,old_token,expected,bits,owner_certified=False,merge=True):
        if owner_certified is not True or source_token is None or old_token is None or type(expected)is not int or expected<1 or arithmetic_limits.log_bits!=bits or type(merge)is not bool:raise ValueError('actual complete accepted query mixture receipt')
        w=tuple(map(exact,weights))
        if len(w)<2 or min(w)<=0:raise ValueError('actual fixed positive old and recipe weights')
        self.L=arithmetic_limits;self.G=graph_limits;self.W=W;self.A=Algebra(arithmetic_limits,W,graph_limits);self.H=Arena(graph_limits);self.bits=bits;self.S=1<<bits;self.source_token=source_token;self.old_token=old_token;self.expected=expected;self.rows=[];self.valid=False;self.merge_refusals=0;self.weights=w
        try:
            z=self.L.qsum(w);p=tuple(self.L.qdiv(x,z)for x in w[1:])
            for e in events:
                if len(self.rows)>=expected or not isinstance(e,Event)or len(e.terms)!=len(p)or any(not isinstance(t,Term)for t in e.terms):raise ValueError('actual complete positive donor source frame')
                B=self.L.pair(e.B);T=[];d=F(0)
                for v,t in zip(p,e.terms):
                    if not t.active:continue
                    self.H.add(3+2*len(t.n));R=Ratio(t.h,t.n)if t.normalized else Ratio(self.A.norm(t.h),self.A.norm(t.n));T.append((v,R));d=self.L.qadd(d,self.L.qmul(v,self.L.qdiv(R.P[0],R.Q[0])))
                # Actual accepted old reserve is strictly positive.
                # Upper endpoint must be above exact dynamic baseline.
                if d>=B[1]:raise ValueError('actual accepted old target inconsistent with complete donor counts/weights')
                T=tuple(T);R=None
                if merge:
                    try:
                        R=self.A.merge(T);self.H.add(2*len(R.Q)+1)
                    except REFUSALS:
                        self.merge_refusals+=1;R=None
                self.H.add(4);self.rows.append(Row(B,d,T,R));self.G.charge()
            if len(self.rows)!=expected:raise ValueError('actual complete source extent')
            self.rows=tuple(self.rows);self.valid=True
        except BaseException:self.close();raise
    def close(self):self.valid=False;self.rows=();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def _delta(self,r,x):
        A=self.A;L=self.L;z=A.ratio(r.merged,x)if r.merged is not None else L.qsum(L.qmul(p,A.ratio(q,x))for p,q in r.terms)
        return L.qsub(z,r.baseline)
    def _hull(self,r,a,b):
        if r.merged is not None:return self.A.hull(r.merged,a,b)
        L=self.L;lo=hi=F(0)
        for p,R in r.terms:
            l,u=self.A.hull(R,a,b);lo=L.qadd(lo,L.qmul(p,l));hi=L.qadd(hi,L.qmul(p,u))
        return lo,hi
    def _ratio_box(self,r,x,y):
        L=self.L;l,u=r.B
        a=L.qadd(1,L.qdiv(x,l if x<0 else u));b=L.qadd(1,L.qdiv(y,u if y<0 else l))
        if b<=0:raise ArithmeticError('actual positive accepted-old relative complete law')
        return a,b
    def point(self,x):
        x=exact(x)
        if not self.valid or not 0<=x<1:raise ValueError('actual proper strict baseline assignment reserve')
        if not x:return 0,0
        lo=hi=0;known=True
        for r in self.rows:
            self.G.charge();d=self._delta(r,x);a,b=self._ratio_box(r,d,d)
            if a<=0:known=False
            elif known:lo+=self.L.log(a)[0]
            hi+=self.L.log(b)[1]
        return lo if known else None,hi
    def upper(self,a,b):
        a,b=map(exact,(a,b))
        if not self.valid or not 0<=a<b<=1:raise ValueError('actual positive open rate interval')
        U=0;L=self.L
        for r in self.rows:
            self.G.charge();l,u=self._hull(r,a,b);q,v=self._ratio_box(r,L.qsub(l,r.baseline),L.qsub(u,r.baseline));U+=L.log(v)[1]
        return U
    def search(self,base,price,*,fee_floor=None,required=0,decision=True):
        """Actual active-only paid optimization. price(λ) returns full
        candidate CP bytes (or None if unavailable), not a proxy fee.
        fee_floor(a,b,m)->certified min CP bytes over OPEN cell; if
        actual outer code length monotone in rational numerator and
        denominator and all other active fields fixed, m=mediant is
        exact cheapest rate. No such proof => conservative zero bytes.
        Neutral λ0 exact old, λ1 not deployed. required directed ticks.
        """
        if not self.valid or type(base)is not bytes or not callable(price)or fee_floor is not None and not callable(fee_floor)or type(required)is not int or type(decision)is not bool:raise ValueError('actual full paid source selector')
        H=Arena(self.G);Q=[];serial=0;best=None;retired=None;pending=None;initial=None;reason=None;boxes=points=excluded=0;uncertain_points=0
        def retire(u):
            nonlocal retired
            retired=u if retired is None else max(retired,u)
        def bound(a,b):
            nonlocal boxes
            m=mediant(a,b);f=0 if fee_floor is None else fee_floor(a,b,m)
            if type(f)is not int or f<0:raise ValueError('actual complete active CP byte lower')
            u=self.upper(a,b)-8*self.S*(f-len(base));boxes+=1
            return u,m
        def push(a,b,u,m):
            nonlocal serial
            H.add(5);heappush(Q,(-u,serial,a,b,m));serial+=1
        try:
            a,b=F(0),F(1);u,m=bound(a,b);initial=u;push(a,b,u,m)
            while Q:
                k,_,a,b,m=heappop(Q);H.drop(5);u=-k;pending=u;goal=required if best is None else max(required,best.paid[0])
                if u<=goal:retire(u);excluded+=1;pending=None;continue
                cp=price(m)
                if cp is None:
                    # Unknown point physical price/law not excluded.
                    retire(u);uncertain_points+=1
                else:
                    if type(cp)is not bytes:raise ValueError('actual full candidate checkpoint bytes')
                    l,h=self.point(m);f=8*self.S*(len(cp)-len(base));p=None if l is None else l-f;v=min(u,h-f);points+=1
                    if p is not None and p>v:raise ArithmeticError('actual paid point contradicts certified physical/box upper')
                    retire(v)
                    if p is not None and (best is None or p>best.paid[0]):best=Point(m,cp,(l,h),(p,h-f))
                    elif p is None:uncertain_points+=1
                    if decision and p is not None and p>required:break
                # Only remove parent after both child upper bounds
                # ready. Exact mediant point handled independently.
                V=[]
                for c,d in((a,m),(m,b)):
                    z,x=bound(c,d);V.append((c,d,min(u,z),x))
                for c,d,z,x in V:push(c,d,z,x)
                pending=None
        except REFUSALS as e:reason=type(e).__name__+': '+str(e)
        finally:
            U=max((x for x in(retired,pending,-Q[0][0]if Q else None,best.paid[0]if best is not None else None)if x is not None),default=initial);left=len(Q);H.close()
        decision_done=best is not None and best.paid[0]>required or U is not None and U<=required
        return dict(best=best,active_paid_upper=U,whole_family_paid_upper=None if U is None else max(0,U),decision_complete=decision_done,point_count=points,box_count=boxes,excluded_boxes=excluded,unresolved_cells=left+int(pending is not None),uncertain_points=uncertain_points,reason=reason,source_token=self.source_token,old_token=self.old_token,scope='fixed complete accepted recipe support/weights, shared nonnegative feature weighting, strict baseline reserve rational rate')
    def geometry(self):
        if not self.valid:raise ValueError('actual complete accepted query source panel')
        return dict(events=len(self.rows),joint=sum(r.merged is not None for r in self.rows),independent_fallback=sum(r.merged is None for r in self.rows),merge_refusals=self.merge_refusals,max_joint_degree=max((len(r.merged.Q)-1 for r in self.rows if r.merged is not None),default=0))
