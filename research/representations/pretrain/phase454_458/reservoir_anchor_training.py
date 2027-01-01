"""Exact answer-trained neutral reservoir/retained origin transport.

Old accepted aggregate query anchor A_T=sum a_t, where a_t actual
positive cross-parent origin weights AFTER observed query event.
New proper retained transport BEFORE current injection:
 A_t=(1-theta_r)A_prev+theta_r T_r A_prev+a_t
 (T_r total typed map/permutation, invalid shift -> identity).
Total C=sum mass(a_t) deterministic, old query law UNCHANGED.
Neutral theta0 exact accepted aggregate posterior A_T/C all histories.

For current proper raw response head reward R(a), first insertion:
 dQ/dtheta_r = (1/C) sum_a E_r(a)[R(T_r a)-R(a)],
 E_r(a)=sum_{t:r}A_{t-1}(a)=sum_u a_u(a)*#later r uses.
Actual response mixture includes all linked/detached/uniform columns.
Only linked answer reward changes; all misses/invalid and signed
current-reward subtraction retained. Exact source shift derivative
piecewise interval/impulse atlas, no arbitrary shift grid.
Repeated same T and tied theta equivalent to age-dependent per-
injection kernel, not intrinsic order-sensitive reasoning.
For selected shared transport, exact positive Bernstein coefficients
via actual age injection paths and degree elevation O(D^2) per frame
after actual reward powers, no repeated source query replay.
Full proper raw response likelihood, actual CP/independent replay.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from math import floor,ceil,comb
from relative_pointer_packet import Row,Budget,Diff,Refusal,nat,up
from relative_pointer_matrix import Column
from predictive_state_operations import ticks
from causal_native_package import Reader,u,blob,finish

def pi(x,S):return F(x,S)
def times(A,B):
    a,b=A;c,d=B;Q=(a*c,a*d,b*c,b*d);return min(Q),max(Q)
def positive(A,B):return A[0]*B[0],A[1]*B[1]
def over(A,B):
    if B[0]<=0:raise Refusal("actual positive source denominator unresolved")
    return A[0]/B[1],A[1]/B[0]
def signed(A,c):return (A[0]*c,A[1]*c)if c>=0 else(A[1]*c,A[0]*c)

@dataclass(frozen=True)
class Injection:
    row:object # actual physical post-observed transport row, None no use
    weights:tuple # sorted distinct (field,pos,lo_int,hi_int) actual a_t
    def __post_init__(self):
        hash(self.row)
        if type(self.weights)is not tuple or any(not nat(f)or not nat(j)or not nat(l)or not nat(h)or l>h or not h for f,j,l,h in self.weights)or tuple((f,j)for f,j,l,h in self.weights)!=tuple(sorted({(f,j)for f,j,l,h in self.weights})):raise ValueError("actual positive cross-parent injection positions")

class Reward:
    """Actual accepted raw answer mixture over uniform/linked/det
    pointer experts, same strongest RPT1 hazard and old reserve.
    Conditional reward given ONE retained origin, relative to the
    unchanged underlying uniform-copy old target law."""
    def __init__(self,r,tickets,S,*,owner_certified=False):
        if owner_certified is not True or not isinstance(r,Row)or not nat(S)or not S or type(tickets)is not tuple or not tickets or any(not isinstance(c,Column)or not nat(w)or not w for c,w in tickets):raise ValueError("actual accepted response physical ticket bank")
        self.r=r;self.S=S;T=sum(w for c,w in tickets);self.link=tuple((c.offset,F(w,T))for c,w in tickets if c.kind==1);self.det=F(0);self.J={};self.cache={};self.w=tuple(F(x,S)for x in r.w)
        if r.hit_num:self.J={(f,j):F(z,r.hit_num)for f,L in r.by_field.items()for j,z in L}
        for c,w in tickets:
            if c.kind!=2 or not r.hit_num:continue
            if r.domain is None:raise ValueError("actual proper detached context domain")
            N=sum(r.lengths[f]+1 for f in r.domain)
            if not N:continue
            v=sum(max(0,r.lengths[f]+1-abs(c.offset))for f in r.domain)
            h=sum(q for(f,j),q in self.J.items()if f in r.domain and 0<=j-c.offset<=r.lengths[f])
            self.det+=F(w,T)*(h-v)/N
        self.old=self._old()
    def g(self,f,j):
        """Only linked expert signed contrast, exact raw geometry."""
        k=f,j;q=self.cache.get(k)
        if q is not None:return q
        if not nat(f)or f>=len(self.r.lengths)or not nat(j)or j>self.r.lengths[f]:raise ValueError("actual prior origin position")
        q=F(0);n=self.r.lengths[f]
        if self.r.hit_num:
            for d,w in self.link:
                p=j+d
                if 0<=p<=n:q+=w*(self.J.get((f,p),F(0))-1)
        self.cache[k]=q;return q
    def _ratio(self,g):
        z=times(self.w,g);return max(self.r.reserve,1+z[0]),1+z[1]
    def absolute(self,f,j):
        x=self.det+self.g(f,j);return self._ratio((x,x))
    def _old(self):
        a=b=self.det
        for f,j,l,h in self.r.anchors:
            x,y=signed((F(l,self.S),F(h,self.S)),self.g(f,j));a+=x;b+=y
        z=self._ratio((a,b))
        if not 0<z[0]<=z[1]:raise Refusal("actual accepted response likelihood enclosure")
        return z
    def relative(self,f,j):return over(self.absolute(f,j),self.old)
    @property
    def floor(self):return self.r.reserve/self.old[1]
    @property
    def active(self):return bool(self.link and self.w[1])

class Frame:
    """Actual chronological injection tape bound to same RPT1
    aggregate accepted source. Owner certifies EXACT same underlying
    aggregate law, not merely overlapping directed boxes (checked
    as an additional necessary parity condition). No raw extraction."""
    def __init__(self,r,events,S,posterior_S,reward,*,owner_certified=False):
        if owner_certified is not True or reward.r is not r or reward.S!=posterior_S or not nat(S)or not S:raise ValueError("actual same source anchor provider")
        self.r=r;self.events=tuple(events);self.S=S;self.reward=reward;D={};a=b=0
        for E in self.events:
            if not isinstance(E,Injection):raise ValueError("actual post-observed causal injection")
            for f,j,l,h in E.weights:
                if f>=len(r.lengths)or j>r.lengths[f]:raise ValueError("actual valid source anchor")
                x,y=D.get((f,j),(0,0));D[f,j]=(x+l,y+h);a+=l;b+=h
        if bool(D)!=bool(r.anchors)or a==0 and b:raise Refusal("actual normalized nonzero origin lower unresolved")
        R={(f,j):(l,h)for f,j,l,h in r.anchors}
        if set(D)!=set(R):raise ValueError("actual injection/aggregate support mismatch")
        for k,(l,h)in D.items():
            p,q=R[k]
            if l*posterior_S>q*b or h*posterior_S<p*a:raise ValueError("actual injection/aggregate posterior enclosure mismatch")
        self.C=(a,b);self.A=D

@dataclass(frozen=True)
class Plateau:
    row:object
    low:int
    high:int
    representative:int
    derivative:tuple # signed natural derivative integer grid at theta0

class Atlas:
    """Exact one-pass all-use neutral response derivative over actual
    source contexts and pure typed same-field valid shift operations.
    Piecewise integer shift plateaus from actual validity bounds and
    hit impulses. Same derivative plateau need NOT same finite law."""
    def __init__(self,B,bits,expected,source_token,old_token,*,owner_certified=False):
        if owner_certified is not True or not nat(bits)or not nat(expected)or source_token is None or old_token is None:raise ValueError("actual complete source/old accepted response binding")
        self.B=B;self.bits=bits;self.S=1<<bits;self.expected=expected;self.source=source_token;self.old=old_token;self.rows={};self.n=0;self.terms=0;self.valid=True
    def close(self):
        for D in self.rows.values():D.close()
        self.rows.clear();self.valid=False
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def _q(self,z):
        a,b=z;Q=(floor(a*self.S),ceil(b*self.S));self.B.check(*Q);return Q
    def add(self,Fm,*,owner_certified=False):
        if owner_certified is not True or not self.valid or self.n>=self.expected or not isinstance(Fm,Frame):raise ValueError("actual complete causal source frame")
        B=self.B;R=Fm.reward;a,b=Fm.C;self.n+=1
        if not b or not R.link or not R.w[1]:return
        E={};later=defaultdict(int);cells=0
        try:
            # Reverse exact tied exposure: each injection contributes
            # to every LATER use of same row, never current event.
            for X in reversed(Fm.events):
                for f,j,l,h in X.weights:
                    for r,k in later.items():
                        B.charge();q=(r,f,j)
                        if q not in E:B.take(3);cells+=3;E[q]=(0,0)
                        x,y=E[q];E[q]=(x+k*l,y+k*h)
                if X.row is not None:later[X.row]+=1
            for(r,f,j),(l,h)in E.items():
                B.charge();c=over(positive((F(l,b),F(h,a)),R.w),R.old);n=Fm.r.lengths[f]
                D=self.rows.get(r)
                if D is None:D=Diff(B,2);self.rows[r]=D
                def add(lo,hi,x):
                    if lo>hi or not x:return
                    D.interval(lo,hi,self._q(signed(c,x)));self.terms+=1
                # Pure shift invalid destination -> identity, so
                # subtract old reward only on VALID transport range.
                add(-j,n-j,-R.g(f,j))
                for d,w in R.link:
                    B.charge();lo=max(0,-d);hi=min(n,n-d)
                    add(lo-j,hi-j,-w)
                    for s,z in Fm.r.by_field.get(f,()):
                        B.charge();p=s-d
                        if 0<=p<=n:add(p-j,p-j,w*F(z,Fm.r.hit_num))
        except BaseException:self.valid=False;raise
        finally:B.release(cells)
    def plateaus(self):
        if not self.valid or self.n!=self.expected:raise ValueError("actual complete source only")
        O=[]
        for r,D in self.rows.items():
            K=sorted(D.D);l=h=0
            for p,q in zip(K,K[1:]):
                self.B.charge();a,b=D.D[p];l+=a;h+=b
                if not l<=h:raise AssertionError("actual signed same-side interval ledger")
                # Identity d=0 exact derivative0; do not mistake
                # independent directed rounding for evidence.
                for x,y in((p,min(q-1,-1)),(max(p,1),q-1)):
                    if x>y:continue
                    z=y if y<0 else x
                    O.append(Plateau(r,x,y,z,(l,h)))
            if K:
                a,b=D.D[K[-1]]
                if l+a or h+b:raise AssertionError("actual finite transport interval ledger must close")
        return tuple(sorted(O,key=lambda x:(-x.derivative[0],abs(x.representative),x.representative,repr(x.row))))

def shifted(r,f,j,d):
    k=j+d
    return(f,k)if 0<=k<=r.lengths[f]else(f,j)

@dataclass(frozen=True)
class Coeff:
    lo:tuple
    hi:tuple
    floor:F

def coefficients(Fm,row,d,bits,B,*,mode="retained",owner_certified=False):
    """Exact directed positive Bernstein response likelihood vector
    for ONE shared row shift and arbitrary theta. mode once applies
    same T once to final aggregate (equals once each injection).
    Actual all repeated shift ages, neutral constant exact1.
    """
    if owner_certified is not True or not isinstance(Fm,Frame)or type(d)is not int or not nat(bits)or mode not in("retained","once"):raise ValueError("actual shared transport")
    S=1<<bits;R=Fm.reward;a,b=Fm.C
    if not b or not R.active or not d:return Coeff((S,),(S,),F(1))
    ages=[];n=0
    for X in reversed(Fm.events):
        ages.append(1 if mode=="once"else n)
        if X.row==row:n+=1
    D=max((m for X,m in zip(reversed(Fm.events),ages)if X.weights),default=0)
    if not D:return Coeff((S,),(S,),F(1))
    H=(D+1)*(D+2)+4*(D+1);B.take(H);V=[None]*(D+1);cache={};used=0
    try:
        def reward(f,j):
            nonlocal used
            k=f,j;q=cache.get(k)
            if q is None:
                l,h=R.relative(f,j);q=floor(l*S),ceil(h*S);B.check(*q);B.take(3);used+=3;cache[k]=q
            return q
        for X,m in zip(reversed(Fm.events),ages):
            if not X.weights:continue
            if V[m] is None:V[m]=([0]*(m+1),[0]*(m+1))
            L,U=V[m]
            for f,j,l,h in X.weights:
                for k in range(m+1):
                    B.charge();x,y=reward(f,j);L[k]+=l*x;U[k]+=h*y;B.check(L[k],U[k])
                    f,j=shifted(Fm.r,f,j,d)
        lo=[0];hi=[0]
        for m in range(D+1):
            B.charge(m+1)
            if m:
                # Positive exact degree elevation from m-1 to m.
                lo=[((m-j)*(lo[j]if j<m else 0)+j*(lo[j-1]if j else 0))//m for j in range(m+1)]
                hi=[up((m-j)*(hi[j]if j<m else 0)+j*(hi[j-1]if j else 0),m)for j in range(m+1)]
            if V[m] is not None:
                l,h=V[m]
                lo=[x+y//b for x,y in zip(lo,l)]
                hi=[x+up(y,a)for x,y in zip(hi,h)]
            B.check(*lo,*hi)
        if not lo[0]<=S<=hi[0]:raise ArithmeticError("actual neutral aggregate response parity")
        lo[0]=hi[0]=S
        # Every complete Bernstein coefficient is a positive mixture
        # of proper response rewards over all injected mass.
        f=floor(R.floor*S);lo=[max(f,x)for x in lo]
        if any(not 0<=x<=y for x,y in zip(lo,hi)):raise ArithmeticError("actual positive response coefficient enclosure")
        return Coeff(tuple(lo),tuple(hi),R.floor)
    finally:B.release(H+used)

def _eval(C,t,B):
    t=F(t);d=len(C.lo)-1;a,b=t.numerator,t.denominator;v=b-a
    Q=0;R=0
    for j,(x,y)in enumerate(zip(C.lo,C.hi)):
        B.charge();z=comb(d,j)*a**j*v**(d-j);Q+=z*x;R+=z*y;B.check(Q,R)
    z=b**d;B.check(z);return Q,R,z

def _split(C,t,B):
    """Upper grid Bernstein subdivision, same positive coefficients."""
    t=F(t);a,b=t.numerator,t.denominator;B.check(a,b);V=list(C);L=[V[0]];R=[V[-1]]
    while len(V)>1:
        B.charge(len(V)-1);V=[up((b-a)*x+a*y,b)for x,y in zip(V,V[1:])];B.check(*V);L.append(V[0]);R.append(V[-1])
    return tuple(L),tuple(reversed(R))

class CoeffPanel:
    """Complete selected repeated-transport all-rate upper and finite
    exact directed source points. No hidden raw/data provider.
    """
    def __init__(self,B,bits,expected,source_token,old_token,*,owner_certified=False):
        if owner_certified is not True or not nat(bits)or not nat(expected)or source_token is None or old_token is None:raise ValueError("actual complete source coefficient scope")
        self.B=B;self.bits=bits;self.S=1<<bits;self.expected=expected;self.source=source_token;self.old=old_token;self.C=[];self.cells=0;self.valid=True
    def close(self):self.C.clear();self.B.release(self.cells);self.cells=0;self.valid=False
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def add(self,C):
        if not self.valid or len(self.C)>=self.expected or not isinstance(C,Coeff)or len(C.lo)!=len(C.hi)or not C.lo or C.lo[0]!=self.S or C.hi[0]!=self.S or any(not nat(a)or not nat(b)or a>b for a,b in zip(C.lo,C.hi))or not 0<=C.floor<=1:raise ValueError("actual complete positive neutral coefficient")
        n=2*len(C.lo)+1;self.B.take(n);self.cells+=n;self.C.append(C)
    def ready(self):
        if not self.valid or len(self.C)!=self.expected:raise ValueError("actual complete source only")
    def derivative(self):
        self.ready();a=b=0
        for C in self.C:
            d=len(C.lo)-1
            if d:a+=d*(C.lo[1]-self.S);b+=d*(C.hi[1]-self.S)
        return a,b
    def point(self,t,logbits):
        self.ready();t=F(t)
        if not 0<=t<=1 or not nat(logbits):raise ValueError("actual proper transport rate")
        if not t:return 0,0
        a=b=0
        for C in self.C:
            l,h,d=_eval(C,t,self.B);x=max(C.floor,F(l,d*self.S));y=F(h,d*self.S)
            if not 0<x<=y:raise Refusal("actual positive old response reserve")
            a+=ticks(x,logbits)[0];b+=ticks(y,logbits)[1]
        return a,b
    def upper(self,l,h,logbits):
        self.ready();l,h=F(l),F(h)
        if not 0<=l<=h<=1 or not nat(logbits):raise ValueError("actual shared rate box")
        if l==h:return self.point(l,logbits)[1]
        z=0
        for C in self.C:
            V=C.hi
            if h<1:V=_split(V,h,self.B)[0]
            if l:V=_split(V,l/h,self.B)[1]
            q=F(max(V),self.S);z+=ticks(q,logbits)[1]
        return z

def step(A,injection,lengths,d,t):
    """Exact proper runtime reservoir update on actual positive
    rational origin weights, after observing raw query event, before
    adding its actual cross-parent injection. No target response."""
    t=F(t)
    if not 0<=t<=1 or type(d)is not int:raise ValueError("actual transport ticket")
    D={}
    def add(k,x):
        if x:D[k]=D.get(k,F(0))+x
    for(f,j),x in A.items():
        x=F(x);k=j+d
        if not nat(f)or f>=len(lengths)or not nat(j)or j>lengths[f]or x<0:raise ValueError("actual prior origin")
        if 0<=k<=lengths[f]and k!=j:add((f,j),(1-t)*x);add((f,k),t*x)
        else:add((f,j),x)
    for(f,j),x in injection.items():
        if not nat(f)or f>=len(lengths)or not nat(j)or j>lengths[f]or F(x)<0:raise ValueError("actual post-observed injection")
        add((f,j),F(x))
    return D

@dataclass(frozen=True)
class TransportCode:
    old:bytes # actual accepted full response model
    provider:bytes # actual per-query injection provider descriptor
    selector:bytes # actual causal row/event operation selector
    offset:int
    rate:F
    mode:int=0 # retained0, one final aggregate transport1
    def __post_init__(self):
        if type(self.old)is not bytes or not self.old or type(self.provider)is not bytes or type(self.selector)is not bytes or type(self.offset)is not int or type(self.mode)is not int or self.mode not in(0,1)or not 0<=F(self.rate)<=1:raise ValueError("actual proper shared reservoir operation")
        object.__setattr__(self,"rate",F(self.rate))
        if self.offset and self.rate and(not self.provider or not self.selector):raise ValueError("actual paid causal injection and operation selector")
    def wire(self):
        if not self.offset or not self.rate:return self.old
        d=2*self.offset if self.offset>=0 else -2*self.offset-1
        return b'RVA1'+blob(self.old)+blob(self.provider)+blob(self.selector)+bytes((self.mode,))+u(d)+u(self.rate.numerator)+u(self.rate.denominator)
    @classmethod
    def read(cls,w,verify,*,owner_certified=False):
        if owner_certified is not True or not callable(verify):raise ValueError("actual complete old/proper causal provider/selector decode")
        R=Reader(w)
        if R.raw(4)!=b'RVA1':raise ValueError("actual active reservoir wrapper")
        old,p,s=R.blob(),R.blob(),R.blob();m=R.raw(1)[0];d=R.uint();x=d//2 if not d&1 else -(d//2)-1;M=cls(old,p,s,x,F(R.uint(),R.uint()),m)
        if M.wire()==old or verify(old,p,s,m)is not True:raise ValueError("actual active decoded reservoir law")
        finish(R,M.wire());return M

