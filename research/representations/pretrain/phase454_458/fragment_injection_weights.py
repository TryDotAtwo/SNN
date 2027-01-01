"""Actual causal query-fragment operation weights: direct source adapter.

The owner supplies complete prior source fragment matching IDs before
response, exact fragment-body B,D, actual query row key AFTER observed
fragment, prior uniformly sampled nonempty origin count N and observed
terminator. Conditional common terminator factor cancels. The actual
query proper mixture q=(1-g)B+gD, D=#hits/N, injects g/(N q) per hit;
all matching occurrences (including response misses) are retained.

A physical row ticket t>=0 changes only the aggregated RESPONSE anchor
reservoir, not query likelihood. Normalize positive weighted aggregate
or use precisely the prior accepted aggregate on all-zero exposure.
The source reward includes full old/other copy/detached/linked terms
from the same accepted RPT1 baseline. Owner certifies exact neutral
projection (t=1 everywhere); directed anchor overlap checked as well.

For each frame C_r=sum injection weight and N_r=sum weight*reward
relative to the accepted full response, so Q(t)/P=sum t N/sum t C.
Single tied coordinate t=p/q, other rows fixed1, with actual joint
point and all-rate upper from independent endpoint extrema, optionally
also a coupled log-affine tangent/chord. No concavity claim for this
difference of logs. Complete witnessed row menu, not all selectors.
No actual raw reader, labels, independent data, or arbitrary rate grid.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import floor,ceil
from collections import defaultdict
from heapq import heappop,heappush
from types import MappingProxyType
from relative_pointer_packet import Budget,Refusal,Row,nat
from reservoir_anchor_training import Reward,over,times
from predictive_state_operations import ticks
from causal_native_package import Reader,u,blob,finish

ZERO=(0,0)
def plus(a,b):return a[0]+b[0],a[1]+b[1]
def subtract(a,b):return a[0]-b[1],a[1]-b[0]
def cut(a,b):return a[0]-b[0],a[1]-b[1] # remove SAME endpoint records
def box(a):return F(a[0]),F(a[1])
def weight(a,x):return a[0]*x,a[1]*x
def codekey(k):return type(k)is bytes
def rate(x):
    v=F(x)
    if v<0:raise ValueError("actual nonnegative operation ticket")
    return v

@dataclass(frozen=True)
class QueryEvent:
    row:bytes # actual observed fragment bytes OR actual paid typed selector output
    B:F
    D:F
    hits:tuple # all distinct physical context nonempty fragment indices
    N:int
    terminator:int

@dataclass(frozen=True)
class Cell:
    c:tuple
    n:tuple

@dataclass(frozen=True)
class Profile:
    cells:object
    c:tuple
    n:tuple
    floor:F

@dataclass(frozen=True)
class Offer:
    row:bytes
    uses:int
    derivative:tuple # natural log-ticket at t=1; signed integer grid
    raw_upper:int # log2 ticks, all t including zero and infinity limit
    paid_upper:int # active family upper with actual physical fee lower

class Panel:
    def __init__(self,B,bits,expected,query_rate,tickets,posterior_S,source_token,old_token,*,owner_certified=False):
        if owner_certified is not True or not isinstance(B,Budget)or not nat(bits)or not nat(expected)or not nat(posterior_S)or not posterior_S or source_token is None or old_token is None:raise ValueError("actual source and accepted full response binding")
        q=F(query_rate)
        if not 0<=q<1:raise ValueError("actual proper strict old query reserve")
        self.B=B;self.bits=bits;self.S=1<<bits;self.expected=expected;self.q=q;self.tickets=tickets;self.posterior_S=posterior_S;self.source=source_token;self.old=old_token
        self.P=[];self.post=defaultdict(list);self.cells=self.frames=self.events=self.hits=0;self.valid=True;B.check(self.S)
    def close(self):
        self.P.clear();self.post.clear();self.B.release(self.cells);self.cells=0;self.valid=False
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def _grid(self,Z):
        q=floor(Z[0]*self.S),ceil(Z[1]*self.S);self.B.check(*q);return q
    def add(self,r,events,*,owner_certified=False):
        if owner_certified is not True or not self.valid or self.frames>=self.expected or not isinstance(r,Row):raise ValueError("actual same complete causal source frame")
        M={};A={};Z={};C=N=ZERO;B=self.B;tmp=0;ev=hits=0
        try:
            R=Reward(r,self.tickets,self.posterior_S,owner_certified=True)
            fl=R.floor
            if not 0<fl<=1:raise Refusal("actual positive full response reserve required")
            n0=r.lengths[0]+1 if r.lengths else 0
            for X in events:
                if not isinstance(X,QueryEvent):X=QueryEvent(*X)
                if not codekey(X.row)or not nat(X.N)or X.N!=n0 or type(X.hits)is not tuple or tuple(sorted(set(X.hits)))!=X.hits or any(not nat(j)or j>=X.N for j in X.hits)or not nat(X.terminator)or X.terminator>256:raise ValueError("actual prior uniform matching incidence")
                B.charge(1+len(X.hits));ev+=1;hits+=len(X.hits)
                b,d=F(X.B),F(X.D)
                if not 0<b<=1 or d!=(F(len(X.hits),X.N)if X.N else 0):raise ValueError("actual exact fragment body B,D and physical uniform hit law")
                if not X.hits or not self.q:continue
                z=self.q/(X.N*((1-self.q)*b+self.q*d))
                B.check(z.numerator,z.denominator)
                a=self._grid((z,z));mass=self._grid((z*len(X.hits),)*2)
                Y=(F(0),F(0))
                for j in X.hits:
                    old=A.get(j)
                    if old is None:B.take(5);tmp+=5;old=ZERO
                    A[j]=plus(old,a);B.check(*A[j])
                    v=Z.get(j)
                    if v is None:
                        v=self._grid(R.relative(0,j));Z[j]=v
                    Y=plus(Y,(F(v[0],self.S),F(v[1],self.S)))
                n=self._grid(weight(Y,z))
                k=X.row
                if k not in M:B.take(5+len(k));tmp+=5+len(k);M[k]=Cell(ZERO,ZERO)
                y=M[k];M[k]=Cell(plus(y.c,mass),plus(y.n,n));C=plus(C,mass);N=plus(N,n)
                B.check(*M[k].c,*M[k].n,*C,*N)
            B.take(3*len(r.anchors));tmp+=3*len(r.anchors);J={(f,j):(l,h)for f,j,l,h in r.anchors}
            if set(J)!={(0,j)for j in A} or bool(C[1])!=bool(A):raise ValueError("actual complete neutral origin support parity")
            if A:
                if C[0]<=0:raise Refusal("actual nonzero neutral origin mass lower")
                if N[0]>C[1] or N[1]<C[0]:raise ValueError("actual neutral full response likelihood enclosure parity")
                for j,(l,h)in A.items():
                    p,q=J[0,j]
                    if l*self.posterior_S>q*C[1] or h*self.posterior_S<p*C[0]:raise ValueError("actual neutral normalized origin enclosure parity")
            # With only one actual positive row, all finite weights keep
            # the same normalized reservoir, or the exact old fallback.
            # Retain complete frame receipt but no false source derivative.
            P=Profile(MappingProxyType(M),C,N,fl);k=len(self.P)
            n=4+len(M) # named persistent profile/row/posting cells in addition to M
            B.take(n);self.cells+=n
            # Transfer ownership of M records from temporary to persistent.
            z=sum(5+len(k)for k in M);self.cells+=z;tmp-=z
            self.P.append(P)
            if len(M)>1:
                for row in M:self.post[row].append(k)
            self.frames+=1;self.events+=ev;self.hits+=hits
        except BaseException:
            self.valid=False;raise
        finally:B.release(tmp)
    def ready(self):
        if not self.valid or self.frames!=self.expected:raise ValueError("actual complete source receipt required")
    def _log(self,z):
        if not 0<z[0]<=z[1]:raise Refusal("actual positive response ratio enclosure required")
        self.B.check(z[0].numerator,z[0].denominator,z[1].numerator,z[1].denominator)
        self.B.charge();return ticks(z[0],self.bits)[0],ticks(z[1],self.bits)[1]
    def _ratio(self,P,c,n,g):
        if not c[1]:return F(1),F(1) # actual accepted aggregate fallback
        d=over(box(n),box(c));e=times(box(g),(1/F(c[1]),1/F(c[0])))
        l=max(P.floor,d[0],1+e[0]);h=min(d[1],1+e[1])
        if l>h:raise ValueError("actual neutral projection directed interval mismatch")
        return l,h
    def point(self,t,fee=0):
        """Complete actual shared row weights; each physical row t=0
        allowed. Unseen rows are rejected. Exact same-law neutral and
        one-row frames skipped. No rate search or raw replay."""
        self.ready()
        if type(fee)is not int or any(not codekey(k)or k not in self.post for k in t):raise ValueError("actual witnessed physical row/fee")
        T={k:rate(v)for k,v in t.items()if F(v)!=1};a=b=m=0
        if T:
            z=2*sum(len(self.post[k])for k in T);self.B.take(z)
            try:
                indices=sorted({i for k in T for i in self.post[k]})
                for i in indices:
                    P=self.P[i];c=n=g=ZERO
                    for k,X in P.cells.items():
                        self.B.charge();v=T.get(k,F(1))
                        c=plus(c,weight(X.c,v));n=plus(n,weight(X.n,v));g=plus(g,times(box(subtract(X.n,X.c)),(v-1,v-1)))
                    l,h=self._log(self._ratio(P,c,n,g));a+=l;b+=h;m+=1
            finally:self.B.release(z)
        f=fee*self.S;return dict(raw=(a,b),paid=(a-f,b-f),affected=m,grid=self.S)
    def _coordinate(self,row,lo,hi):
        """Single coordinate t=p/q recast lambda=t/(1+t); closed
        endpoints include infinite rate as a limit, not a physical
        point. Because all these frames have >1 positive row, each
        affine denominator is positive on the whole closed interval."""
        a=b=U=0;same=lo==hi
        for i in self.post[row]:
            self.B.charge();P=self.P[i];X=P.cells[row];c0=cut(P.c,X.c);n0=cut(P.n,X.n);g=subtract(X.n,X.c)
            def val(v):
                if v==F(1,2):return F(1),F(1)
                c=plus(weight(c0,1-v),weight(X.c,v));n=plus(weight(n0,1-v),weight(X.n,v))
                # t-1 becomes (2 lambda - 1)/(1-lambda); both
                # numerator and denominator multiplied by 1-lambda.
                return self._ratio(P,c,n,times(box(g),(2*v-1,2*v-1)))
            x=val(lo)
            if same:
                l,h=self._log(x);a+=l;b+=h
            else:
                y=val(hi);U+=self._log((max(x[0],y[0]),max(x[1],y[1])))[1]
        return (a,b) if same else U
    def directions(self,min_fee):
        """Complete actual row roster and all-rate upper with others1.
        Positive LOWER derivative is proposal only, not exclusion.
        min_fee(key,p,q) actual monotone active physical lower for each
        rate whose reduced numerator>=p and denominator>=q."""
        self.ready();O=[]
        for k,I in self.post.items():
            d0=d1=0
            for i in I:
                self.B.charge();P=self.P[i];X=P.cells[k];d=times(box(subtract(X.n,X.c)),(1/F(P.c[1]),1/F(P.c[0])))
                l,h=self._grid(d);d0+=l;d1+=h
            U=self._coordinate(k,F(0),F(1));f=min_fee(k,0,1)
            if type(f)is not int or f<0:raise ValueError("actual valid active physical fee lower")
            O.append(Offer(k,len(I),(d0,d1),U,U-f*self.S))
        O.sort(key=lambda x:(-x.paid_upper,-x.derivative[0],x.row));return tuple(O)
    def search(self,offers,fee,min_fee,required=0,*,stop_on_witness=False,owner_certified=False):
        """Full witnessed single-row discrete source menu B&B. No
        grid: exact Farey mediants provide every reduced p/q>0.
        For Farey neighbors each interior p,q >= mediant coordinates.
        min_fee MUST be valid full active physical lower for that
        rectangle, monotone or explicit owner global lower. Neutral1
        is original model; infinity is only a limit. Returns honest
        remaining upper on a named resource refusal. required integer
        ticks (e.g. strongest competing model's paid gain gap).
        """
        self.ready()
        if owner_certified is not True or type(required)is not int or required<0 or type(stop_on_witness)is not bool or set(x.row for x in offers)!=set(self.post)or len(offers)!=len(self.post):raise ValueError("actual complete witnessed row roster and full physical fees")
        H=[];best=(0,0,None,F(1),0);retired=0;pending=max((x.paid_upper for x in offers),default=0);tested=0;serial=0
        def put(k,l,r,U):
            nonlocal serial,retired
            if U<=max(required,best[0]):retired=max(retired,U);return
            self.B.take(8);heappush(H,(-U,serial,k,l,r));serial+=1
        def lam(q):return F(q[0],sum(q))
        def bound(k,l,r):
            p,q=l[0]+r[0],l[1]+r[1];self.B.check(p,q)
            f=min_fee(k,p,q)
            if type(f)is not int or f<0:raise ValueError("actual valid rate-dependent fee lower")
            return self._coordinate(k,lam(l),lam(r))-f*self.S
        def test(k,p,q):
            nonlocal best,tested,retired
            v=F(p,q)
            if v==1:return
            f=fee(k,v)
            if type(f)is not int or f<0:raise ValueError("actual complete active physical fee")
            if f<min_fee(k,p,q):raise ValueError("actual candidate fee below certified lower")
            a,b=self._coordinate(k,lam((p,q)),lam((p,q)));a-=f*self.S;b-=f*self.S;tested+=1
            retired=max(retired,b)
            if a>best[0]:best=(a,b,k,v,f)
        complete=True;why=None
        try:
            for O in offers:
                self.B.charge()
                if O.paid_upper<=max(required,best[0]):retired=max(retired,O.paid_upper);continue
                test(O.row,0,1)
                put(O.row,(0,1),(1,0),O.paid_upper)
            pending=0
            while H:
                if -H[0][0]<=max(required,best[0])or stop_on_witness and best[0]>required:break
                U,_,k,l,r=heappop(H);self.B.release(8);pending=-U;self.B.charge();p,q=l[0]+r[0],l[1]+r[1]
                self.B.check(p,q);test(k,p,q)
                for a,b in((l,(p,q)),((p,q),r)):
                    V=bound(k,a,b);put(k,a,b,min(-U,V))
                pending=0
        except Refusal as e:complete=False;why=str(e)
        finally:
            U=max(0,best[1],retired,pending,-H[0][0]if H else 0);complete=complete and not H
            self.B.release(8*len(H));H.clear()
        return dict(best=best,upper=U,grid=self.S,tested=tested,complete=complete,goal_closed=U<=max(required,best[0]),refused=why,frames=self.frames,events=self.events,hits=self.hits,scope="complete witnessed single physical row at a time, others neutral, actual fee floor and accepted full response")

@dataclass(frozen=True)
class Model:
    """Portable IWT1 conditional injection weight overlay on actual
    accepted response provider. selector=b'' means exact raw observed
    fragment identity from inherited provider (never target). Any
    nonempty selector bytes are actual independently decoded causal
    finite-state/operation row selector. Old may contain provider;
    verify MUST identify actual selected reservoir and selector.
    """
    old:bytes
    selector:bytes
    rows:tuple # sorted unique (actual row key bytes, exact F ticket !=1)
    def __post_init__(self):
        if type(self.old)is not bytes or not self.old or type(self.selector)is not bytes or type(self.rows)is not tuple:raise ValueError("actual old/provider/selector code")
        T=tuple((k,rate(v))for k,v in self.rows if F(v)!=1)
        if any(not codekey(k)for k,v in T)or tuple(k for k,v in T)!=tuple(sorted(set(k for k,v in T))):raise ValueError("actual canonical sparse operation rows")
        object.__setattr__(self,"rows",T)
    def wire(self):
        if not self.rows:return self.old
        return b'IWT1'+blob(self.old)+blob(self.selector)+u(len(self.rows))+b''.join(blob(k)+u(v.numerator)+u(v.denominator)for k,v in self.rows)
    @classmethod
    def read(cls,w,verify,*,owner_certified=False):
        if owner_certified is not True or not callable(verify):raise ValueError("actual complete old/selector codec proof")
        R=Reader(w)
        if R.raw(4)!=b'IWT1':raise ValueError("actual active injection weight wrapper")
        old,s=R.blob(),R.blob();M=cls(old,s,tuple((R.blob(),F(R.uint(),R.uint()))for _ in range(R.uint())))
        if M.wire()==old or verify(old,s)is not True:raise ValueError("actual decoded proper causal injection law")
        finish(R,M.wire());return M
    def row_weight(self,k):
        if not codekey(k):raise ValueError("actual paid selector output")
        return dict(self.rows).get(k,F(1))
    def min_fee(self,k,p,q):
        """Exact single-row active wire floor for p',q'>=p,q.
        Additional owner state tariff, if nonzero, priced separately."""
        if self.rows or not codekey(k)or not nat(p)or not nat(q)or not q:raise ValueError("actual neutral base active ticket fee floor")
        return 8*(4+len(u(len(self.old)))+len(u(len(self.selector)))+len(self.selector)+len(u(1))+len(u(len(k)))+len(k)+len(u(p))+len(u(q)))

class Reservoir:
    """Exact rational runtime reference. Row only AFTER physically
    observed query fragment. Same accepted nonzero anchor fallback.
    Actual decoder/owner supplies prior physical origin positions."""
    def __init__(self,M):
        if not isinstance(M,Model):raise ValueError("actual decoded operation weights")
        self.weights=dict(M.rows);self.old={};self.new={}
    def inject(self,key,positions):
        t=self.weights.get(key,F(1))
        for k,v in positions:
            v=F(v)
            if v<=0:raise ValueError("actual positive injection ticket")
            self.old[k]=self.old.get(k,F(0))+v
            if t:self.new[k]=self.new.get(k,F(0))+t*v
    def normalized(self):
        A=self.new if self.new else self.old;z=sum(A.values(),F(0))
        return tuple((*k,v/z)for k,v in sorted(A.items()))if z else ()

