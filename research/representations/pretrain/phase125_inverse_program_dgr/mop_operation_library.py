"""MOL1: joint causal MOP operation library, one proper awake-head law.

Each actual Body is the existing MOP1 grammar; only independent capture/
writer routes share state when their guard, key and writer are identical.
The observed source state is gate-independent. At each byte the old
positive PST law and available point cursors share one integer-ticket
normalizer. No sum of isolated scores. Exact packed source response
profiles, finite rational offer-domain B&B, actual inline/shared codec,
optional earlier saturation/closure certificate, and streamed decoded
replay. Unknown structures/rates/unfinished routes are unresolved.
"""
from dataclasses import dataclass
from array import array
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import zip_longest
from math import lcm
from heapq import heappop,heappush
from bisect import bisect_right
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Model as PST,Refused,ticks
from pst_memory_bridge import Gate
from pst_structured_memory_model import (Body,Expr,KeySpec,Model as Single,guard_wire,guard_read,
    boundary,event,INVALID,start_cursor,advance_cursor)


def _body(x):
    return Body(x.guard,x.expr,x.key,x.writer,Gate(1,1))

def _route(B):
    g=blob(guard_wire(B.guard));k=b'' if B.key is None else B.key.wire()+bytes((B.writer,))
    return g+bytes((B.key is not None,))+k,g+k

def _route_read(w):
    R=Code(w);g=guard_read(R.blob());f=R.raw(1)[0]
    if f not in (0,1):raise ValueError('MOL route flag')
    k=KeySpec.read(R) if f else None;wr=R.raw(1)[0] if f else None
    if R.i!=len(R.z):raise ValueError('MOL route trailing bytes')
    return g,k,wr

def _blen(x):return len(u(len(x)))+len(x)

def _canonical(A):
    A=tuple(sorted(((_body(B),F(r))for B,r in A if r),key=lambda q:q[0].structural()))
    if any(r<=0 for B,r in A) or len({B.structural()for B,r in A})!=len(A):raise ValueError('unique actual body and positive odds')
    return A

def _tickets(A):
    b=1
    for B,r in A:b=lcm(b,r.denominator)
    return b,tuple(int(r*b)for B,r in A)

def _layout(old,A,emit=False):
    """Exact canonical physical bytes, no compression proxy. Use actual
    singleton MOP1/OFF controls. Same ratios have primitive common b."""
    A=_canonical(A)
    if not A:return old if emit else len(old)
    b,aa=_tickets(A)
    if len(A)==1:
        B=A[0][0];z=B.structural()+Gate(b,aa[0]).wire()
        return b'MOP1'+blob(old)+z if emit else 4+_blen(old)+len(z)
    W=tuple(B.structural()for B,r in A);R=tuple(_route(B)[0]for B,r in A);E=tuple(B.expr.wire()for B,r in A)
    RR=tuple(sorted(set(R)));EE=tuple(sorted(set(E)));ri={w:i for i,w in enumerate(RR)};ei={w:i for i,w in enumerate(EE)}
    header=4+_blen(old)+len(u(b))+1
    z0=len(u(len(A)))+sum(_blen(w)+len(u(a))for w,a in zip(W,aa))
    z1=len(u(len(RR)))+sum(map(_blen,RR))+len(u(len(EE)))+sum(map(_blen,EE))+len(u(len(A)))+sum(len(u(ri[r]))+len(u(ei[e]))+len(u(a))for r,e,a in zip(R,E,aa))
    if not emit:return header+min(z0,z1)
    h=b'MOL1'+blob(old)+u(b)
    if z0<=z1:z=h+b'\0'+u(len(A))+b''.join(blob(w)+u(a)for w,a in zip(W,aa))
    else:z=h+b'\1'+u(len(RR))+b''.join(map(blob,RR))+u(len(EE))+b''.join(map(blob,EE))+u(len(A))+b''.join(u(ri[r])+u(ei[e])+u(a)for r,e,a in zip(R,E,aa))
    if len(z)!=header+min(z0,z1):raise AssertionError('actual library layout tariff')
    return z

def pack(old,A):return _layout(old,A,True)
def size(old,A):return _layout(old,A,False)

class Model:
    def __init__(self,old,A):
        self.old_cp=old;self.M=PST.read(old);self.arms=_canonical(A)
        if self.M.wire()!=old:raise ValueError('canonical actual old PST CP')
        self.b,self.aa=_tickets(self.arms)
    def wire(self):return pack(self.old_cp,self.arms)
    @classmethod
    def read(cls,w):
        if w.startswith(b'MOP1'):
            M=Single.read(w);X=cls(M.old_cp,((_body(M.body),F(M.body.gate.a,M.body.gate.b)),))
            if X.wire()!=w:raise ValueError('actual singleton library codec')
            return X
        if not w.startswith(b'MOL1'):return cls(w,())
        R=Code(w);R.raw(4);old=R.blob();b=R.uint();m=R.raw(1)[0]
        if b<=0 or m not in (0,1):raise ValueError('actual positive reserve/layout')
        A=[]
        if m==0:
            for _ in range(R.uint()):A.append((Body.read(R.blob()+Gate(1,1).wire()),F(R.uint(),b)))
        else:
            U=tuple(_route_read(R.blob())for _ in range(R.uint()));V=tuple(Expr.read(R.blob())for _ in range(R.uint()))
            for _ in range(R.uint()):
                i,j=R.uint(),R.uint();index(i,len(U));index(j,len(V));g,k,wr=U[i]
                A.append((Body(g,V[j],k,wr,Gate(1,1)),F(R.uint(),b)))
        X=cls(old,A);finish(R,X.wire());return X
    def reader(self):return Online(self)

class RouteState:
    def __init__(self,B,arms):
        self.B=B;self.arms=arms;self.cap=bytearray();self.prev=None;self.prevkey=INVALID;self.D={}
    def advance(self,c,E,C,A):
        B=self.B;self.cap.append(c)
        if not boundary(B.guard,E):return
        w=bytes(self.cap);v=self.prev
        if B.expr.uses_get:
            k=B.key.key(w,E);K=(k,self.prevkey)[B.writer>>1];value=(w,v)[B.writer&1]
            if K!=INVALID and value is not None:self.D[K]=value
            def lookup(x):return self.D.get(B.key.key(x,E))
            self.prevkey=k
        else:lookup=lambda x:None
        for j in self.arms:C[j]=start_cursor(A[j][0].expr.run(w,v,lookup))
        self.prev=w;self.cap.clear()

class Online:
    """Actual decoded portable byte law; shared route state only under
    structural identity. Cross-route shared mutable effects are NOT
    part of this independent shadow architecture."""
    def __init__(self,M):self.model=M;self.old=M.M.reader();self.reset()
    def reset(self):
        self.old.reset();A=self.model.arms;D=defaultdict(list)
        for j,(B,r) in enumerate(A):D[_route(B)[0]].append(j)
        self.routes=[RouteState(A[J[0]][0],tuple(J))for J in D.values()];self.C=[None]*len(A);self.failed=False
    def _heads(self):
        if self.failed:raise RuntimeError('reader invalid after refused advance; reset/replay')
        H=Counter()
        for a,c in zip(self.model.aa,self.C):
            if c is not None:H[c[0][c[1]]]+=a
        return H,self.model.b+sum(H.values())
    def law(self):
        H,z=self._heads();b=self.model.b;P=self.old.law()+(F(0),)
        return tuple((b*p+H.get(j,0))/z for j,p in enumerate(P))
    def greedy(self):
        L=self.law();return min(range(256),key=lambda i:(-L[i],i))
    def observe(self,y):
        index(y,256);H,z=self._heads();A=self.model.arms
        E=event(self.model.M,self.old.s,self.old.B.leaf(self.old.h),y)
        try:
            p=self.old.observe(y);p=(self.model.b*p+H.get(y,0))/z
            for j,c in enumerate(self.C):self.C[j]=advance_cursor(c,y)
            for R in self.routes:R.advance(y,E,self.C,A)
            return p
        except BaseException:
            self.failed=True;raise


def response(S,B,words,W,records=0,limit=None,with_profile=False):
    """Exact one actual structural arm's active source postings, packed
    (2*global byte + match). Boundary sequence streams and need not
    occupy O(N) Python objects; only actual observed exposure, no gold.
    Every source match and FIRST mismatch represented, no bytes after
    mismatch or next boundary. Physical source cap remains authoritative.
    Optional one-pass standalone Profile even if packet cap defers the
    joint library offer; no repeated boundary/output scan.
    """
    if S.N>=1<<63 or array('Q').itemsize!=8:raise Refused('actual response packet width')
    out=array('Q');last=None;bad=object();good=0;active=0;D=Counter();potential=0;bn=0;U=0 if with_profile and hasattr(S,'upper')else None
    for B0,w in zip_longest(B,words,fillvalue=bad):
        if B0 is bad or w is bad:raise ValueError('one actual word per boundary')
        d,i,e=B0.doc,B0.pos,B0.end
        if not 0<=d<len(S.raw) or not 0<i<=e<=len(S.raw[d]):raise ValueError('actual causal post-byte boundary')
        if last is not None:
            q,x,y=last
            if d<q or d==q and (i<=x or i!=y)or d!=q and y!=len(S.raw[q]):raise ValueError('complete ordered actual cursor boundary schedule')
        last=(d,i,e);bn+=1
        if W is not None:W.charge(1,records+(len(out)if out is not None else 0)+len(D),'joint_cursor_boundary')
        if w is None:continue
        if type(w)is not bytes or not w:raise ValueError('actual nonempty emitted word')
        n=min(len(w),e-i);raw=S.raw[d];j=0;potential+=n
        if U is not None:U+=S.upper(d,i,i+n)
        while j<n:
            if out is not None and limit is not None and len(out)>=limit:
                if not with_profile:raise Refused('joint response local packet cap')
                out=None # no partial profile retained; standalone remains exact
            if W is not None:W.charge(1,records+(len(out)if out is not None else 0)+len(D)+1,'joint_cursor_response')
            m=int(raw[i+j]==w[j]);p=i+j
            if out is not None:out.append(2*(S.O[d]+p)+m)
            if m and with_profile:
                q=F(S.p(d,p))
                if not 0<q<=1:raise ValueError('actual positive proper old target')
                D[q]+=1
            good+=m;active+=1;j+=1
            if not m:break
    if last is not None and last[2]!=len(S.raw[last[0]]):raise ValueError('actual final cursor interval extent')
    if with_profile:
        from event_cursor_gate_v2 import Profile
        return out,good,active,Profile(tuple(D.items()),active-good,potential,bn,U)
    return out,good,active

@dataclass(frozen=True)
class Offer:
    body:Body
    events:array
    rates:tuple
    def __post_init__(self):
        object.__setattr__(self,'body',_body(self.body));R=tuple(sorted(set(F(x)for x in self.rates)|{F(0)}))
        if any(x<0 for x in R) or not isinstance(self.events,array)or self.events.typecode!='Q':raise ValueError('actual finite odds menu/packed profile')
        object.__setattr__(self,'rates',R)
    @property
    def key(self):return self.body.structural()

class Book:
    """Optional hook BEFORE standalone rate fitting. Acquisition menu
    is only the ACTUALLY visited offered structures; branches skipped by
    standalone or resource screens remain unresolved for joint birth.
    Do not raise a standalone threshold to screen this library.
    """
    def __init__(self,S,W,max_records=None,max_bytes=None):
        self.S=S;self.W=W;self.max_records=max_records;self.max_bytes=max_bytes;self.A={};self.n=0;self.bytes=0;self.deferred=0;self.nomatch=0
        if any(v is not None and (type(v)is not int or v<0)for v in (max_records,max_bytes)):raise ValueError('declared optional packet caps')
    def _limit(self):
        lim=self.S.N
        if self.max_records is not None:lim=min(lim,max(0,self.max_records-self.n))
        if self.max_bytes is not None:lim=min(lim,max(0,(self.max_bytes-self.bytes)//8))
        return lim
    def _retain(self,B,E,m,a,R):
        k=B.structural()
        if k in self.A:
            o=self.A[k];self.A[k]=Offer(B,o.events,o.rates+R);return True
        if not m:
            self.nomatch+=1;return False # exact deletion for terminal direct head
        if E is None:self.deferred+=1;return False
        b=E.buffer_info()[1]*E.itemsize
        if self.max_records is not None and self.n+a>self.max_records or self.max_bytes is not None and self.bytes+b>self.max_bytes:
            self.deferred+=1;return False
        self.A[k]=Offer(B,E,R);self.n+=a;self.bytes+=b;return True
    def add(self,body,bs,words,rates=(),other_records=0):
        B=_body(body);k=B.structural();R=tuple(F(x)for x in rates)
        if k in self.A:return self._retain(B,None,0,0,R)
        if other_records<0:raise ValueError('actual additional named live records')
        try:E,m,a=response(self.S,bs,words,self.W,self.S.fixed+self.n+other_records,self._limit())
        except (Refused,MemoryError):self.deferred+=1;return False
        return self._retain(B,E,m,a,R)
    def collect(self,body,bs,words,rates=(),other_records=0):
        """Preferred one-pass integration: return actual standalone
        Profile, retaining optional joint packet under local cap. The
        caller reuses Profile in its existing single-gate optimizer.
        Whole source Work/physical refusal is explicit, not hidden.
        """
        B=_body(body);R=tuple(F(x)for x in rates)
        if other_records<0:raise ValueError('actual additional named live records')
        E,m,a,P=response(self.S,bs,words,self.W,self.S.fixed+self.n+other_records,0 if B.structural()in self.A else self._limit(),True)
        self._retain(B,E,m,a,R);return P
    def add_rate(self,body,rate):
        B=_body(body);k=B.structural()
        if k in self.A:return self._retain(B,None,0,0,(F(rate),))
        return False
    def menu(self):return tuple(self.A[k]for k in sorted(self.A))


def _dyadic_lower(x):
    x=F(x)
    if x<=0:raise ValueError('positive rate')
    k=x.numerator.bit_length()-x.denominator.bit_length();q=F(1<<k)if k>=0 else F(1,1<<-k)
    return q if q<=x else q/2

def _floor(x):return x.numerator//x.denominator
def _ceil(x):return -((-x.numerator)//x.denominator)

class Ledger:
    """All-use exact source response incidence. Same source/old CP and
    complete actual offered body outputs required. Optional grouped
    rows share all subsequent evaluations. Direct heap-merge fallback
    avoids full time×arm matrix. Named records not hard RSS."""
    def __init__(self,S,offers,W,bits,group=True):
        self.S=S;self.W=W;self.bits=bits;self.scale=1<<bits;self.O=tuple(offers);self.n=len(self.O);self.groups=None;self.group_records=0
        if bits!=S.bits or len({o.key for o in self.O})!=self.n:raise ValueError('actual source bits/unique bodies')
        self.fixed=S.fixed+sum(len(o.events)for o in self.O)+self.n*4
        W.charge(0,self.fixed,'joint_source_profiles')
        # Exact conservative named envelope: every retained group has
        # distinct active incidence and at most min(N,incidence) sites.
        inc=sum(len(o.events)for o in self.O);bound=inc+4*min(S.N,inc)
        if group and self.fixed+bound<=W.rc:
            D=Counter();used=0
            try:
                for M,B,p,k in self._raw_rows():
                    key=(M,B,p)
                    if key not in D:
                        extra=len(M)+len(B)+4;W.charge(0,self.fixed+used+extra,'joint_group_admission');used+=extra
                    D[key]+=k
                self.groups=D;self.group_records=used
            except MemoryError:
                D.clear() # work already charged, direct exact fallback
    def _raw_rows(self):
        Q=[];A=tuple(iter(o.events)for o in self.O);previous=[-1]*self.n;S=self.S;W=self.W
        def push(j):
            v=next(A[j],None)
            if v is None:return
            p,m=divmod(v,2)
            if not previous[j]<p<S.N:raise ValueError('actual strictly ordered complete arm profile')
            previous[j]=p;heappush(Q,(p,j,m))
        for j in range(self.n):push(j)
        while Q:
            p=Q[0][0];M=[];B=[]
            while Q and Q[0][0]==p:
                _,j,m=heappop(Q);(M if m else B).append(j);push(j)
            W.charge(len(M)+len(B),self.fixed+len(Q)+len(M)+len(B),'joint_profile_heap_rows')
            q=F(1)
            if M:
                d=bisect_right(S.O,p)-1;q=F(S.p(d,p-S.O[d]))
                if not 0<q<=1:raise ValueError('actual positive proper old target')
            yield tuple(M),tuple(B),q,1
    def rows(self):
        if self.groups is None:yield from self._raw_rows();return
        for (M,B,p),n in self.groups.items():
            self.W.charge(len(M)+len(B),self.fixed+self.group_records,'joint_group_rows');yield M,B,p,n
    @staticmethod
    def ratio(p,a,b):return (1+a/p)/(1+a+b)
    def raw(self,rates):
        R=tuple(map(F,rates));L=H=0
        if len(R)!=self.n or any(x<0 for x in R):raise ValueError('one nonnegative rate per actual body')
        for M,B,p,n in self.rows():
            a=sum((R[j]for j in M),F(0));b=sum((R[j]for j in B),F(0));lo,hi=ticks(self.ratio(p,a,b),self.bits);L+=n*lo;H+=n*hi
        return L,H
    def upper(self,lower,upper):
        """Exact independently relaxed maximum at each source group.
        Match tickets monotonically improve and wrong tickets decrease
        each target factor, for all positive other weights. OFF included
        in optional arm domains. No independence assertion about model."""
        H=0
        for M,B,p,n in self.rows():
            a=sum((upper[j]for j in M),F(0));b=sum((lower[j]for j in B),F(0));H+=n*ticks(self.ratio(p,a,b),self.bits)[1]
        return H
    def seeds(self):
        """Physically smallest positive rate & analytic neutral ray
        response. Dyadic floor achieves >=3/4 of the certified quadratic
        optimum if its directed linear term is >0, not raw-global.
        All input rates retained (including standalone-unpaid offers).
        Seeds are an explicit finite MENU, not an arbitrary exclusion."""
        J=[0]*self.n;K=[0]*self.n;U=[0]*self.n;S=self.scale;V=[0]*self.n
        for M,B,p,n in self.rows():
            d=_floor((1/p-1)*S)*n;v=_ceil(S/(p*p))*n;g=ticks(1/p,self.bits)[1]*n
            for j in M:J[j]+=d;K[j]+=v;U[j]+=g;V[j]+=n
            for j in B:J[j]-=n*S
        R=[]
        for j,o in enumerate(self.O):
            A=set(o.rates)
            if V[j]:
                A.add(F(1)) # genuinely minimum ULEB reserve and ticket
                if J[j]>0 and K[j]>0:A.add(_dyadic_lower(F(J[j],K[j])))
            else:A={F(0)} # exact no-match terminal deletion
            R.append(tuple(sorted(A)))
        self.weights=U;return tuple(R)
    def ray(self,direction):
        R=tuple(map(F,direction));S=self.scale;J=K=0
        if len(R)!=self.n or any(x<0 for x in R):raise ValueError('actual nonnegative joint ray')
        for M,B,p,n in self.rows():
            a=sum((R[j]for j in M),F(0))/p;b=sum((R[j]for j in M+B),F(0));J+=_floor(S*(a-b))*n;K+=_ceil(S*a*a)*n
        if J<=0 or K<=0:return None
        t=_dyadic_lower(F(J,K));return tuple(t*x for x in R)
    def saturation(self):
        """Universal all-rate raw ceiling: each matched onset counted
        ONCE even if many operations match. Used for unresolved rate or
        structural branches restricted to this finite actual body menu."""
        return sum(n*ticks(1/p,self.bits)[1]for M,B,p,n in self.rows()if M)

class _Meter:
    def __init__(self,L):self.L=L
    def charge(self,n=1,records=0):self.L.W.charge(n,self.L.fixed+self.L.group_records+records,'joint_saturation_closure')

def coverage_problem(L,old):
    """Reuse prior exact saturation + shared-definition max closure.
    Every charged field is physically mandatory in ALL layout modes:
    common MOP wrapper/blob length/one reserve ticket, unique route
    embedded guard+writer key, unique expression blob, and >=1 ticket
    byte per active arm. No full standalone code charged per arm."""
    from joint_program_library import Problem,Branch
    S=L.scale;D={};W={};B=[[]for _ in L.O];T=0;H=('wrapper',);G=Counter();refs=0
    D[H]=8*S*(4+len(u(len(old)))+1)
    for M,X,p,n in L.rows():
        if not M:continue
        t=n*ticks(1/p,L.bits)[1]
        if not t:continue
        if M not in G:
            refs+=len(M);L.W.charge(0,L.fixed+L.group_records+refs+len(G)+1,'joint_coverage_records')
        G[M]+=t
    for M,t in G.items():
        T+=1;W[T]=t
        for j in M:B[j].append(T)
    L.W.charge(0,L.fixed+L.group_records+2*refs+2*T+len(L.O),'joint_coverage_incidence')
    A=[]
    for j,o in enumerate(L.O):
        r,e=('route',_route(o.body)[0]),('expr',o.body.expr.wire());D[r]=8*S*len(_route(o.body)[1]);D[e]=8*S*_blen(e[1])
        A.append(Branch(j,tuple(B[j]),(H,r,e),8*S))
    return Problem(W,D,A)

def closure_work(P,forced):
    # Concrete existing Edmonds-Karp has V vertices, at most E logical
    # edges (all residual directed pairs). At most O(VE) augmentations;
    # standard distance-critical argument gives <=V*E forward/reverse
    # bottleneck occurrences using E residual directed arcs. Each BFS
    # scans <=E arcs and each augmentation <=V path updates. This is a
    # conservative named edge-work envelope, not a wall guarantee.
    V=P.n+len(P.dkeys)+2;E=2*(P.n+len(P.dkeys)+sum(len(b.definitions)for b in P.branches)+forced)
    return (V*E+1)*(E+V+1)

def greedy_coverage(P,M):
    # Proposal only; exact marginal saturation reward and shared
    # mandatory fields. One pass over source-derived singleton and
    # common-definition bundles. No full coverage scan per bundle.
    D=defaultdict(set);S=set();C=set();live=set()
    for j,b in enumerate(P.branches):
        for d in b.definitions:D[d].add(j)
    bundles=[frozenset((j,))for j in range(P.n)]
    bundles+=sorted({frozenset(q)for q in D.values()if len(q)>1},key=lambda q:(-len(q),tuple(sorted(q))))
    for A in bundles:
        add=A-S;sites=set();defs=set();fee=F(0)
        for j in add:
            b=P.branches[j];M.charge(1+len(P.by[j])+len(b.definitions),len(bundles)+len(S)+len(A)+len(C)+len(sites)+len(live)+len(defs))
            sites.update(P.by[j]);defs.update(b.definitions);fee+=b.fee
        sites-=C;defs-=live
        v=sum((P.u[i]for i in sites),F(0))-fee-sum((P.defs[d]for d in defs),F(0))
        if v>0:S.update(add);C.update(sites);live.update(defs)
    return frozenset(S)

@dataclass(frozen=True)
class Selection:
    cp:object
    rates:tuple
    lower:int
    upper:object
    raw:object
    complete:bool
    candidates:int
    nodes:int
    status:str
    rate_domains:tuple
    all_rate_upper:object


def select(L,old_cp,incumbent=0,cp_cap=None,use_closure=True,extra_rays=True):
    """Finite actual structural/rate B&B, plus optional analytic ray
    proposal. Off is a candidate; a body need NOT pay alone. Root
    coverage certificate is safe also for all other positive rates on
    these exact structures. Additional ray offers evaluated exactly,
    but are not silently included in the finite completeness claim.
    Candidate acceptance still requires independent decoded replay.
    """
    from reward_transducer_search import Refuse
    if not isinstance(old_cp,bytes)or old_cp!=L.S.M.wire()or cp_cap is not None and cp_cap<len(old_cp)or type(incumbent)is not int or incumbent<0:raise ValueError('actual old source checkpoint/cap/nonnegative directed incumbent')
    B=tuple(o.body for o in L.O);S=L.scale;W=L.W;n=L.n;best=int(incumbent);winner=None;wr=();rawbest=None;seen=set();nodes=0;upperbest=best;P=None;cert=None
    # Explicitly include the existing incumbent; all library arms are
    # relative to the same frozen old PST, not to that incumbent law.
    try:
        D=L.seeds();ALL=L.saturation();globalU=max(best,ALL)
    except (Refused,MemoryError):return Selection(None,(),best,None,None,False,0,0,'resource partial before root bound',(),None)
    # Every nonempty descendant pays at least the cheapest physical
    # single-body representation (all positive tickets one).
    minfee=min((8*S*(size(old_cp,((B[j],F(1)),))-len(old_cp)) for j,d in enumerate(D)if len(d)>1),default=0)
    allrate=max(0,ALL-minfee);rootU=max(best,allrate);H=[];serial=0;status='complete finite visited structural + offered rate menu; other rates/structures unresolved';complete=True
    def arms(R):return tuple((B[j],x)for j,x in enumerate(R)if x)
    def tariff(R):return 8*S*(size(old_cp,arms(R))-len(old_cp))
    def check(R):
        nonlocal best,winner,wr,rawbest,upperbest
        R=tuple(R)
        if R in seen:return
        W.charge(1,L.fixed+L.group_records+len(seen)*max(1,n)+len(H)*max(1,n),'joint_candidate_offer')
        seen.add(R);f=tariff(R);sz=len(old_cp)+f//(8*S)
        if cp_cap is not None and sz>cp_cap:return
        lo,hi=L.raw(R);upperbest=max(upperbest,hi-f)
        if lo-f>best:
            z=pack(old_cp,arms(R))
            if len(z)!=sz:raise AssertionError('actual physical joint tariff')
            best=lo-f;winner=z;wr=R;rawbest=(lo,hi)
    def domain(Q):return tuple(D[j][a]for j,(a,b)in enumerate(Q)),tuple(D[j][b]for j,(a,b)in enumerate(Q))
    def fixed_fee(lo):return tariff(tuple(F(int(x>0))for x in lo))
    def bound(Q):
        lo,hi=domain(Q);f=fixed_fee(lo)
        if cp_cap is not None and len(old_cp)+f//(8*S)>cp_cap:return None
        v=min(rootU,L.upper(lo,hi)-f)
        # Exact closure of mandatory physical shared code and saturation
        # is independent of ticket range. Same fixed alpha can reprice
        # forced/forbidden subsets; no coverage additivity assumption.
        if cert is not None and v>best:
            on=frozenset(j for j,x in enumerate(lo)if x);off=frozenset(j for j,x in enumerate(hi)if not x)
            if on or off:
                # Root certificate already valid. Conditional max-flow
                # attempted only when its worst named edge work fits
                # one additional actual grouped factor scan.
                if closure_work(P,len(on)+len(off))<=min(W.cap-W.n,L.group_records):
                    C=P.closure(cert.alpha,_Meter(L),on,off);v=min(v,_ceil(C.upper))
        return v
    def push(Q):
        nonlocal serial,upperbest
        W.charge(1,L.fixed+L.group_records+(len(H)+1)*max(1,n)+len(seen)*max(1,n),'joint_search_frontier')
        v=bound(Q)
        if v is None:return
        if v<=best:upperbest=max(upperbest,v);return
        serial+=1;heappush(H,(-v,serial,Q))
    def proposed(S0):
        # Source-derived dyadic seed if positive, otherwise the
        # physically cheapest all-positive code (odds one). Taking
        # all closure-selected arms jointly can rescue unpaid singles.
        R=tuple(next((x for x in D[j]if x>0 and x!=1),F(1))if j in S0 and len(D[j])>1 else F(0)for j in range(n))
        check(R)
        if extra_rays:
            q=L.ray(R)
            if q is not None:check(q)
    try:
        # Reuse saturation closure only when it can matter and grouped
        # source rows are retained. Its cost is charged on actual graph.
        # Direct local-factor route is the semantic fallback.
        if use_closure and L.groups is not None and n>1 and rootU>best:
            try:
                from joint_program_library import tighten
                P=coverage_problem(L,old_cp)
                if 2*closure_work(P,0)<=W.cap-W.n:
                    cert=tighten(P,_Meter(L),incumbent=F(best),lp=False)
                    allrate=min(allrate,_ceil(cert.upper));rootU=max(best,allrate)
                    if rootU>best:proposed(cert.closure.branches)
                else:
                    # Still evaluate one cost-aware positive coverage
                    # support seed using actual additive union tariff.
                    q=greedy_coverage(P,_Meter(L));proposed(q);P=None
            except (Refuse,Refused,MemoryError):
                P=None;cert=None # prior safe upper retained, no false prune
        if rootU>best and n:
            push(tuple((0,len(d)-1)for d in D))
        while H and -H[0][0]>best:
            neg,_,Q=heappop(H);nodes+=1
            W.charge(1,L.fixed+L.group_records+len(H)*max(1,n)+len(seen)*max(1,n),'joint_search_nodes')
            A=[j for j,(a,b)in enumerate(Q)if a<b]
            if not A:
                check(domain(Q)[0]);continue
            # Split actual source positive coverage first and OFF vs
            # positive before splitting the actual sorted rate domain.
            j=max(A,key=lambda j:(L.weights[j],Q[j][1]-Q[j][0],-j));a,b=Q[j];m=0 if a==0 else (a+b)//2
            for x,y in ((a,m),(m+1,b)):
                C=list(Q);C[j]=(x,y);push(tuple(C))
        if H:upperbest=max(upperbest,-H[0][0])
    except (Refuse,Refused,MemoryError,RecursionError)as e:
        complete=False;status='resource partial: '+(str(e)or type(e).__name__);upperbest=max(upperbest,rootU)
    upperbest=max(upperbest,best)
    # Outward finite rate enclosure can overlap selected lower. No exact
    # tie-resolved optimum assertion if bounds overlap.
    return Selection(winner,wr,best,upperbest,rawbest,complete,len(seen),nodes,status,D,max(int(incumbent),allrate))


def decoded_replay(cp,source,W,bits):
    """Full independently decoded causal recurrence before selection
    publication, same fixed old PST/source p. Exact group ticks agree
    per observed target, not just float score. Resource refusal explicit."""
    M=Model.read(cp);R=M.reader();lo=hi=0
    for d,raw in enumerate(source.raw):
        R.reset()
        for i,y in enumerate(raw):
            W.charge(1+len(R.C)+len(R.routes),source.fixed+len(R.C)+sum(len(Q.cap)+len(Q.D)*3 for Q in R.routes),'joint_decoded_replay')
            p=R.observe(y);q=F(source.p(d,i));a,b=ticks(p/q,bits);lo+=a;hi+=b
    return lo,hi
