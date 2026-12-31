"""Causal physical-code reservoir and exact latent-slab subscriber.
Birth is a conditional switch at a public raw stopping time, never
retroactive likelihood credit. External provider proper-continuation
and prefix/state invariants are required. All exact refusal is before
the next raw event; optional retirement is a different proper law."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from copy import copy
from math import prod
from time import perf_counter
from latent_capture_factor import STOP,uv,cap,Refused
from latent_symbolic_factor import Decode
from latent_symbolic_decision import Arena
from global_row_code import Book,field
from prequential_code_mass import total,predictive,indicators,fracwire
def trim_receipt(R):
    # Keep operation receipts, not potentially large marginal maps.
    if type(R)==dict:return {k:trim_receipt(v)for k,v in R.items()if k!='masses'}
    if type(R)in(tuple,list):return [trim_receipt(v)for v in R]
    return R
def bookwire(B,D):
    return field(B.prefix)+uv(B.n)+b''.join(uv(len(V))+b''.join(map(field,V))+uv(len(d))+b''.join(map(uv,d))for V,d in zip(B.choices,B.allowed(D)))
def readbook(w):
    Q=Decode(w);p=Q.field();V=[];D=[]
    for _ in range(Q.count()):
        V.append(tuple(Q.field()for _ in range(Q.count())));D.append(tuple(Q.u()for _ in range(Q.count())))
    B=Book(p,tuple(V));D=B.allowed(D)
    if Q.i!=len(w)or bookwire(B,D)!=w:raise ValueError("canonical physical offer")
    return B,D
@dataclass(frozen=True)
class Box:
    prefix:bytes
    rows:tuple
    @classmethod
    def from_book(cls,B,D):return cls(B.prefix,tuple(frozenset(B.choices[g][j]for j in v)for g,v in enumerate(B.allowed(D))))
    def overlap(self,x):
        if self.prefix!=x.prefix or len(self.rows)!=len(x.rows):return 0
        return prod(len(a&b)for a,b in zip(self.rows,x.rows))
    def intersects(self,x):return bool(self.overlap(x))
    def volume(self):return prod(map(len,self.rows))
    def wire(self):
        return field(self.prefix)+uv(len(self.rows))+b''.join(uv(len(V))+b''.join(map(field,sorted(V)))for V in self.rows)
def fork(f):
    # Prefix history, immutable terms and interned ADDs are shared.
    # Causal provider is pure; work/cache counters accrue all probes.
    q=copy(f);q.E=f.E.copy();q.steps=[];q.trace=False
    if f.care is not None:
        q.care=copy(f.care);q.care.roots=dict(f.care.roots);q.care.uses=defaultdict(set,{g:set(v)for g,v in f.care.uses.items()})
    return q
class Slab:
    def __init__(self,B,D,observer,prior,limits=None):
        self.B=B;self.D=B.allowed(D);self.f=observer;self.A=observer.A;self.prior=prior;self.limits={}if limits is None else dict(limits)
        if observer.done or self.A.D!=B.domains:raise ValueError("warm continuation state")
        self.work=[];self.ready=None
        # Only support, not past numerical likelihood, is inherited.
        self.E=Counter(dict(indicators(self.A,observer.event_roots())))
        self.ticket,R=total(self.A,(),B,self.D,prior,**self.limits);self.work.append(trim_receipt(R))
        if self.ticket is None:raise Refused("physical code mass unavailable")
        self.alive,R=total(self.A,self.E.items(),B,self.D,prior,**self.limits);self.work.append(trim_receipt(R))
        if self.alive is None:raise Refused("warm-support code mass unavailable")
        if not 0<=self.alive<=self.ticket:raise RuntimeError("warm support partition")
        self.Z=self.alive;self.birth=len(observer.h);self.probed=self.committed=self.peak_prepared=self.peak_state=0;self.peak_state=self.state_payload()
    def state_payload(self,f=None):
        f=self.f if f is None else f
        b,at,n=self.A.arena_wire(self.E)
        return len(f.wire())+len(b)+len(uv(len(self.E)))+sum(len(uv(at[r]))+len(uv(n))for r,n in self.E.items())+len(fracwire(self.Z))
    def prepare(self,alphabet):
        if self.ready is not None:return self.ready[0]
        if not self.Z:raise ValueError("empty mixture subscriber")
        V={};R={}
        for y in alphabet:
            H=fork(self.f);r=H.observe(y);R[y]=r;V[y]=H;self.probed+=1
        # Report actual named overinclusive serialized state price, not
        # RSS; persistent DAG node IDs are shared by the forks.
        self.peak_prepared=max(self.peak_prepared,sum(self.state_payload(H)for H in V.values()))
        Z,M,W=predictive(self.A,self.E.items(),R,self.B,self.D,self.prior,**self.limits);self.work.append(trim_receipt(W))
        if Z is None:raise Refused("next-scope contraction unavailable")
        if Z!=self.Z or set(M)!=set(alphabet)or sum(M.values(),F(0))!=Z:raise RuntimeError("subscriber evidence identity")
        P={y:p/Z for y,p in M.items()};self.ready=(P,{y:V[y]for y,p in P.items()if p},{y:R[y]for y,p in P.items()if p},M)
        return P
    def commit(self,y):
        if self.ready is None or not self.ready[0].get(y):raise ValueError("unprepared or absent subscriber outcome")
        P,V,R,M=self.ready;self.f=V[y];self.E[R[y]]+=1;self.Z=M[y];self.ready=None;self.committed+=1
        self.peak_state=max(self.peak_state,self.state_payload());return P[y]
    def report(self):
        # Do not retain marginal mass tables inside receipt ledger.
        return dict(ticket=self.ticket,warm_alive=self.alive,evidence=self.Z,birth=self.birth,probe_selected_states=self.probed,commits=self.committed,peak_prepared_serialized_upper=self.peak_prepared,peak_single_named_payload=self.peak_state,book_bytes=len(bookwire(self.B,self.D)),filter=self.f.report(),contractions=trim_receipt(self.work))
class Reader:
    """Exact causal mixture state. base(h) is defined and proper from
    EVERY admitted history, including replay-zero/fallback paths.
    factory(B,D,h) must causally supply a score observer replayed on h,
    with identical provider semantics for each actual physical row code.
    Caller schedules births/retirements before new outcome. No external
    mutation of prepared subscriber states; policy is part of law."""
    def __init__(self,alphabet,base,factory,*,prior='canonical',max_active=None,limits=None,namespace=None):
        self.alphabet=tuple(alphabet);self.base=base;self.factory=factory;self.prior=prior;self.cap=cap(max_active);self.limits={}if limits is None else dict(limits)
        if self.alphabet!=tuple(sorted(set(self.alphabet)))or STOP not in self.alphabet or any(type(y)!=int or not 0<=y<=STOP for y in self.alphabet)or prior not in('canonical','descriptions'):raise ValueError("complete raw alphabet plus STOP")
        self.namespace=None;self.namespace_boxes=();self.namespace_work=[]
        # Default code sample space includes every valid GDC description
        # and invalid/infinite residue. A finite predeclared namespace
        # can instead condition the prior once, BEFORE any raw event.
        Z=F(1)
        if namespace is not None:
            V=tuple((B,B.allowed(D))for B,D in namespace)
            if not V:raise ValueError("empty normalized namespace")
            X=tuple(Box.from_book(B,D)for B,D in V)
            if any(X[i].intersects(X[j])for i in range(len(X))for j in range(i)):raise ValueError("overlapping prior namespaces")
            Z=F(0)
            for B,D in V:
                z,M=total(Arena(B.domains),(),B,D,prior,**self.limits);self.namespace_work.append(trim_receipt(M))
                if z is None:raise Refused("normalized namespace mass unavailable")
                Z+=z
            if not 0<Z<=1:raise RuntimeError("physical namespace Kraft mass")
            self.namespace=V;self.namespace_boxes=X
        self.initial_reserve=Z
        self.h=b'';self.done=False;self.reserve=Z;self.dormant=F(1);self.baseonly=F(0);self.prefix=F(1);self.active={};self.boxes=[];self.log=[];self.last=None;self.births=[];self.retired=[];self.prepared=None;self.draw=None;self.probes=0
    def editable(self):
        if self.done or self.draw is not None:raise ValueError("closed or in-progress entropy choice")
    def base_law(self):
        P={y:F(p)for y,p in self.base(self.h).items()}
        if set(P)!=set(self.alphabet)or any(p<0 for p in P.values())or sum(P.values(),F(0))!=1:raise ValueError("proper base continuation")
        return {y:P[y]for y in self.alphabet}
    def birth(self,B,D):
        self.editable();t=perf_counter();D=B.allowed(D);box=Box.from_book(B,D);i=len(self.boxes);old=(self.reserve,self.dormant,self.baseonly,self.prefix)
        if any(box.intersects(v)for v in self.boxes):raise ValueError("physical code offered more than once")
        if self.namespace is not None and sum(box.overlap(v)for v in self.namespace_boxes)!=box.volume():raise ValueError("birth outside frozen normalized namespace")
        if self.cap is not None and self.dormant and len(self.active)>=self.cap:return dict(certified=False,reason="live subscriber cap",seconds=perf_counter()-t)
        try:
            O=self.factory(B,D,self.h)
            if O.h!=self.h or O.done:raise ValueError("exact warm replay prefix")
            S=Slab(B,D,O,self.prior,self.limits)
        except Refused as e:return dict(certified=False,reason=str(e),seconds=perf_counter()-t)
        w=S.ticket
        if not 0<w<=self.reserve:raise RuntimeError("prefix-free code reserve exhausted")
        z=self.dormant/self.reserve;live=z*S.alive;dead=z*(w-S.alive);self.reserve-=w;self.dormant-=z*w;self.baseonly+=dead;self.boxes.append(box)
        if live:self.active[i]=(live,S)
        self.log.append((len(self.h),0,(B,D)));self.prepared=None
        R=dict(certified=True,id=i,ticket=w,warm_alive=S.alive,added=live,warm_dead_to_base=dead,old_reserve=old[0],old_dormant=old[1],old_prefix=old[3],new_reserve=self.reserve,new_dormant=self.dormant,seconds=perf_counter()-t,initial_report=S.report());self.births.append(R)
        if sum((p for p,S in self.active.values()),self.dormant+self.baseonly)!=1:raise RuntimeError("birth mass conservation")
        return R
    def retire(self,ids,max_redirect):
        self.editable();K=tuple(sorted(set(ids)));b=F(max_redirect)
        if not 0<=b<=1 or any(i not in self.active for i in K):raise ValueError("live subscriber retirement")
        p=sum((self.active[i][0]for i in K),F(0))
        if p>b:return dict(certified=False,reason="declared redirect mass bound",mass=p)
        self.baseonly+=p;old=[]
        for i in K:
            q,S=self.active.pop(i);old.append((i,S.report()))
        # Spent code identities remain unavailable, no double spending.
        self.log.append((len(self.h),1,(K,b)));self.prepared=None;R=dict(certified=True,mass=p,ids=K,permanent_base=self.baseonly,retired=old);self.retired.append(R);return R
    def prepare(self):
        if self.done:raise ValueError("already STOP")
        if self.prepared is not None:return dict(self.prepared[0])
        B=self.base_law();P={y:(self.dormant+self.baseonly)*p for y,p in B.items()};V={}
        for i,(w,S)in self.active.items():
            Q=S.prepare(self.alphabet);V[i]=Q
            for y,p in Q.items():P[y]+=w*p
        if any(p<0 for p in P.values())or sum(P.values(),F(0))!=1:raise RuntimeError("proper mixture")
        self.prepared=(P,B,V);self.probes+=1;return dict(P)
    def commit(self,y):
        if self.done or self.prepared is None or not self.prepared[0].get(y):raise ValueError("unprepared or impossible outcome")
        if self.draw is not None and self.draw[2]!=y:raise ValueError("entropy choice mismatch")
        P,B,V=self.prepared;z=P[y];self.dormant=self.dormant*B[y]/z;self.baseonly=self.baseonly*B[y]/z;new={};dead=[]
        for i,(w,S)in self.active.items():
            q=V[i][y]
            if q:
                if S.commit(y)!=q:raise RuntimeError("selected posterior mismatch")
                new[i]=(w*q/z,S)
            else:dead.append((i,S.report()))
        self.active=new;self.prefix*=z;self.done=y==STOP
        if not self.done:self.h+=bytes((y,))
        self.prepared=None;self.draw=None;self.last=dict(outcome=y,p=z,discarded_zero=dead)
        if sum((p for p,S in self.active.values()),self.dormant+self.baseonly)!=1:raise RuntimeError("posterior mass conservation")
        return z
    def observe(self,y):self.prepare();return self.commit(y)
    def sample(self,bit_source,max_bits=None):
        """Exact discrete CDF with retained same dyadic uniform bin.
        Return None on entropy cap; births/retire prohibited until
        choice committed. bit_source() supplies an iid fair bit."""
        cap(max_bits);P=self.prepare()
        if self.draw is None:self.draw=(0,0,None)
        lo,k,chosen=self.draw
        if chosen is not None:return chosen
        c=0
        while True:
            a,b=F(lo,1<<k),F(lo+1,1<<k);c=F(0)
            for y,p in P.items():
                d=c+p
                if p and a>=c and b<=d:
                    self.draw=(lo,k,y);return y
                c=d
            if max_bits is not None and k>=max_bits:self.draw=(lo,k,None);return None
            bit=bit_source()
            if type(bit)!=int or bit not in(0,1):raise ValueError("fair bit")
            lo=(lo<<1)|bit;k+=1;self.draw=(lo,k,None)
    def state_payload(self):
        # Excludes external provider code, immutable arena backing,
        # cache/allocator and temporary limbs. Replay snapshot exact.
        return len(self.wire())+sum(len(uv(i))+len(fracwire(p))+S.state_payload()for i,(p,S)in self.active.items())+sum(len(fracwire(p))for p in(self.reserve,self.dormant,self.baseonly,self.prefix))
    def wire(self):
        # Exact replay checkpoint, not a bounded-memory resume. No
        # pending entropy can be hidden; retained draw bin encoded.
        V=bytearray((b'PXB1'if self.namespace is None else b'PXB2')+bytes([self.prior=='descriptions',self.done]))
        if self.namespace is not None:V+=uv(len(self.namespace))+b''.join(field(bookwire(B,D))for B,D in self.namespace)
        V+=field(self.h)+uv(len(self.log))
        for t,k,x in self.log:
            V+=uv(t)+bytes([k])
            if k==0:V+=field(bookwire(*x))
            else:V+=uv(len(x[0]))+b''.join(map(uv,x[0]))+fracwire(x[1])
        if self.draw is None:V+=b'\0'
        else:
            lo,k,y=self.draw;V+=b'\1'+uv(lo)+uv(k)+uv(0 if y is None else y+1)
        return bytes(V)
def restore(w,alphabet,base,factory,*,max_active=None,limits=None):
    """Replay exact decoding under the same immutable provider/algorithm
    ABI and resource admission. All work of reconstruction charged.
    A changed admission failure is a refusal, not a new law."""
    if w[:4]not in(b'PXB1',b'PXB2'):raise ValueError("mixture checkpoint")
    D=Decode(w,4);a,d=D.byte(),D.byte()
    if a not in(0,1)or d not in(0,1):raise ValueError("mixture checkpoint flags")
    namespace=tuple(readbook(D.field())for _ in range(D.count()))if w[:4]==b'PXB2'else None
    h=D.field();L=[];t0=-1
    for _ in range(D.count()):
        t,k=D.u(),D.byte()
        if not t0<=t<=len(h)or k not in(0,1):raise ValueError("causal transaction log")
        x=readbook(D.field())if k==0 else(tuple(D.u()for _ in range(D.count())),D.q())
        L.append((t,k,x));t0=t
    z=D.byte()
    if z not in(0,1):raise ValueError("entropy flag")
    draw=(D.u(),D.u(),D.u())if z else None
    if D.i!=len(w)or draw is not None and d:raise ValueError("checkpoint framing")
    R=Reader(alphabet,base,factory,prior='descriptions'if a else 'canonical',max_active=max_active,limits=limits,namespace=namespace);i=0
    for t in range(len(h)+1):
        while i<len(L)and L[i][0]==t:
            _,k,x=L[i];V=R.birth(*x)if k==0 else R.retire(*x)
            if not V['certified']:raise Refused("replay transaction: "+V['reason'])
            i+=1
        if t<len(h):R.observe(h[t])
    if d:R.observe(STOP)
    if draw is not None:
        lo,k,y=draw
        if lo.bit_length()>k or y and y-1 not in R.alphabet:raise ValueError("entropy bin")
        R.prepare();R.draw=(lo,k,None)
        # Certify a claimed selected bin, not trust it.
        v=R.sample(lambda:0,k)
        if v!=(None if not y else y-1):raise ValueError("entropy bin selection")
    if R.wire()!=w:raise ValueError("canonical replay state")
    return R
