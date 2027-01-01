"""Condition an actual common causal raw STOP hazard path on endpoints.

Original positive start tickets w_s, actual decoded start/end weights
A(s),E(e), old prefix hazard h(q) and deterministic q'=delta(q,byte).
Unnormalized W(s,e)=w_s A(s) * survival(s,e) * end_hazard(e) E(e),
where at raw field right boundary end_hazard=1 exactly.

Compile arbitrary finite ordered suffix hazards to a finite failure
automaton (longest suffix that is a trie prefix, first rule priority),
with distinct initial field-start state. One nonzero transition per
live lane. Backward positive suffix potential only on actual reachable
states across all positive starts; no quadratic endpoint enumeration.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import deque
from raw_substring_donor import Exact,Arena,Refused,STOP,nat,cells
from raw_interval_endpoint import Path,rational
from raw_substring_dynamic_hazard import Suffix

class Finite:
    """Actual owner finite deterministic prefix hazard. State extent
    and transition operation are decoded physical law, not inferred
    from observed target. Only actual prior raw transitions demanded."""
    def __init__(self,L,rates,initial,step,*,owner_certified=False):
        if owner_certified is not True or type(rates)is not tuple or not rates or not nat(initial)or initial>=len(rates)or not callable(step):
            raise ValueError("actual finite prefix hazard")
        self.L=L;self.A=A=Exact(L);self.H=Arena(L);self.live=False;self.initial=initial;self.step0=step
        try:
            self.rates=tuple(A.f(rational(h))for h in rates)
            if any(h>1 for h in self.rates):raise ValueError("actual proper hazard")
            self.H.add(3+sum(1+cells(h)for h in self.rates));self.n=len(rates);self.live=True
        except BaseException:self.close();raise
    def check(self):
        if not self.live:raise ValueError("actual live finite hazard")
    def hazard(self,q):
        self.check()
        if not nat(q)or q>=self.n:raise ValueError("actual hazard state")
        return self.rates[q]
    def step(self,q,y):
        self.check()
        if not nat(q)or q>=self.n or not nat(y)or y>=STOP:raise ValueError("actual finite prefix transition")
        self.L.charge();z=self.step0(q,y)
        if not nat(z)or z>=self.n:raise ValueError("actual closed finite hazard transition")
        return z
    def close(self):self.live=False;self.rates=();self.H.close()

class SuffixMachine:
    """Exact same decoded Suffix law. Trie failure output chooses
    MINIMUM actual ordered matching rule index, NOT longest rule.
    Empty-suffix rules handled at root, initial start special.
    Optional transitions cached only demanded actual bytes.
    """
    def __init__(self,L,D,*,owner_certified=False):
        if owner_certified is not True or type(D)is not Suffix:raise ValueError("actual decoded suffix hazard")
        self.L=L;self.A=A=Exact(L);self.H=Arena(L);self.live=False;self.edge=[];self.fail=[];self.best=[];self.cache={}
        try:
            self._new()
            for i,(w,h)in enumerate(D.rows):
                j=0
                for y in w:
                    L.charge();k=self.edge[j].get(y)
                    if k is None:k=self._new();self.H.add(2);self.edge[j][y]=k
                    j=k
                if self.best[j] is None:self.best[j]=i # first exact duplicate wins
            Q=deque()
            for j in self.edge[0].values():
                self.fail[j]=0;self.best[j]=self._min(self.best[j],self.best[0]);Q.append(j)
            while Q:
                j=Q.popleft()
                for y,k in self.edge[j].items():
                    L.charge();f=self.fail[j]
                    while f and y not in self.edge[f]:L.charge();f=self.fail[f]
                    f=self.edge[f].get(y,0);self.fail[k]=f;self.best[k]=self._min(self.best[k],self.best[f]);Q.append(k)
            self.initial=len(self.edge);self.n=self.initial+1
            self.rates=tuple(A.f(D.default if i is None else D.rows[i][1])for i in self.best)+(A.f(D.start),)
            self.H.add(sum(1+cells(h)for h in self.rates));self.live=True
        except BaseException:self.close();raise
    @staticmethod
    def _min(a,b):return b if a is None else a if b is None else min(a,b)
    def _new(self):
        self.H.add(4);self.edge.append({});self.fail.append(0);self.best.append(None);return len(self.edge)-1
    def check(self):
        if not self.live:raise ValueError("actual live compiled suffix hazard")
    def hazard(self,q):
        self.check()
        if not nat(q)or q>=self.n:raise ValueError("actual hazard state")
        return self.rates[q]
    def step(self,q,y):
        self.check()
        if not nat(q)or q>=self.n or not nat(y)or y>=STOP:raise ValueError("actual finite prefix transition")
        if q==self.initial:q=0
        self.L.charge();key=(q,y);k=self.cache.get(key)
        if k is not None:return k
        j=q
        while j and y not in self.edge[j]:self.L.charge();j=self.fail[j]
        k=self.edge[j].get(y,0)
        try:self.H.add(3)
        except Refused:return k
        try:self.cache[key]=k
        except MemoryError:self.H.drop(3)
        return k
    def close(self):self.live=False;self.edge=[];self.fail=[];self.best=[];self.cache={};self.H.close()
    def receipt(self):self.check();return dict(states=self.n,transition_cache=len(self.cache),named_cells=self.H.n)

@dataclass(frozen=True)
class Context:
    hazard:object
    initial:int
    prefix:bytes
    state:int
    survival:F

class Conditioned:
    """Exact deterministic positive interval transfer specialization.

    Start and end tickets are complete actual pretarget arrays. Start
    tickets already include old physical start weight×learned gate
    (arbitrary nonnegative); end ticket applies to actual old hazard
    stop at boundary. Right-boundary old STOP is forced independently
    from learned hazard, then multiplied by end ticket.

    Provider borrows actual finite hazard and raw bytes; owner closes
    hazard only after all conditioned plans/cursors close.
    """
    def __init__(self,L,raw,H,start,end,*,initial=None,owner_certified=False):
        if owner_certified is not True or type(raw)is not bytes or type(H)not in(Finite,SuffixMachine)or H.L is not L or type(start)is not tuple or type(end)is not tuple:
            raise ValueError("actual prior raw conditional path law")
        H.check();self.L=L;self.A=A=Exact(L);self.raw=raw;self.n=len(raw);self.M=H;self.H=Arena(L);self.live=False
        self.start=self.end=self.initial=self.T=self.S=self.active=();self.Z=F(0);self.reachable=0
        n=self.n
        if len(start)!=n+1 or len(end)!=n+1:raise ValueError("actual complete raw boundary ticket extent")
        if initial is not None and(type(initial)is not tuple or len(initial)!=n+1 or any(not nat(q)or q>=H.n for q in initial)):
            raise ValueError("actual complete decoded start state extent")
        X=Arena(L)
        try:
            self.start=tuple(A.f(rational(w))for w in start);self.end=tuple(A.f(rational(w))for w in end)
            self.initial=(H.initial,)*(n+1)if initial is None else initial
            self.common=self.initial[0]if all(q==self.initial[0]for q in self.initial)else None
            self.H.add(5+3*(n+1)+sum(cells(w)for w in self.start+self.end));X.add(n+1)
            # Exact forward support from EVERY actual positive start
            # under old continuation, not a target-specific path.
            R=[];Q=set()
            for i in range(n+1):
                if self.start[i]:Q.add(self.initial[i])
                X.add(len(Q));R.append(tuple(sorted(Q)));self.reachable+=len(Q)
                if i<n:
                    W=set()
                    for q in Q:
                        L.charge()
                        if H.hazard(q)<1:W.add(H.step(q,raw[i]))
                    Q=W
            T=[None]*(n+1);self.H.add(n+1)
            for i in range(n,-1,-1):
                d={}
                for q in R[i]:
                    L.charge();h=H.hazard(q);t=self.end[i]if i==n else A.mul(self.end[i],h)
                    if i<n and h<1:
                        k=H.step(q,raw[i]);u=self._lookup(T[i+1],k);t=A.add(t,A.mul(1-h,u))
                    self.H.add(1+cells(t));d[q]=t
                # Exact physical layout: fully occupied finite state
                # domain needs no keys; sparse reachable row otherwise.
                T[i]=tuple(d[q]for q in range(H.n))if len(d)==H.n else d
                if len(d)==H.n:self.H.drop(len(d))
                X.drop(len(R[i]));R[i]=()
            S=[];K=[];Z=F(0)
            for i,w in enumerate(self.start):
                q=A.mul(w,self._lookup(T[i],self.initial[i]))if w else F(0)
                self.H.add(1+cells(q));S.append(q);Z=A.add(Z,q)
                if q:self.H.add(1);K.append(i)
            self.H.add(cells(Z));self.T=tuple(T);self.S=tuple(S);self.active=tuple(K);self.Z=Z;self.live=True
        except BaseException:self.close();raise
        finally:X.close()
    @staticmethod
    def _lookup(R,q):
        if type(R)is tuple:return R[q]
        try:return R[q]
        except KeyError:raise AssertionError("actual reachable hazard state tail")
    def check(self):
        self.M.check()
        if not self.live:raise ValueError("actual live conditioned raw provider")
    def close(self):self.live=False;self.start=self.end=self.initial=self.T=self.S=self.active=();self.raw=b"";self.H.close()
    def _tail(self,i,q):return self._lookup(self.T[i],q)
    def root(self,s):
        self.check()
        if not nat(s)or s>self.n:raise ValueError("actual raw start boundary")
        return Path(s,s,(self.initial[s],self.start[s]),self.S[s])if self.S[s]else None
    def context(self,p):
        """Same actual common emitted-prefix hazard for all starts
        with common initial state. Compute survival once per raw
        prefix, then positive physical start/tail weighting."""
        self.check()
        if self.common is None:return None
        if type(p)is not bytes:raise ValueError("actual raw prefix")
        A=self.A;q=self.common;v=F(1)
        for y in p:
            h=self.M.hazard(q);v=A.mul(v,1-h)
            if not v:break
            q=self.M.step(q,y)
        return Context(self.M,self.common,p,q,v)
    def at_shared(self,s,pos,C,*,owner_certified=False):
        self.check()
        if owner_certified is not True or type(C)is not Context or C.hazard is not self.M or C.initial!=self.common or not nat(s)or not s<=pos<=self.n or pos-s!=len(C.prefix):
            raise ValueError("actual same common hazard prefix/physical match")
        # Caller certifies actual raw[s:pos]==C.prefix from complete
        # matching-start acquisition. No target-conditioned start law.
        if not self.S[s]or not C.survival:return None
        A=self.A;v=A.mul(self.start[s],C.survival);z=A.mul(v,self._tail(pos,C.state))
        return Path(s,pos,(C.state,v),z)if z else None
    def at(self,s,pos):
        self.check()
        if not nat(s)or not nat(pos)or not s<=pos<=self.n:raise ValueError("actual raw interval prefix")
        if not self.S[s]:return None
        A=self.A;q=self.initial[s];v=self.start[s]
        for i in range(s,pos):
            v=A.mul(v,1-self.M.hazard(q))
            if not v:return None
            q=self.M.step(q,self.raw[i])
        z=A.mul(v,self._tail(pos,q));return Path(s,pos,(q,v),z)if z else None
    def _stop(self,i,q):
        return self.end[i]if i==self.n else self.A.mul(self.end[i],self.M.hazard(q))
    def branch(self,P):
        self.check();A=self.A;i=P.pos;q,v=P.state;t=A.mul(v,self._stop(i,q));c=F(0)
        if i<self.n:
            h=self.M.hazard(q)
            if h<1:c=A.mul(A.mul(v,1-h),self._tail(i+1,self.M.step(q,self.raw[i])))
        if A.add(t,c)!=P.mass:raise AssertionError("actual conditioned prefix partition")
        return t,(self.raw[i]if c else None),c
    def advance(self,P,c):
        self.check()
        if not c or P.pos>=self.n:raise ValueError("actual positive continuation")
        A=self.A;q,v=P.state;i=P.pos;v=A.mul(v,1-self.M.hazard(q));q=self.M.step(q,self.raw[i]);z=A.mul(v,self._tail(i+1,q))
        if z!=c:raise AssertionError("actual conditioned continuation parity")
        return Path(P.start,i+1,(q,v),z)
    def terminal(self,P):self.check();q,v=P.state;return self.A.mul(v,self._stop(P.pos,q))
    def terminal_lanes(self,P):
        t=self.terminal(P)
        if t:yield P.state[0],t
    def path_cells(self,P):return 7+cells(P.mass)+cells(P.state[1])
    def receipt(self):
        self.check();return dict(kind="conditioned",raw_bytes=self.n,active_starts=len(self.active),hazard_states=self.M.n,
            reachable_boundary_states=self.reachable,common_initial=self.common is not None,named_cells=self.H.n)

def boundaries(raw,old_start,start_gate,end_gate,*,owner_certified=False):
    """Actual pure pretarget boundary operations. Caller supplies
    old physical start tickets, start/end weights (e.g. learned
    preceding/following byte predicates). No assumed magic sentinel
    or target offsets; actual functions see completed prior field."""
    if owner_certified is not True or type(raw)is not bytes or type(old_start)is not tuple or len(old_start)!=len(raw)+1 or not callable(start_gate)or not callable(end_gate):
        raise ValueError("actual complete decoded boundary law")
    a=tuple(rational(w)*rational(start_gate(raw,i))for i,w in enumerate(old_start))
    b=tuple(rational(end_gate(raw,i))for i in range(len(raw)+1))
    return a,b

class DirectConditioned(Conditioned):
    """Exact low-retention general fallback: evaluate actual positive
    remaining old hazard path from each start/current state. No full
    boundary×state tail table. Can cost quadratic, explicitly priced."""
    def __init__(self,L,raw,H,start,end,*,initial=None,owner_certified=False):
        if owner_certified is not True or type(raw)is not bytes or type(H)not in(Finite,SuffixMachine)or H.L is not L or type(start)is not tuple or type(end)is not tuple:
            raise ValueError("actual complete conditioned path law")
        H.check();self.L=L;self.A=A=Exact(L);self.raw=raw;self.n=len(raw);self.M=H;self.H=Arena(L);self.live=False
        self.start=self.end=self.initial=self.T=self.S=self.active=();self.Z=F(0);self.reachable=0;self.tail_visits=0;n=self.n
        if len(start)!=n+1 or len(end)!=n+1:raise ValueError("actual complete physical boundary extent")
        if initial is not None and(type(initial)is not tuple or len(initial)!=n+1 or any(not nat(q)or q>=H.n for q in initial)):
            raise ValueError("actual complete start state extent")
        try:
            self.start=tuple(A.f(rational(w))for w in start);self.end=tuple(A.f(rational(w))for w in end)
            self.initial=(H.initial,)*(n+1)if initial is None else initial
            self.common=self.initial[0]if all(q==self.initial[0]for q in self.initial)else None
            self.H.add(5+3*(n+1)+sum(cells(w)for w in self.start+self.end))
            S=[];K=[];Z=F(0)
            for i,w in enumerate(self.start):
                z=A.mul(w,self._tail(i,self.initial[i]))if w else F(0)
                self.H.add(1+cells(z));S.append(z);Z=A.add(Z,z)
                if z:self.H.add(1);K.append(i)
            self.H.add(cells(Z));self.S=tuple(S);self.active=tuple(K);self.Z=Z;self.live=True
        except BaseException:self.close();raise
    def _tail(self,i,q):
        A=self.A;v=F(1);z=F(0)
        for j in range(i,self.n+1):
            self.L.charge();self.tail_visits+=1
            h=self.M.hazard(q)if j<self.n else F(1)
            if self.end[j] and h:z=A.add(z,A.mul(v,A.mul(h,self.end[j])))
            if j==self.n or h==1:break
            v=A.mul(v,1-h);q=self.M.step(q,self.raw[j])
        return z
    def receipt(self):
        self.check();return dict(kind="conditioned_direct",raw_bytes=self.n,active_starts=len(self.active),
            hazard_states=self.M.n,tail_visits=self.tail_visits,common_initial=self.common is not None,named_cells=self.H.n)

def rhv_machine(L,H,*,owner_certified=False):
    """Actual RHV1 longest nonempty suffix priority, optional
    field-start override. Exact same law as raw_prefix_hazard.Hazard."""
    from raw_prefix_hazard import Hazard
    if owner_certified is not True or type(H)is not Hazard:raise ValueError("actual decoded RHV1 hazard")
    R=tuple(sorted(H.rows.items(),key=lambda x:(-len(x[0]),x[0])))
    D=Suffix(H.default,H.default if H.start is None else H.start,R)
    M=SuffixMachine(L,D,owner_certified=True);M.rhv_wire=H.wire();M.rhv_default=H.default;return M

def provider(L,raw,H,start,end,*,initial=None,mode="backward",fallback=False,owner_certified=False):
    """Same-law explicit execution route. Backward reachable-state
    cache normally serves repeated prefix queries; direct low-memory
    fallback only on actual caller-approved resource refusal, with
    all attempted setup work charged. Never substitute unconditioned
    old donor except from a COMPLETE actual Z=0 result.
    """
    if owner_certified is not True or mode not in("backward","direct")or type(fallback)is not bool:raise ValueError("actual conditioned execution policy")
    if mode=="direct":return DirectConditioned(L,raw,H,start,end,initial=initial,owner_certified=True)
    try:return Conditioned(L,raw,H,start,end,initial=initial,owner_certified=True)
    except Refused:
        if not fallback:raise
        return DirectConditioned(L,raw,H,start,end,initial=initial,owner_certified=True)

