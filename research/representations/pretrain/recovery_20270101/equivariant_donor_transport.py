"""Finite equivariant relative donor-state transport, same raw support.

Every actual prior donor record has ordered typed opaque root/value
ports. A complete observed event has ordered typed opaque operands and
actual decoded causal type. Shared guards use only its type and typed
EQUALITY/INEQUALITY between actual ports, never any raw name/record ID.
An arbitrary finite map transports each donor's state after observation.
A new donor is inserted AFTER transport, with an independently decoded
birth state. Noncommuting maps retain relative event order; additive
clock is only one special transport representation. State score is
strictly positive integer tickets, multiplying the actual old LDP
age score. Complete prior raw renderer support and old reserve unchanged.

Equivariance: simultaneous per-type bijection of all opaque names
preserves all guards and state trajectories by induction. Raw renderer
and old lexical law may themselves be spelling dependent. Conditional
correction can distinguish histories with same instantaneous features,
old donor bag/age scores and same unordered relation-event counts if
ordered transport differs. No claim against a full history observer:
matching aggregate weighted donor counts is exactly equivalent.

General typed finite map bank, exact Moore score-observable quotient
under all declared map words (context-free route availability is an
overapprox), no raw data or runtime benchmark. Source-specific native
marker acquisition and general exact bag execution are separate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import reduce
from math import gcd
from causal_native_package import Reader,u,blob,finish,index


def integer(v):
    if type(v)is not int or v<0:raise ValueError('actual finite physical ID')
    return v

def values(A):
    A=tuple(A)
    if any(type(t)is not int or t<0 or type(w)is not bytes for t,w in A):raise ValueError('actual typed opaque observed names')
    return A

@dataclass(frozen=True)
class Record:
    root:tuple
    donor:tuple
    def __post_init__(self):object.__setattr__(self,'root',values(self.root));object.__setattr__(self,'donor',values(self.donor))

@dataclass(frozen=True)
class Event:
    type_id:int
    operands:tuple
    def __post_init__(self):integer(self.type_id);object.__setattr__(self,'operands',values(self.operands))

@dataclass(frozen=True,order=True)
class Port:
    kind:int # 0 actual prior record root;1 donor value;2 observed event operand
    i:int
    def __post_init__(self):
        integer(self.i)
        if type(self.kind)is not int or self.kind not in(0,1,2):raise ValueError('actual typed relative role port')
    def read_value(self,R,E):
        A=(R.root,R.donor,E.operands)[self.kind];return A[self.i]if self.i<len(A)else None
    def wire(self):return u(3*self.i+self.kind)
    @classmethod
    def read(cls,R):
        i,k=divmod(R.uint(),3);return cls(k,i)

@dataclass(frozen=True,order=True)
class Equal:
    left:Port
    right:Port
    equal:bool=True
    def __post_init__(self):
        if not isinstance(self.left,Port)or not isinstance(self.right,Port)or type(self.equal)is not bool:raise ValueError('actual typed role equality predicate')
        if self.right<self.left:a,b=self.left,self.right;object.__setattr__(self,'left',b);object.__setattr__(self,'right',a)
    def yes(self,R,E):
        a,b=self.left.read_value(R,E),self.right.read_value(R,E);return a is not None and b is not None and (a==b)==self.equal
    def wire(self):return self.left.wire()+self.right.wire()+bytes((int(self.equal),))
    @classmethod
    def read(cls,R):
        a,b,t=Port.read(R),Port.read(R),R.raw(1)[0]
        if t not in(0,1):raise ValueError('actual equality polarity')
        return cls(a,b,bool(t))

@dataclass(frozen=True)
class Guard:
    event_type:object=None
    tests:tuple=()
    def __post_init__(self):
        if self.event_type is not None:integer(self.event_type)
        if type(self.tests)is not tuple or any(not isinstance(x,Equal)for x in self.tests)or self.tests!=tuple(sorted(set(self.tests))):raise ValueError('actual anonymous typed guard conjunction')
    def yes(self,R,E):return (self.event_type is None or self.event_type==E.type_id)and all(x.yes(R,E)for x in self.tests)
    def wire(self):return u(0 if self.event_type is None else self.event_type+1)+u(len(self.tests))+b''.join(x.wire()for x in self.tests)
    @classmethod
    def read(cls,R):
        t=R.uint();return cls(t-1 if t else None,tuple(Equal.read(R)for _ in range(R.uint())))

@dataclass(frozen=True)
class Map:
    outputs:tuple
    def __post_init__(self):
        A=tuple(self.outputs)
        if not A or any(type(q)is not int or not 0<=q<len(A)for q in A):raise ValueError('actual arbitrary total finite state operation')
        object.__setattr__(self,'outputs',A)
    def __call__(self,q):return self.outputs[index(q,len(self.outputs))]
    def wire(self):
        A=self.outputs;n=len(A);b=(n-1).bit_length();V=[]
        if A==tuple(range(n)):V.append(b'\0')
        if len(set(A))==1:V.append(b'\1'+u(A[0]))
        J=tuple((i,q)for i,q in enumerate(A)if i!=q);V.append(b'\2'+u(len(J))+b''.join(u(i)+u(q)for i,q in J))
        # Canonical packed coordinate representation of arbitrary map.
        z=sum(q<<(i*b)for i,q in enumerate(A));V.append(b'\3'+z.to_bytes((n*b+7)//8,'little'))
        return min(V,key=lambda w:(len(w),w))
    @classmethod
    def read(cls,R,n):
        t=R.raw(1)[0]
        if t==0:A=tuple(range(n))
        elif t==1:A=(R.uint(),)*n
        elif t==2:
            A=list(range(n));seen=set()
            for _ in range(R.uint()):
                i=index(R.uint(),n);q=R.uint()
                if i in seen:raise ValueError('actual unique sparse map row')
                seen.add(i);A[i]=q
            A=tuple(A)
        elif t==3:
            b=(n-1).bit_length();z=int.from_bytes(R.raw((n*b+7)//8),'little');A=tuple((z>>(i*b))&((1<<b)-1)for i in range(n))
        else:raise ValueError('actual finite state map code')
        return cls(A)

@dataclass(frozen=True)
class Rule:
    guard:Guard
    map_id:int
    def __post_init__(self):
        if not isinstance(self.guard,Guard):raise ValueError('actual shared relative event route')
        integer(self.map_id)
    def wire(self):return self.guard.wire()+u(self.map_id)
    @classmethod
    def read(cls,R):return cls(Guard.read(R),R.uint())

@dataclass(frozen=True)
class Birth:
    guard:Guard
    state:int
    def __post_init__(self):
        if not isinstance(self.guard,Guard):raise ValueError('actual typed birth route')
        integer(self.state)
    def wire(self):return self.guard.wire()+u(self.state)
    @classmethod
    def read(cls,R):return cls(Guard.read(R),R.uint())

@dataclass(frozen=True)
class Transport:
    score:tuple
    maps:tuple
    default:int=0
    rules:tuple=()
    initial:int=0
    births:tuple=()
    def __post_init__(self):
        V=tuple(self.score);n=len(V)
        if not V or any(type(v)is not int or v<=0 for v in V)or type(self.maps)is not tuple or not self.maps or any(not isinstance(m,Map)or len(m.outputs)!=n for m in self.maps):raise ValueError('actual positive state score and arbitrary finite map bank')
        d=reduce(gcd,V);object.__setattr__(self,'score',tuple(v//d for v in V));index(self.default,len(self.maps));index(self.initial,n)
        if type(self.rules)is not tuple or any(not isinstance(r,Rule)for r in self.rules)or len({r.guard for r in self.rules})!=len(self.rules)or type(self.births)is not tuple or any(not isinstance(r,Birth)for r in self.births)or len({r.guard for r in self.births})!=len(self.births):raise ValueError('actual ordered shared operation/birth dispatch')
        for r in self.rules:index(r.map_id,len(self.maps))
        for r in self.births:index(r.state,n)
    @classmethod
    def neutral(cls):return cls((1,),(Map((0,)),))
    @property
    def states(self):return len(self.score)
    def route(self,R,E):
        for r in self.rules:
            if r.guard.yes(R,E):return r.map_id
        return self.default
    def step(self,R,E,q):return self.maps[self.route(R,E)](q)
    def born(self,R,E):
        for r in self.births:
            if r.guard.yes(R,E):return r.state
        return self.initial
    def instantaneous(self,R,E):return self.initial if E is None else self.step(R,E,self.initial)
    def with_score(self,V):return Transport(tuple(V),self.maps,self.default,self.rules,self.initial,self.births)
    def replace(self,j,m):
        j=index(j,len(self.maps));return Transport(self.score,self.maps[:j]+(m,)+self.maps[j+1:],self.default,self.rules,self.initial,self.births)
    def split(self,j,q):
        """Neutral new state clone of one actual operation destination;
        projection to old state preserves every future score/history.
        Subsequent actual shared map/score edit can exploit it.
        """
        j=index(j,len(self.maps));q=index(q,self.states);target=self.maps[j](q);n=self.states;A=[]
        for i,m in enumerate(self.maps):
            V=list(m.outputs)+( [m(target)] )
            if i==j:V[q]=n
            A.append(Map(tuple(V)))
        return Transport(self.score+(self.score[target],),tuple(A),self.default,self.rules,self.initial,self.births),n
    def wire(self):
        return u(self.states)+b''.join(map(u,self.score))+u(len(self.maps))+b''.join(m.wire()for m in self.maps)+u(self.default)+u(len(self.rules))+b''.join(r.wire()for r in self.rules)+u(self.initial)+u(len(self.births))+b''.join(r.wire()for r in self.births)
    @classmethod
    def read(cls,R):
        n=R.uint();V=tuple(R.uint()for _ in range(n));M=tuple(Map.read(R,n)for _ in range(R.uint()));d=R.uint();A=tuple(Rule.read(R)for _ in range(R.uint()));i=R.uint();B=tuple(Birth.read(R)for _ in range(R.uint()));return cls(V,M,d,A,i,B)
    def compact(self):
        """Exact sufficient score-state quotient under all declared
        physical transition words. Actual restricted route language
        may permit smaller state; no global minimum-code claim.
        """
        J=tuple(dict.fromkeys((self.default,*(r.map_id for r in self.rules))));M=tuple(self.maps[j]for j in J);R=set((self.initial,*(r.state for r in self.births)));Q=list(R)
        while Q:
            q=Q.pop()
            for m in M:
                z=m(q)
                if z not in R:R.add(z);Q.append(z)
        H=tuple(sorted(R));C={q:self.score[q]for q in H}
        while True:
            D={};A={q:D.setdefault((C[q],tuple(C[m(q)]for m in M)),len(D))for q in H}
            if len(set(C.values()))==len(D):C=A;break
            C=A
        rep={};[rep.setdefault(C[q],q)for q in H];S=tuple(rep[k]for k in range(len(rep)));V=tuple(self.score[q]for q in S);A=[];I={}
        for j,m in zip(J,M):
            z=Map(tuple(C[m(q)]for q in S))
            try:i=A.index(z)
            except ValueError:i=len(A);A.append(z)
            I[j]=i
        return Transport(V,tuple(A),I[self.default],tuple(Rule(r.guard,I[r.map_id])for r in self.rules),C[self.initial],tuple(Birth(r.guard,C[r.state])for r in self.births))

@dataclass(frozen=True)
class Model:
    old:bytes # actual strongest LDP1 complete checkpoint
    transport:Transport
    current_only:bool=False
    def __post_init__(self):
        from positional_donor_model import Model as LDP
        LDP.read(self.old)
        if not isinstance(self.transport,Transport)or type(self.current_only)is not bool:raise ValueError('actual proper equivariant donor-state component')
        object.__setattr__(self,'transport',self.transport.compact())
    def wire(self):
        if min(self.transport.score)==max(self.transport.score):return self.old
        return b'LDT1'+blob(self.old)+bytes((int(self.current_only),))+self.transport.wire()
    @classmethod
    def read(cls,w):
        if w[:4]==b'LDP1':return cls(w,Transport.neutral())
        R=Reader(w)
        if R.raw(4)!=b'LDT1':raise ValueError('actual equivariant donor-state checkpoint')
        o=R.blob();b=R.raw(1)[0]
        if b not in(0,1):raise ValueError('actual retained/current-only state control')
        M=cls(o,Transport.read(R),bool(b));finish(R,M.wire());return M


def marker(set_guard,score=(1,1),clear_guard=None,*,clear_first=True):
    """One source-born neutral state-axis split with set and optional
    clear operation. Exact last-match native learner special case;
    general finite transport remains above. Birth state0 after update.
    """
    if not isinstance(set_guard,Guard)or clear_guard is not None and not isinstance(clear_guard,Guard)or type(clear_first)is not bool:raise ValueError('actual finite learned relative marker operations')
    A=(Map((0,1)),Map((1,1)));R=(Rule(set_guard,1),)
    if clear_guard is not None:
        A+=(Map((0,0)),);q=Rule(clear_guard,2);R=(q,)+R if clear_first else R+(q,)
    return Transport(tuple(score),A,0,R)
