"""Exact causal temporal selectors on actual address WRITE history.

Age interval specialization and general pure typed positional predicate.
No current target is available to a read. An alias written later
receives the new actual address-write stamp, not its latent birth time.
"""
from dataclasses import dataclass
from causal_native_package import u,blob,Reader as Code,finish,NAT,BOOL
from pst_memory_bridge import Schema,Signature,Transaction,EVENT_TYPES,event_args
from role_binder_program import type_wire,type_read,value_wire,value_read
from dynamic_edit_compiler import ABSENT
from predictive_state_operations import Refused
from latent_role_program import read_flag
import role_operator_library as RLL

@dataclass(frozen=True)
class Age:
    lo:int=1
    hi:object=None # inclusive, None unbounded
    def __post_init__(self):
        if type(self.lo)is not int or self.lo<1 or self.hi is not None and (type(self.hi)is not int or self.hi<self.lo):raise ValueError("actual positive causal age interval")
    def wire(self):return u(self.lo)+(b"\0"if self.hi is None else b"\1"+u(self.hi))
    @classmethod
    def read(cls,R):return cls(R.uint(),R.uint()if read_flag(R)else None)

# Generic total finite typed arithmetic, not a fixed lag enumeration.
# Division remainder with zero divisor explicitly returns dividend.
PS=RLL.CTX_S+(Signature((NAT,NAT),NAT),Signature((NAT,NAT),NAT))
PP=RLL.CTX_P+(lambda a,p:a[0]*a[1],lambda a,p:a[0]%a[1]if a[1]else a[0])
MUL=len(RLL.CTX_S)

@dataclass(frozen=True)
class PositionTest:
    """Pure typed predicate inputs (write_index,read_index,age),
    optionally followed by actual WRITE observed event fields and
    latest committed READ-prefix event fields. These never include
    the current target. Generic direct history scan exact fallback.
    """
    events:bool
    atoms:tuple
    tx:Transaction
    def __post_init__(self):
        A=tuple((t,v)for t,v in self.atoms)
        if type(self.events)is not bool or not isinstance(self.tx,Transaction):raise ValueError("actual typed temporal predicate")
        T=tuple(t for t,v in A);E=Schema((NAT,NAT,NAT)+(EVENT_TYPES+EVENT_TYPES if self.events else()),T,(),(),PS)
        if any(E.check(t,v)!=v for t,v in A)or self.tx.validate(E,True)!=(BOOL,):raise ValueError("actual total temporal predicate")
        for t,v in A:type_wire(t);value_wire(t,v)
        object.__setattr__(self,"atoms",A);object.__setattr__(self,"E",E)
    def wire(self):return bytes((self.events,))+u(len(self.atoms))+b"".join(type_wire(t)+value_wire(t,v)for t,v in self.atoms)+blob(self.tx.wire())
    @classmethod
    def read(cls,w):
        R=Code(w);e=read_flag(R);A=[]
        for _ in range(R.uint()):
            t=type_read(R);A.append((t,value_read(t,R)))
        X=cls(e,tuple(A),Transaction.read(R.blob()));finish(R,X.wire());return X
    def accepts(self,s,t,event,L):
        a=s.time
        if not 0<=a<t or t.bit_length()>L.bits:raise ValueError("actual finite causal time")
        V=(a,t,t-a);used=0
        if self.events:
            if s.event is None:raise AssertionError("actual stored write event")
            e=event_args(event);V+=s.event+e;used=event_extent(s.event)+event_extent(e)
            if used>L.capture_bytes:raise Refused("actual temporal event scratch bytes")
        def param(k):
            if k[0]=="atom":return self.atoms[k[1]][1]
            i=k[1]
            def apply(args,p):
                nonlocal used
                n=min(len(args[0]),args[1])if i in(1,2)else len(args[0])+len(args[1])if i==4 else 0
                if used+n>L.capture_bytes:raise Refused("actual temporal byte construction cap")
                used+=n;L.work(1+n,used,"actual temporal typed operation")
                if i==MUL and args[0] and args[1] and args[0].bit_length()+args[1].bit_length()>L.bits+1:raise Refused("actual temporal multiplication limb cap")
                z=PP[i](args,p)
                if type(z)is int and z.bit_length()>L.bits:raise Refused("actual temporal integer magnitude")
                from fractions import Fraction
                if isinstance(z,Fraction):L.checked(z)
                return z
            return apply
        (z,)=self.tx.run(self.E,V,RLL.PureAccess(L),param,ABSENT,True);return z

def normalize(f):
    if f is None or isinstance(f,Age)and f.lo==1 and f.hi is None:return None
    if not isinstance(f,(Age,PositionTest)):raise ValueError("actual temporal selector")
    return f
def wire(f):
    f=normalize(f)
    if f is None:return b"\0"
    if isinstance(f,Age):return b"\1"+f.wire()
    return b"\2"+blob(f.wire())
def read(R):
    t=R.raw(1)[0]
    if t==0:return None
    if t==1:return Age.read(R)
    if t==2:return PositionTest.read(R.blob())
    raise ValueError("actual temporal selector code")

def event_extent(V):
    if len(V)!=len(EVENT_TYPES):raise ValueError("actual event representation")
    return sum(len(value_wire(t,v))for t,v in zip(EVENT_TYPES,V))

@dataclass(frozen=True)
class Stamp:
    id:int
    time:int
    event:object=None
    nbytes:int=0

def identity(x):return x.id if isinstance(x,Stamp)else x
def payload(x):return x.nbytes if isinstance(x,Stamp)else 0
def stamp_shape(t,event,events,L):
    if type(t)is not int or t<0 or t.bit_length()>L.bits:raise Refused("actual causal position limb cap")
    E=event_args(event)if events else None;n=len(u(t))+(event_extent(E)if E is not None else 0)
    return E,n
def stamp(ids,t,event,events,L):
    E,n=stamp_shape(t,event,events,L)
    if len(ids)*n>L.capture_bytes:raise Refused("actual stamped write named payload")
    return tuple(Stamp(i,t,E,n)for i in ids)

def bisect_time(A,t,right,L):
    a=0;b=len(A)
    while a<b:
        m=(a+b)//2;L.work(1,0,"actual timestamp binary search")
        v=A[m].time
        if v<t or right and v==t:a=m+1
        else:b=m
    return a
def select(A,f,all_handles,t,event,L,cap=None):
    """Actual earlier address records in insertion order. Membership
    filter precedes latest/all, actual alias multiplicities intact."""
    if not A:return ()
    if cap is None:cap=L.handles
    if f is None:
        n=len(A)if all_handles else 1
        if n>cap:raise Refused("actual temporal selected argument references")
        Z=A if all_handles else A[-1:]
        if not isinstance(A[0],Stamp):return Z
        L.work(n,n,"actual temporal selected handle IDs");return tuple(map(identity,Z))
    if not isinstance(A[0],Stamp):raise AssertionError("actual stamped temporal namespace")
    if isinstance(f,Age):
        a=0 if f.hi is None else bisect_time(A,t-f.hi,False,L)
        b=bisect_time(A,t-f.lo,True,L)
        if a>=b:return ()
        n=b-a if all_handles else 1
        if n>cap:raise Refused("actual eligible temporal argument references")
        L.work(n,n,"actual eligible temporal handle IDs")
        return tuple(A[i].id for i in range(a,b))if all_handles else(A[b-1].id,)
    B=[]
    for x in A if all_handles else reversed(A):
        L.work(1,0,"actual pure temporal membership")
        if f.accepts(x,t,event,L):
            if len(B)>=cap:raise Refused("actual predicate temporal argument refs")
            if not all_handles:return(x.id,)
            B.append(x.id)
    return tuple(B)

def prune_index(A,max_min_age,next_read,L):
    """Exact future latest interval retention (no all/count/predicate
    clients on namespace). Keep newest record mature under every
    installed lower-age threshold, plus all younger records.
    Earlier records can never beat that mature record, even when
    an upper-age window expires: they are still older.
    """
    if not A or max_min_age is None:return 0
    if not isinstance(A[0],Stamp):raise AssertionError("actual timestamp retention")
    return max(0,bisect_time(A,next_read-max_min_age,True,L)-1)
def prune_latest(A,max_min_age,next_read,L):
    i=prune_index(A,max_min_age,next_read,L);return A[i:]if i else A

