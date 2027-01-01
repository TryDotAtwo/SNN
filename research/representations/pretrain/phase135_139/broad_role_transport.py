"""Broad neutral mass transport, causal conditional role bank.

BRC1: exact binary specialization shares the existing RLL conditional
operation/program/provider ABI. Full alphabet emission, no paired byte
support. Channel also supplies arbitrary finite categorical transport,
including actual priority-mixture fallback for general couplings.

Source only; no corpus, measurements or heuristic acceptance.
"""
from dataclasses import dataclass,replace
from fractions import Fraction as F
from math import gcd,prod
from functools import reduce
from itertools import product
from collections import defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Refused
from pst_structured_memory_model import guard_wire,guard_read
from pst_memory_bridge import Guard
from latent_role_program import Writer,Role,Limits,read_flag,exact
from role_old_law import old_definition
import role_operator_library as RLL

FULL=(1<<256)-1
def normalize(t):
    t=tuple(t)
    if not t or any(type(x)is not int or x<=0 for x in t):raise ValueError("actual positive carrier tickets")
    g=reduce(gcd,t);return tuple(x//g for x in t)
def zmask(A):return sum(1<<x for x in A)
def members(A):return tuple(RLL.bits(A))
def mask_codec(A):
    if type(A)is not int or A<=0 or A>=FULL:raise ValueError("actual nonempty proper alphabet group")
    D=(b"\0"+RLL.mask_wire(A),b"\1"+RLL.mask_wire(FULL^A),b"\2"+A.to_bytes(32,"little"))
    return min(D,key=lambda x:(len(x),x))
def mask_decode(R):
    t=R.raw(1)[0]
    if t==0:A=RLL.mask_read(R,256)
    elif t==1:A=FULL^RLL.mask_read(R,256)
    elif t==2:A=int.from_bytes(R.raw(32),"little")
    else:raise ValueError("actual alphabet subset code")
    if not 0<A<FULL:raise ValueError("actual proper subset")
    return A
def group_codec(A):
    """Actual ordered partition, full alphabet including unseen bytes."""
    if len(A)==1:return b"\0"
    if len(A)==2:return b"\1"+mask_codec(A[0])
    label=bytearray(256)
    for i,m in enumerate(A):
        for x in members(m):label[x]=i
    p=b"\2"+u(len(A))+b"".join(RLL.mask_wire(m)for m in A[:-1])
    q=b"\3"+bytes(label)
    return min((p,q),key=lambda x:(len(x),x))
def group_decode(R):
    t=R.raw(1)[0]
    if t==0:return (FULL,)
    if t==1:m=mask_decode(R);return m,FULL^m
    if t==2:
        n=R.uint()
        if not 3<=n<=256:raise ValueError("actual group count")
        A=tuple(RLL.mask_read(R,256)for _ in range(n-1));return A+(FULL^zmask_union(A),)
    if t==3:
        L=R.raw(256);A=[0]*(max(L)+1)
        for x,i in enumerate(L):A[i]|=1<<x
        return tuple(A)
    raise ValueError("actual group layout")
def zmask_union(A):
    z=0
    for m in A:z|=m
    return z

@dataclass(frozen=True)
class Route:
    """A finite learned priority prefix. Remaining cells are completed
    in row-major order. Empty prefix = monotone northwest corner."""
    order:tuple=()
    def __post_init__(self):
        A=tuple(tuple(v)for v in self.order)
        if any(len(x)!=2 or any(type(i)is not int or i<0 for i in x)for x in A)or len(set(A))!=len(A):raise ValueError("actual transport priority")
        object.__setattr__(self,"order",A)
    def wire(self):return u(len(self.order))+b"".join(u(i)+u(j)for i,j in self.order)
    @classmethod
    def read(cls,R):return cls(tuple((R.uint(),R.uint())for _ in range(R.uint())))

@dataclass(frozen=True)
class Channel:
    groups:tuple # actual ordered disjoint byte masks
    tickets:tuple=(1,1)
    routes:tuple=() # (Route,positive weight), optional priority mixture
    def __post_init__(self):
        A=tuple(self.groups);T=normalize(self.tickets);D={}
        if not A or len(A)>256 or any(type(m)is not int or not 0<m<=FULL for m in A)or zmask_union(A)!=FULL or sum(m.bit_count()for m in A)!=256:raise ValueError("actual complete alphabet partition")
        for r,t in self.routes:
            if not isinstance(r,Route)or type(t)is not int or t<1 or any(i>=len(T)or j>=len(A)for i,j in r.order):raise ValueError("actual carrier transport route")
            D[r]=D.get(r,0)+t
        R=tuple(sorted(D,key=lambda r:r.wire()));U=normalize(tuple(D[r]for r in R))if R else ()
        Q=tuple(zip(R,U))
        if Q==((Route(),1),):Q=()
        label=[0]*256
        for i,m in enumerate(A):
            for y in members(m):label[y]=i
        object.__setattr__(self,"groups",A);object.__setattr__(self,"tickets",T);object.__setattr__(self,"routes",Q)
        object.__setattr__(self,"label",tuple(label));object.__setattr__(self,"prior",tuple(F(x,sum(T))for x in T))
    @classmethod
    def fair(cls,mask):return cls((mask,FULL^mask))
    @property
    def K(self):return len(self.tickets)
    @property
    def binary_set(self):return self.K==2 and self.tickets==(1,1)and len(self.groups)==2 and not self.routes
    def wire(self):
        if self.binary_set:return b"\0"+mask_codec(self.groups[0])
        return b"\1"+group_codec(self.groups)+u(self.K)+b"".join(map(u,self.tickets))+u(len(self.routes))+b"".join(r.wire()+u(t)for r,t in self.routes)
    @classmethod
    def read(cls,w):
        R=Code(w);t=R.raw(1)[0]
        if t==0:X=cls.fair(mask_decode(R))
        elif t==1:A=group_decode(R);T=tuple(R.uint()for _ in range(R.uint()));Q=tuple((Route.read(R),R.uint())for _ in range(R.uint()));X=cls(A,T,Q)
        else:raise ValueError("actual carrier channel")
        finish(R,X.wire());return X
    def mass(self,B,L):
        if len(B)!=256:raise ValueError("actual base byte row")
        q=[F(0)]*len(self.groups)
        for y,b in enumerate(B):
            b=L.checked(b)
            if b<0:raise ValueError("actual nonnegative base law")
            q[self.label[y]]=L.add(q[self.label[y]],b)
        if sum(q)!=1:raise ValueError("actual proper base law")
        return tuple(q)
    def transport(self,q,L):
        """Exact coupling, column q, row fixed pi. Sparse merge on
        actual quantile route; explicit priority mixture optional.
        Return rows as sparse (group,mass) maps, no K*256 dense table.
        """
        q=tuple(map(L.checked,q));P=tuple(map(L.checked,self.prior))
        if len(q)!=len(self.groups)or min(q)<0 or sum(q)!=1:raise ValueError("actual base group mass")
        if self.K+len(q)>L.cells:raise Refused("actual carrier marginal payload")
        R=self.routes or ((Route(),1),);T=sum(t for r,t in R);D=[{}for _ in P];count=0
        for r,w in R:
            if len(r.order)>L.cells:raise Refused("actual priority route payload")
            a=list(P);b=list(q);f=L.checked(F(w,T))
            def take(i,j):
                nonlocal count
                L.work(1,count+len(a)+len(b),"actual carrier transport cell")
                x=min(a[i],b[j])
                if not x:return
                if j not in D[i]:
                    if count>=L.cells:raise Refused("actual transport support payload")
                    count+=1
                D[i][j]=L.add(D[i].get(j,F(0)),L.mul(f,x));a[i]=L.add(a[i],-x);b[j]=L.add(b[j],-x)
            for i,j in r.order:take(i,j)
            # Remaining complete north-west allocation; skipped
            # prefix edges already saturated a row or column.
            i=j=0
            while i<len(a)and j<len(b):
                take(i,j)
                if not a[i]:i+=1
                elif not b[j]:j+=1
                else:raise AssertionError("actual saturated marginal")
            if any(a)or any(b):raise AssertionError("actual completed transport marginals")
        return tuple(D)
    def unary(self,q,g,L):
        """Observed group relative likelihood e_z(y)/B(y)."""
        index(g,len(self.groups));q=tuple(map(L.checked,q))
        if len(q)!=len(self.groups)or min(q)<0 or sum(q)!=1 or q[g]<=0:raise ValueError("actual observed positive group")
        if self.binary_set:
            m=L.div(min(q[g],1-q[g]),q[g]);m=m if g==0 else -m
            return L.add(1,m),L.add(1,-m)
        D=self.transport(q,L);return tuple(L.div(D[z].get(g,F(0)),L.mul(self.prior[z],q[g]))for z in range(self.K))
    def decode_row(self,B,p,L):
        """Proper probability row from any actual conditional carrier
        prior p. Zero old bytes remain zero; reserve follows p/pi."""
        p=tuple(map(L.checked,p))
        if len(p)!=self.K or min(p)<0 or sum(p)!=1:raise ValueError("actual conditional carrier prior")
        q=self.mass(B,L);D=self.transport(q,L);r=[F(0)]*len(q)
        for z,a in enumerate(D):
            c=L.div(p[z],self.prior[z])
            for g,v in a.items():r[g]=L.add(r[g],L.mul(c,v))
        return tuple(L.mul(B[y],L.div(r[g],q[g]))if q[g]else F(0)for y,g in enumerate(self.label))
    def exact_unary(self,B,y,L):
        index(y,256);return self.unary(self.mass(B,L),self.label[y],L)
    def set_mean(self,y,q):
        """Positive directed q=B(group0) endpoints, binary set path.
        Handles q=0/1 with same exact formula on possible observation.
        Source must certify actual observed group positive; optional
        target lower bound tightens the relevant side."""
        if not self.binary_set:raise ValueError("actual binary set channel")
        index(y,256);lo,hi=map(exact,q)
        if not 0<=lo<=hi<=1:raise ValueError("actual directed set mass")
        g=self.label[y];a,b=(lo,hi)if g==0 else(1-hi,1-lo)
        if b<=0:raise ValueError("actual impossible observed group")
        f=lambda t:min(F(1),(1-t)/t)if t else F(1)
        m,n=f(b),f(a)
        return (m,n)if g==0 else(-n,-m)
    def quantile_unary_box(self,g,c,q,L):
        """Directed local group cumulative and group mass endpoints.
        Exact positive boxes; no correlation assumption. Only default
        monotone transport, not arbitrary priority mixture."""
        if self.routes:raise Refused("actual priority mixture needs full directed transport marginals")
        index(g,len(self.groups));a,b=map(L.checked,c);d,e=map(L.checked,q)
        if not 0<=a<=b<=1 or not 0<=d<=e<=1 or not e or a+d>1:raise ValueError("actual group cumulative/mass box")
        p=F(0);out=[]
        for z in self.prior:
            t=L.add(p,z)
            lo=max(F(0),min(t,a+d)-max(p,b))
            hi=max(F(0),min(t,b+e)-max(p,a))
            l=L.div(lo,L.mul(e,z));h=L.div(hi,L.mul(d,z))if d else L.div(1,z)
            out.append((l,min(h,L.div(1,z))));p=t
        return tuple(out)
    def max_ratio(self):return F(1,min(self.prior))
    def information_lower_binary(self,q):
        """Exact squared maximal correlation for fair set under
        neutral law. Zero if group degenerate."""
        q=exact(q)
        if not 0<=q<=1:raise ValueError("actual group mass")
        return F(0)if q in(0,1)else min(q,1-q)/max(q,1-q)

@dataclass(frozen=True)
class BroadRole:
    guard:object
    writer:object
    channel:int
    def __post_init__(self):
        if self.guard is not None and not isinstance(self.guard,Guard)or self.writer is not None and not isinstance(self.writer,Writer)or type(self.channel)is not int or self.channel<0:raise ValueError("actual broad role")
    @property
    def pair(self):return (0,1) # inert source graph adapter only
    @property
    def strength(self):return F(0)
    @property
    def call(self):return None
    def wire(self):return blob(guard_wire(self.guard))+(b"\0"if self.writer is None else b"\1"+self.writer.wire())+u(self.channel)
    @classmethod
    def read(cls,w):
        R=Code(w);g=guard_read(R.blob());v=Writer.read(R)if read_flag(R)else None;X=cls(g,v,R.uint());finish(R,X.wire());return X

class BroadBinary:
    """One original old CP, actual learned channels, RLL operation
    library, public causal policies. Mode 0 full correlated latent,
    mode 1 detached neutral posterior, mode 2 hard public group map
    (actual most probable neutral state; deterministic tie).
    """
    def __init__(self,old,channels,bank,programs,roles,policies,mode=0):
        self.old=old;self.channels=tuple(channels);self.bank=bank;self.programs=tuple(programs);self.roles=tuple(roles);self.policies=tuple(policies);self.mode=mode
        if type(mode)is not int or mode not in(0,1,2)or not self.channels or any(not isinstance(c,Channel)or c.tickets!=(1,1)for c in self.channels)or any(not isinstance(r,BroadRole)for r in self.roles):raise ValueError("actual broad binary bank")
        for r in self.roles:index(r.channel,len(self.channels))
        # Reuse authoritative RLL validation; inert pairs are not
        # stored in BRC1 physical CP or used for probabilities.
        M=RLL.LibraryModel(old,bank,self.programs,tuple(Role(r.guard,(0,1),F(0),r.writer,None)for r in self.roles),self.policies)
        self.order=M.order;self.base=M.base
    def wire(self):
        return b"BRC1"+blob(self.old)+bytes((self.mode,))+u(len(self.channels))+b"".join(blob(c.wire())for c in self.channels)+blob(self.bank.wire())+u(len(self.programs))+b"".join(blob(x.wire())for x in self.programs)+u(len(self.roles))+b"".join(blob(r.wire())+blob(RLL.policy_wire(p))for r,p in zip(self.roles,self.policies))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"BRC1":raise ValueError("actual broad binary CP")
        O=R.blob();m=R.raw(1)[0];C=tuple(Channel.read(R.blob())for _ in range(R.uint()));B=RLL.FunctionBank.read(R.blob());P=tuple(RLL.Program.read(R.blob())for _ in range(R.uint()));A=[];Q=[]
        for _ in range(R.uint()):A.append(BroadRole.read(R.blob()));Q.append(RLL.policy_read(R.blob(),O))
        X=cls(O,C,B,P,A,Q,m);finish(R,X.wire());return X
    def serialized_bytes(self):return len(self.wire())
    def with_mode(self,m):return BroadBinary(self.old,self.channels,self.bank,self.programs,self.roles,self.policies,m)
    @classmethod
    def from_library(cls,M,channels,assignment=None,mode=0):
        C=tuple(channels);I=tuple(assignment)if assignment is not None else(0,)*len(M.roles)
        if len(I)!=len(M.roles):raise ValueError("actual role channel assignment")
        return cls(M.old,C,M.bank,M.programs,tuple(BroadRole(r.guard,r.writer,i)for r,i in zip(M.roles,I)),M.policies,mode)
    def reader(self,resources,limits,gate_cap,ref_cap):return BinaryOnline(self,resources,limits,gate_cap,ref_cap)

class BinaryOnline(RLL.Online):
    def law(self):
        self.check();B=tuple(a for a,b in self.old.weights());p=self.P.pending
        if p is None:return B
        Q,g=self.prepare();m=Q.mean(g.V);C=self.M.channels[self.M.roles[p.role].channel];L=self.L
        return C.decode_row(B,(L.div(L.add(1,m),2),L.div(L.add(1,-m),2)),L)
    def observe(self,y):
        self.check();index(y,256);p=self.P.pending;e=self.old.event(y);L=self.L
        try:
            if p is None:
                a,b=self.old.observe(y)
                if a!=b:raise AssertionError("actual exact old target")
                self.P.after(y,e);return a
            Q,g=self.prepare();C=self.M.channels[self.M.roles[p.role].channel];B=tuple(a for a,b in self.old.weights());w=C.exact_unary(B,y,L)
            r=Q.step(g.V,w);Q.drop(g.drop_after)
            if r<=0:raise AssertionError("actual broad positive reserve")
            if self.M.mode:
                Q=self.Q.clone()
                if self.M.mode==2:w=(F(2),F(0))if w[0]>=w[1]else(F(0),F(2))
                if Q.step(RLL.GateVariable(g.V.id,None,()),w)!=1:raise AssertionError("actual neutral/hard control normalization")
            a,b=self.old.observe(y)
            if a!=b:raise AssertionError("actual exact old target")
            j=self.P.next_id;dead=self.P.commit(RLL.Logical(j,p.role));self.handles[j]=g.V.id
            Q.drop(self.handles.pop(v)for v in dead);self.next_latent=g.V.id+1
            self.P.after(y,e);self.Q=Q;z=L.mul(a,r)
            if not 0<z<=1:raise AssertionError("actual proper broad target")
            return z
        except BaseException:self.failed=True;raise

def binary_gates(M,S,L,gate_cap,ref_cap):
    for r in RLL.source_gates(M,S,L,gate_cap,ref_cap):
        if r.role is None:yield r
        else:
            C=M.channels[M.roles[r.role].channel]
            # Every byte emitted via actual broad channel, no old
            # paired support certificate. Sign field is inert here.
            yield replace(r,sign=1 if C.label[r.byte]==0 else -1)

def binary_partition(M,gates,unary,L,side=0):
    """Full actual source relative law; unary(r,C) supplies
    (lo,hi) pairs for each actual carrier state. For correlated
    mode positive endpoint multiplication is sound. Detached/hard
    modes require exact means here; interval evaluator may use
    a separately certified monotone local factor relaxation."""
    if side not in(-1,0,1)or M.mode and side:raise Refused("actual detached directed score needs explicit interval policy")
    n=-1;Q=None;A=None
    for r in gates:
        if r.doc!=n:n=r.doc;Q=RLL.LibraryPosterior(L);A=Q
        if r.role is None:
            if M.mode and A is Q:A=Q.clone()
            if A.step(r.V,(F(1),F(1)))!=1:raise AssertionError("actual proper internal gate")
            A.drop(r.drop_after);continue
        C=M.channels[M.roles[r.role].channel];I=tuple(tuple(map(L.checked,x))for x in unary(r,C))
        if len(I)!=2 or any(not 0<=a<=b<=2 or side==0 and a!=b for a,b in I):raise ValueError("actual broad source unary endpoints")
        w=tuple(a if side<=0 else b for a,b in I)
        if M.mode and A is Q:A=Q.clone()
        z=A.step(r.V,w);yield z
        if not z:return
        if M.mode:
            if M.mode==2:w=(F(2),F(0))if w[0]>=w[1]else(F(0),F(2))
            if Q.step(RLL.GateVariable(r.V.id,None,()),w)!=1:raise AssertionError("actual same neutral control")
            Q.drop(r.drop_after);A=Q
        else:A.drop(r.drop_after)

