"""Exact physical row layouts: capacity, conversion, and query-work planner.
Logical packed byte arena; Python object metadata/temporary ints are separate.
No statistical bank merge is performed by any operation."""
from dataclasses import dataclass
from itertools import product
from collections import Counter
import ctypes
from bank_layout_codec import width
class Capacity(Exception):pass
@dataclass(frozen=True)
class Option:
    name:object
    blob:bytes
    work:tuple=()
@dataclass(frozen=True)
class Point:
    memory:int
    work:tuple
    choices:tuple
def addvec(a,b):return tuple(x+y for x,y in zip(a,b))
def dominates(a,b):
    x=(a.memory,)+a.work;y=(b.memory,)+b.work
    return all(u<=v for u,v in zip(x,y))
def nondominated(A):
    R=[]
    for a in sorted(A,key=lambda a:(a.memory,a.work)):
        if any(dominates(b,a)for b in R):continue
        R=[b for b in R if not dominates(a,b)];R.append(a)
    return tuple(R)
def plan(rows,cap,work_caps=None,max_states=None):
    """Multiple-choice exact resource frontier. Work vector coordinates must
    come from caller's measured/declared consumer scenarios, not guessed weights.
    When frontier cap stops, return feasible witnessed min-byte plan if any and
    an honest unresolved status, not an infeasibility/optimality claim.
    """
    R=tuple(tuple(row)for row in rows);assert all(R)and all(R[i]for i in range(len(R)))
    d=len(R[0][0].work);assert all(len(o.work)==d and all(x>=0 for x in o.work)for r in R for o in r)
    assert cap>=0 and (work_caps is None or len(work_caps)==d)
    def ok(P):return P.memory<=cap and (work_caps is None or all(x<=b for x,b in zip(P.work,work_caps)))
    L=[0]*(len(R)+1);W=[(0,)*d]*(len(R)+1)
    for i in reversed(range(len(R))):
        L[i]=L[i+1]+min(len(o.blob)for o in R[i]);W[i]=addvec(W[i+1],tuple(min(o.work[k]for o in R[i])for k in range(d)))
    lo=Point(L[0],W[0],())
    if not ok(lo):return dict(resolved=True,frontier=(),lower=lo,reason='componentwise necessary lower bound')
    a=tuple(min(r,key=lambda o:(len(o.blob),o.work))for r in R)
    easy=Point(sum(len(o.blob)for o in a),tuple(sum(o.work[k]for o in a)for k in range(d)),a)
    # Byte-only objective, no latency coordinates: exact independent optimum.
    if not d:return dict(resolved=True,frontier=(easy,),lower=lo,steps=len(R))
    A=[Point(0,(0,)*d,())];steps=0
    for i,row in enumerate(R):
        B=[]
        for q in A:
            for o in row:
                p=Point(q.memory+len(o.blob),addvec(q.work,o.work),q.choices+(o,));steps+=1
                if ok(Point(p.memory+L[i+1],addvec(p.work,W[i+1]),())):B.append(p)
        A=nondominated(B)
        if not A:return dict(resolved=True,frontier=(),lower=lo,steps=steps)
        if max_states is not None and len(A)>max_states:
            return dict(resolved=False,frontier=(easy,)if ok(easy)else (),lower=lo,steps=steps,reason='declared frontier capacity')
    return dict(resolved=True,frontier=tuple(A),lower=lo,steps=steps)

class Arena:
    """Compact packed row arena, in-place two-direction bulk relocation.
    No second full arena. Directory is fixed K+1 little-endian offsets.
    Capacity refers to allocated packed byte buffers; Python scratch/object
    metadata are not a hard process RSS cap.
    """
    def __init__(self,K,capacity,scratch_cap=None):
        assert K>=1 and capacity>=0
        self.K=K;self.cap=capacity;self.w=width(capacity);self.buf=bytearray(capacity)
        self.dir=bytearray((K+1)*self.w);self.scratch_cap=scratch_cap;self.stat=Counter()
    def off(self,i):
        assert 0<=i<=self.K;w=self.w;return int.from_bytes(self.dir[i*w:(i+1)*w],'little')
    def used(self):return self.off(self.K)
    def view(self,i):
        assert 0<=i<self.K
        a,b=self.off(i),self.off(i+1);return memoryview(self.buf)[a:b]
    def read(self,i):return bytes(self.view(i))
    def bulk_replace(self,updates):
        U={int(i):bytes(z)for i,z in updates.items()};assert all(0<=i<self.K for i in U)
        if not U:return
        # Directory offset lists and incoming encoded rows logically charged;
        # ndarray/Python holders and codec decode work outside payload model.
        scratch=2*(self.K+1)*self.w+sum(map(len,U.values()))
        if self.scratch_cap is not None and scratch>self.scratch_cap:raise Capacity('logical relocation scratch')
        old=[self.off(i)for i in range(self.K+1)];new=[0]
        for i in range(self.K):new.append(new[-1]+(len(U[i])if i in U else old[i+1]-old[i]))
        if new[-1]>self.cap:raise Capacity(('arena',new[-1],self.cap))
        addr=ctypes.addressof(ctypes.c_char.from_buffer(self.buf)) if self.cap else None
        moved=0
        # Same-length unchanged rows. A left mover can overwrite an earlier
        # unchanged source ONLY if that earlier row is also left-moving.
        # Symmetric right movers. Changed sources unused, destinations written last.
        for i in range(self.K):
            n=old[i+1]-old[i]
            if i not in U and n and new[i]<old[i]:
                ctypes.memmove(addr+new[i],addr+old[i],n);moved+=n
        for i in range(self.K-1,-1,-1):
            n=old[i+1]-old[i]
            if i not in U and n and new[i]>old[i]:
                ctypes.memmove(addr+new[i],addr+old[i],n);moved+=n
        for i,z in U.items():self.buf[new[i]:new[i+1]]=z
        w=self.w
        for i,x in enumerate(new):
            if x!=old[i]:self.dir[i*w:(i+1)*w]=x.to_bytes(w,'little');self.stat['directory_writes']+=1
        self.stat['transactions']+=1;self.stat['bytes_moved']+=moved;self.stat['replacement_bytes']+=sum(map(len,U.values()))
        self.stat['peak_used']=max(self.stat['peak_used'],new[-1]);self.stat['max_logical_relocation_scratch']=max(self.stat['max_logical_relocation_scratch'],scratch)
    def replace(self,i,z):self.bulk_replace({i:z})
    def ledger(self):return dict(capacity=self.cap,used=self.used(),directory_bytes=len(self.dir),allocated_packed_bytes=len(self.dir)+len(self.buf),stats=dict(self.stat))
class Store:
    """Exact local bank state by lazy packed rows. Empty unvisited bank uses
    implicit prior. Update only after external APQ chosen ticket law computed.
    Caller chooses mode filter/work preference; if cap doesn't admit one,
    tries exact smaller codecs. No statistical approximation or ticket rounding
    beyond externally supplied exact APQ transition.
    """
    def __init__(self,codec,K,capacity,scratch_cap=None,preference=None,kind='compact',reserve_visits=0,max_active=None):
        assert kind in ('compact','slab','sparse') and reserve_visits>=0
        self.C=codec;self.kind=kind;self.reserve_visits=reserve_visits
        if kind=='slab':
            from bank_layout_slab import Slab
            self.A=Slab(K,capacity,scratch_cap)
        elif kind=='sparse':
            from bank_layout_sparse import SparseArena
            self.A=SparseArena(K,capacity,K if max_active is None else max_active,scratch_cap)
        else:self.A=Arena(K,capacity,scratch_cap)
        self.preference=preference;self.stat=Counter()
    def state(self,q):return self.C.decode(self.A.read(q))
    def point(self,q,y):return self.C.point(self.A.view(q),y)
    def best(self,opts):
        if self.preference is None:return min(opts.items(),key=lambda kv:(kv[1],kv[0]))
        return min(opts.items(),key=lambda kv:(self.preference(*kv),kv[1],kv[0]))
    def update(self,q,y,W):
        c,old=self.state(q);c[y]+=1;return self.set_state(q,c,W)
    def set_state(self,q,c,W):
        sizes=self.C.sizes(c,W);self.stat['proposal_size_checks']+=len(sizes)
        free=self.A.cap-self.A.used()+len(self.A.read(q))
        viable={k:v for k,v in sizes.items()if v<=free}
        if viable:
            k,n=self.best(viable);z=self.C.encode(c,W,k);assert len(z)==n
            if self.kind=='slab' and self.reserve_visits:
                reserve=self.C.future_upper_bytes(c,W,self.reserve_visits,*k);self.A.replace(q,z,reserve)
            else:self.A.replace(q,z)
            self.stat['chosen_'+str(k)]+=1;self.stat['generated_payload_bytes']+=len(z);return
        # Price other rows before generating bytes. Retain only their
        # candidate descriptor, not a full alternate histogram/state.
        U={};saving=0
        for i in range(self.A.K):
            if i==q:continue
            a=self.A.read(i)
            if not a:continue
            C,W0=self.C.decode(a);opts=self.C.sizes(C,W0);self.stat['proposal_size_checks']+=len(opts)
            k,n=min(opts.items(),key=lambda z:(z[1],z[0]))
            if n<len(a):U[i]=(k,n,len(a)-n);saving+=len(a)-n
        key,n=min(sizes.items(),key=lambda z:(z[1],z[0]))
        if n>free+saving:raise Capacity(('no declared exact layout fits',self.A.used()-len(self.A.read(q))+n-saving,self.A.cap))
        need=n-free;D={0:(0,())}
        for i,(k,n0,s0)in U.items():
            N=dict(D)
            for x,(cost,Ks)in D.items():
                j=min(need,x+s0);c0=cost+n0
                if j not in N or c0<N[j][0]:N[j]=(c0,Ks+(i,))
            D=N
        assert need in D
        R={}
        for i in D[need][1]:
            C,W0=self.C.decode(self.A.read(i));k,n0,_=U[i];v=self.C.encode(C,W0,k);assert len(v)==n0;R[i]=v
        R[q]=self.C.encode(c,W,key);assert len(R[q])==n
        self.A.bulk_replace(R);self.stat['recompressed_rows']+=len(R)-1;self.stat['generated_payload_bytes']+=sum(map(len,R.values()))
    def ledger(self):return dict(arena=self.A.ledger(),codec=dict(self.stat))
