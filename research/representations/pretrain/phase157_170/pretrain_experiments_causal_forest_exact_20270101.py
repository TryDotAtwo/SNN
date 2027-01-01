"""Exact live causal forest of arbitrary finite positive pair factors.

Primitive INTEGER tickets are common-gauge factors, not quantized
probability approximations. Exact sparse/dense support, transactional
fail-stop edits, actual live handle retirement, and one-orientation
message memo per vertex. No raw history or source-specific threshold.
"""
from dataclasses import dataclass
from collections import defaultdict,deque
from fractions import Fraction as F
from functools import reduce
from itertools import product
from math import gcd,prod
from bisect import bisect_left
from contextlib import contextmanager
from predictive_state_operations import Refused

def limbs(x):return (x.bit_length()+7)//8
def positive_int(x):return type(x)is int and x>=0

@dataclass(frozen=True)
class Factor:
    uid:int
    owner:object
    shape:tuple
    dense:bool
    data:tuple
    nnz:int
    named:int
    @property
    def extent(self):return prod(self.shape)
    def get(self,i):
        if not 0<=i<self.extent:raise IndexError(i)
        if self.dense:return self.data[i]
        j=bisect_left(self.data,(i,0))
        return self.data[j][1]if j<len(self.data)and self.data[j][0]==i else 0
    def items(self):
        return ((i,x)for i,x in enumerate(self.data)if x)if self.dense else iter(self.data)
    def same(self,a):
        return self.shape==a.shape and self.nnz==a.nnz and (self.data==a.data if self.dense==a.dense else tuple(self.items())==tuple(a.items()))

class Acc:
    def __init__(self,A):self.A=A;self.D={};self.bytes=0
    def put(self,i,x):
        if not x:return
        a=self.D.get(i,0);z=self.A.add(a,x)if a else self.A.integer(x)
        n=self.bytes+limbs(z)-limbs(a)+(16 if not a else 0);self.A.room(n)
        self.D[i]=z;self.bytes=n

class Arena:
    """Named scratch payload: packed logical records + exact integer
    limbs. Python objects/allocator and process hard AS are external.
    Integer bit cap from actual caller limits; no rounding/reset."""
    def __init__(self,L,scratch_bytes,bit_cap=None):
        if type(scratch_bytes)is not int or scratch_bytes<1:raise ValueError("actual positive forest scratch cap")
        self.L=L;self.cap=scratch_bytes;self.bits=L.bits if bit_cap is None else min(bit_cap,L.bits)
        if type(self.bits)is not int or self.bits<1:raise ValueError("actual integer forest bit cap")
        self.reserved=0;self.uid=0;self.token=object();self.stats=defaultdict(int)
    def room(self,n):
        if n<0 or self.reserved+n>self.cap:raise Refused("actual simultaneous forest scratch payload")
        self.stats["scratch_peak"]=max(self.stats["scratch_peak"],self.reserved+n)
    @contextmanager
    def hold(self,n):
        self.room(n);self.reserved+=n
        try:yield
        finally:self.reserved-=n
    def work(self,n,k="actual exact integer factor arithmetic"):
        self.L.work(n,(self.reserved+7)//8,k);self.stats["work"]+=n
    def integer(self,x):
        if not positive_int(x):raise ValueError("actual nonnegative integer factor")
        if x.bit_length()>self.bits:raise Refused("actual forest integer limb cap")
        self.stats["max_bits"]=max(self.stats["max_bits"],x.bit_length());return x
    def add(self,a,b):
        return self.integer(a+b)
    def mul(self,a,b):
        if a and b and a.bit_length()+b.bit_length()-1>self.bits:raise Refused("actual forest integer product limb cap")
        return self.integer(a*b)
    def make(self,shape,E,*,gauge=True):
        shape=tuple(shape)
        if len(shape)not in(1,2)or any(type(d)is not int or d<1 for d in shape):raise ValueError("actual unary/pair factor dimensions")
        n=prod(shape);D=E.D
        if any(not 0<=i<n for i in D):raise ValueError("actual factor coordinate")
        g=reduce(gcd,D.values(),0)if gauge else 1
        if g>1:
            for i,x in D.items():D[i]=x//g
            self.stats["gcd_gauges"]+=1
        k=len(D);b=sum(limbs(x)for x in D.values());meta=8*(7+len(shape))
        # Same exact nonzero limbs; dense has one logical slot/cell,
        # sparse has two slots/nonzero. Prefer dense at equal payload.
        dense=n<=2*k
        named=meta+8*(n if dense else 2*k)+b
        if self.reserved+E.bytes+named+8*n>self.cap and dense:
            dense=False;named=meta+16*k+b
        self.room(E.bytes+named)
        if dense:
            self.room(E.bytes+named+8*n);A=[0]*n
            for i,x in D.items():A[i]=x
            data=tuple(A)
        else:data=tuple(sorted(D.items()))
        self.uid+=1
        if self.uid>=1<<64:raise Refused("actual factor identity extent")
        self.work(k+1,"actual primitive common-gauge factor")
        self.stats["dense_factors"if dense else"sparse_factors"]+=1
        return Factor(self.uid,self.token,shape,dense,data,k,named)
    def rational(self,shape,values):
        n=prod(shape);self.room(8*n);A=tuple(map(self.L.checked,values))
        if len(A)!=n or any(x<0 for x in A):raise ValueError("actual nonnegative complete rational factor")
        with self.hold(8*len(A)+sum(limbs(abs(x.numerator))+limbs(x.denominator)for x in A)):
            d=1
            for x in A:d=self.mul(d//gcd(d,x.denominator),x.denominator)
            E=Acc(self)
            for i,x in enumerate(A):
                if x:E.put(i,self.mul(x.numerator,d//x.denominator))
            return self.make(shape,E)
    def onehot(self,d,i):
        if not 0<=i<d:raise ValueError("actual fixed finite state")
        E=Acc(self);E.put(i,1);return self.make((d,),E)
    def multiply(self,a,b,*,gauge=True):
        if a.owner is not self.token or b.owner is not self.token or len(a.shape)!=1 or a.shape!=b.shape:raise ValueError("actual same unary factor")
        if a.nnz>b.nnz:a,b=b,a
        E=Acc(self)
        for i,x in a.items():
            y=b.get(i)
            if y:E.put(i,self.mul(x,y))
        self.work(a.nnz,"actual exact support-intersection unary product")
        return self.make(a.shape,E,gauge=gauge)
    def slice(self,M,axis,i):
        if M.owner is not self.token or len(M.shape)!=2 or axis not in(0,1)or not 0<=i<M.shape[axis]:raise ValueError("actual pair boundary slice")
        a,b=M.shape;d=M.shape[1-axis];E=Acc(self)
        if M.dense and d<M.nnz:
            for j in range(d):
                x=M.get(i*b+j if axis==0 else j*b+i)
                if x:E.put(j,x)
            work=d
        else:
            for k,x in M.items():
                p,q=divmod(k,b)
                if (p if axis==0 else q)==i:E.put(q if axis==0 else p,x)
            work=M.nnz
        self.work(work,"actual exact fixed-state boundary slice");return self.make((d,),E)
    def message(self,M,axis,v,*,gauge=True):
        if M.owner is not self.token or v.owner is not self.token or len(M.shape)!=2 or axis not in(0,1)or v.shape!=(M.shape[axis],):raise ValueError("actual pair-unary contraction")
        a,b=M.shape;d=M.shape[1-axis];E=Acc(self)
        if M.dense and v.nnz*d<M.nnz:
            for i,x in v.items():
                for j in range(d):
                    y=M.get(i*b+j if axis==0 else j*b+i)
                    if y:E.put(j,self.mul(x,y))
            k=v.nnz*d
        else:
            for z,x in M.items():
                i,j=divmod(z,b);y=v.get(i if axis==0 else j)
                if y:E.put(j if axis==0 else i,self.mul(x,y))
            k=M.nnz
        self.work(k,"actual positive pair message");return self.make((d,),E,gauge=gauge)
    def compose(self,A,axisA,B,axisB,u):
        """Eliminate shared variable, left/right retained coordinates
        ordered by caller. Exact nonzero incidence join, not dense
        Cartesian expansion across impossible coordinates."""
        if any(x.owner is not self.token for x in(A,B,u))or u.shape!=(A.shape[axisA],)or u.shape!=(B.shape[axisB],):raise ValueError("actual shared finite elimination carrier")
        d=A.shape[1-axisA];e=B.shape[1-axisB];P=defaultdict(list);Q=defaultdict(list);n=0
        for M,axis,D in ((A,axisA,P),(B,axisB,Q)):
            for z,x in M.items():
                i,j=divmod(z,M.shape[1]);v,w=(i,j)if axis==0 else(j,i)
                if u.get(v):
                    n+=24+limbs(x);self.room(n);D[v].append((w,x))
        E=Acc(self);work=A.nnz+B.nnz
        with self.hold(n):
            for v,w in u.items():
                for i,x in P.get(v,()):
                    z=self.mul(x,w)
                    for j,y in Q.get(v,()):E.put(i*e+j,self.mul(z,y));work+=1
            self.work(work,"actual positive degree-two incidence contraction")
            return self.make((d,e),E)
    def rank_one(self,M):
        """Exact rank-one test by primitive nonzero row directions;
        zeros allowed. Returns positive split or None, never approximate."""
        if M.owner is not self.token:raise ValueError("actual owned rank-one factor")
        a,b=M.shape;D=defaultdict(list);n=0
        for k,x in M.items():
            i,j=divmod(k,b);n+=24+limbs(x);self.room(n);D[i].append((j,x))
        ref=None;E=Acc(self)
        with self.hold(n):
            for i,row in D.items():
                g=reduce(gcd,(x for j,x in row),0);z=tuple((j,x//g)for j,x in row)
                if ref is None:ref=z
                elif z!=ref:return None
                E.put(i,g)
            self.work(M.nnz,"actual exact primitive-row rank-one check")
            if ref is None:raise ValueError("actual zero pair factor")
            x=self.make((a,),E);Q=Acc(self)
            with self.hold(x.named+E.bytes):
                for j,z in ref:Q.put(j,z)
                y=self.make((b,),Q)
            return x,y
    def normalize(self,v):
        if v.owner is not self.token or len(v.shape)!=1:raise ValueError("actual finite marginal vector")
        z=0
        for _,x in v.items():z=self.add(z,x)
        if not z:raise ValueError("actual zero conditional normalizer")
        self.room(8*v.shape[0])
        return tuple(self.L.checked(F(v.get(i),z))for i in range(v.shape[0]))

@dataclass
class Node:
    dim:int
    unary:Factor
    live:bool

@dataclass(frozen=True)
class Memo:
    key:tuple
    out:Factor
    named:int

class Forest:
    """Forest posterior modulo independent positive component scales.
    State named bytes explicitly count graph fields, shared immutable
    factor payload and fixed handles; hard RSS/AS separate. A failed
    edit poisons the forest; no partially committed state exposed."""
    NODE=32;EDGE=56;FIXED=24
    def __init__(self,arena,state_bytes,cache_bytes=0):
        if type(state_bytes)is not int or state_bytes<1 or type(cache_bytes)is not int or cache_bytes<0:raise ValueError("actual forest state/cache resource")
        self.A=arena;self.cap=state_bytes;self.ccap=cache_bytes
        self.nodes={};self.adj={};self.edges={};self.fixed={};self.refs={}
        self.named=0;self.cnamed=0;self.live_nodes=0;self.memo={};self.stats=defaultdict(int);self.failed=False
    def check(self):
        if self.failed:raise Refused("actual forest edit failed; reset or exact replay")
    def room(self,n):
        if self.named+n>self.cap:raise Refused("actual simultaneous retained forest payload")
        self.stats["state_peak"]=max(self.stats["state_peak"],self.named+n)
    def keepfactor(self,f,extra=0):
        if f.owner is not self.A.token or not f.nnz:raise ValueError("actual owned nonzero retained factor")
        n=self.refs.get(f.uid,0);self.room(extra+(0 if n else f.named))
        if not n:self.named+=f.named
        self.refs[f.uid]=n+1;self.named+=extra
    def dropfactor(self,f,extra=0):
        n=self.refs[f.uid]-1
        if n:self.refs[f.uid]=n
        else:del self.refs[f.uid];self.named-=f.named
        self.named-=extra
    def _node(self,i,f,live):
        if i in self.nodes or i in self.fixed or len(f.shape)!=1:raise ValueError("actual fresh forest node")
        self.keepfactor(f,self.NODE);self.nodes[i]=Node(f.shape[0],f,live);self.adj[i]={};self.live_nodes+=int(live)
    def _fixed(self,i,d,z):
        if i in self.nodes or i in self.fixed or not 0<=z<d:raise ValueError("actual fresh fixed handle")
        self.room(self.FIXED);self.fixed[i]=(d,z);self.named+=self.FIXED
    def _edge(self,a,b,f):
        if not a<b or a not in self.nodes or b not in self.nodes or b in self.adj[a]or f.shape!=(self.nodes[a].dim,self.nodes[b].dim):
            raise ValueError("actual canonical forest edge")
        # Caller attaches a fresh leaf or reconnects a deleted degree2
        # separator; these only operations preserve acyclicity.
        self.keepfactor(f,self.EDGE);self.edges[a,b]=f;self.adj[a][b]=None;self.adj[b][a]=None
    def edge(self,a,b):return self.edges[min(a,b),max(a,b)]
    def _unedge(self,a,b):
        f=self.edges.pop((min(a,b),max(a,b)));del self.adj[a][b];del self.adj[b][a];self.dropfactor(f,self.EDGE)
    def _memo_drop(self,i):
        old=self.memo.pop(i,None)
        if old is not None:self.cnamed-=old.named
    def _dropnode(self,i):
        if self.adj[i]:raise AssertionError("actual eliminated forest vertex still has neighbors")
        n=self.nodes.pop(i);del self.adj[i];self.live_nodes-=int(n.live);self.dropfactor(n.unary,self.NODE);self._memo_drop(i)
    def _unary(self,i,f):
        n=self.nodes[i]
        if f.shape!=(n.dim,):raise ValueError("actual same forest carrier")
        if f.uid==n.unary.uid:return
        self.keepfactor(f);old=n.unary;n.unary=f;self.dropfactor(old)
    def _absorb(self,i,f):
        n=self.nodes[i];z=self.A.multiply(n.unary,f);self._unary(i,z)
    def _force(self,i,Q):
        n=self.nodes[i];z=next(n.unary.items())[0];live=n.live;d=n.dim
        for j in tuple(self.adj[i]):
            f=self.A.slice(self.edge(i,j),0 if i<j else 1,z)
            self._absorb(j,f);self._unedge(i,j);Q.append(j)
        self._dropnode(i)
        if live:self._fixed(i,d,z)
        self.stats["forced_splits"]+=1
    def _dead(self,i,Q):
        a=tuple(self.adj[i]);n=self.nodes[i]
        if not a:self._dropnode(i)
        elif len(a)==1:
            j=a[0];z=self.A.message(self.edge(i,j),0 if i<j else 1,n.unary)
            self._absorb(j,z);self._unedge(i,j);self._dropnode(i);Q.append(j)
        elif len(a)==2:
            p,q=sorted(a);z=self.A.compose(self.edge(p,i),0 if i<p else 1,self.edge(i,q),0 if i<q else 1,n.unary)
            split=self.A.rank_one(z)
            self._unedge(i,p);self._unedge(i,q);self._dropnode(i)
            if split is None:self._edge(p,q,z)
            else:
                self._absorb(p,split[0]);self._absorb(q,split[1]);self.stats["rank_one_splits"]+=1
            Q.extend((p,q))
        else:return
        self.stats["retired_degree_"+str(len(a))]+=1
    def clean(self,ids):
        Q=deque(ids)
        while Q:
            i=Q.popleft();n=self.nodes.get(i)
            if n is None:continue
            self.A.work(1+len(self.adj[i]),"actual forest retirement cascade")
            if n.unary.nnz==1:self._force(i,Q)
            elif not n.live and len(self.adj[i])<=2:self._dead(i,Q)
        L=self.live_nodes;V=len(self.nodes)
        if V>(0 if not L else 1 if L==1 else 2*L-2):raise AssertionError("actual live-handle forest separator bound")
        self.stats["live_peak"]=max(self.stats["live_peak"],L+len(self.fixed));self.stats["vertices_peak"]=max(self.stats["vertices_peak"],V)
        self.stats["edges_peak"]=max(self.stats["edges_peak"],len(self.edges))
    def retire(self,ids):
        self.check()
        try:
            Q=[]
            for i in ids:
                if i in self.fixed:del self.fixed[i];self.named-=self.FIXED
                else:
                    n=self.nodes.get(i)
                    if n is None or not n.live:raise ValueError("actual retired live handle")
                    n.live=False;self.live_nodes-=1;Q.append(i)
            self.clean(Q)
        except BaseException:self.failed=True;raise
    def commit_observed(self,i,parent,law,evidence,keep,dead):
        """Publish one observed role and actual provider retirements.
        Law unary root or canonical (earlier parent,new target) matrix.
        Caller already evaluated pre-observation score. Exact fail-stop
        transaction: no partial state can be queried after any failure.
        """
        self.check()
        try:
            if type(i)is not int or i<0 or i in self.nodes or i in self.fixed or len(evidence.shape)!=1 or not evidence.nnz:
                raise ValueError("actual fresh observed forest role")
            d=evidence.shape[0];Q=[]
            if parent is not None:
                if not parent<i or (parent not in self.fixed and (parent not in self.nodes or not self.nodes[parent].live)):
                    raise ValueError("actual retained earlier forest handle")
                pd=self.fixed[parent][0]if parent in self.fixed else self.nodes[parent].dim
                if law.shape!=(pd,d):raise ValueError("actual parent conditional matrix")
                if parent in self.fixed:
                    law=self.A.slice(law,0,self.fixed[parent][1]);parent=None
            if parent is None:
                if law.shape!=(d,):raise ValueError("actual independent root prior")
                if keep:
                    z=self.A.multiply(law,evidence)
                    if not z.nnz:raise ValueError("actual impossible observed root")
                    if z.nnz==1:self._fixed(i,d,next(z.items())[0])
                    else:self._node(i,z,True)
            elif not keep or evidence.nnz==1:
                z=self.A.message(law,1,evidence);self._absorb(parent,z);Q.append(parent)
                if keep:self._fixed(i,d,next(evidence.items())[0])
            else:self._node(i,evidence,True);self._edge(parent,i,law)
            self.clean(Q);self.retire(tuple(dead));self.stats["committed"]+=1
        except BaseException:self.failed=True;raise
    def handles(self):
        self.check();return set(self.fixed)|{i for i,n in self.nodes.items()if n.live}
    def _memo_put(self,i,key,v):
        old=self.memo.get(i)
        # Reuse exact primitive message identity when a changed dependency
        # still yields the same normalized positive factor.
        if old is not None and old.out.same(v):v=old.out
        named=32+8*len(key[3])+16*len(key[3])+v.named
        self._memo_drop(i)
        if self.cnamed+named<=self.ccap:
            self.memo[i]=Memo(key,v,named);self.cnamed+=named;self.stats["cache_peak"]=max(self.stats["cache_peak"],self.cnamed)
        return v
    def order(self,root):
        A=[];S=[(root,None)];seen=set()
        while S:
            i,p=S.pop()
            if i in seen:raise AssertionError("actual forest acyclicity")
            seen.add(i);A.append((i,p))
            S.extend((j,i)for j in self.adj[i]if j!=p)
            self.A.room(64*(len(A)+len(S)))
        return A
    def contract(self,root,*,gauge=True,clamp=None,cache=True,order=None):
        self.check();clamp={}if clamp is None else clamp;cache=cache and gauge and not clamp and bool(self.ccap)
        A=self.order(root)if order is None else order;D={};live=0
        with self.A.hold(64*len(A)):
            for i,p in reversed(A):
                n=self.nodes[i];part=[]
                for j in self.adj[i]:
                    if j!=p:
                        v=D.pop(j);live-=v.named;part.append((j,v))
                k=(p,n.unary.uid,0 if p is None else self.edge(i,p).uid,tuple((j,v.uid)for j,v in part))
                old=self.memo.get(i)if cache else None
                with self.A.hold(live+sum(v.named for j,v in part)+24*len(part)):
                    if old is not None and old.key==k:v=old.out;self.stats["cache_hits"]+=1
                    else:
                        v=n.unary
                        if i in clamp:
                            h=self.A.onehot(n.dim,clamp[i])
                            with self.A.hold(h.named):v=self.A.multiply(v,h,gauge=gauge)
                        for j,u in part:
                            with self.A.hold(v.named):v=self.A.multiply(v,u,gauge=gauge)
                        if p is not None:
                            with self.A.hold(v.named):v=self.A.message(self.edge(i,p),0 if i<p else 1,v,gauge=gauge)
                        if cache:v=self._memo_put(i,k,v)
                        self.stats["message_misses"]+=1
                D[i]=v;live+=v.named;self.A.room(live)
            if set(D)!={root}:raise AssertionError("actual complete belief contraction")
        self.stats["query_vertices"]+=len(A);self.stats["component_peak"]=max(self.stats["component_peak"],len(A))
        return D[root]
    def marginal(self,i):
        self.check()
        if i in self.fixed:
            d,z=self.fixed[i];return tuple(F(int(j==z))for j in range(d))
        if i not in self.nodes or not self.nodes[i].live:raise ValueError("actual requested live forest marginal")
        return self.A.normalize(self.contract(i))
    def generic_posterior(self,max_named=None):
        """Exact resource-admitted conversion to existing generic joint
        components if next actual operation genuinely needs >one
        independent parent. Fixed graph factors use UNNORMALIZED
        integer contraction under each live assignment, so discarded
        common gauges NEVER differ between compared assignments.
        No raw replay. Can explicitly refuse exponential live extent."""
        self.check();from broad_categorical_roles import Posterior,Component
        Q=Posterior(self.A.L);seen=set();namedQ=0
        def install(C):
            nonlocal namedQ
            n=component_named(C)
            if max_named is not None and namedQ+n>max_named:raise Refused("actual generic joint named coexistence cap")
            Q.install(C);namedQ+=n
        for i in self.nodes:
            if i in seen:continue
            order=self.order(i);seen.update(v for v,p in order)
            ids=tuple(sorted(v for v,p in order if self.nodes[v].live));dims=tuple(self.nodes[v].dim for v in ids)
            if not ids:raise AssertionError("actual all-dead component not eliminated")
            n=prod(dims)
            if Q.cells+n>self.A.L.cells:raise Refused("actual generic posterior live joint extent")
            self.A.room(8*n+64*len(order));W=[];z=0;named=8*n+64*len(order)
            for x in product(*(range(d)for d in dims)):
                with self.A.hold(named):
                    v=self.contract(i,gauge=False,clamp=dict(zip(ids,x)),cache=False,order=order)
                    s=0
                    for _,a in v.items():s=self.A.add(s,a)
                W.append(s);named+=limbs(s);z=self.A.add(z,s);self.A.room(named)
            if not z:raise ValueError("actual positive generic component normalization")
            install(Component(ids,dims,tuple(self.A.L.checked(F(x,z))for x in W)))
        for i,(d,z)in self.fixed.items():install(Component((i,),(d,),tuple(F(int(j==z))for j in range(d))))
        return Q
    def receipt(self):
        return dict(state_named=self.named,cache_named=self.cnamed,vertices=len(self.nodes),edges=len(self.edges),
            live_handles=self.live_nodes+len(self.fixed),hidden=len(self.nodes)-self.live_nodes,fixed=len(self.fixed),
            stats=dict(self.stats),arithmetic=dict(self.A.stats),failed=self.failed)


def component_named(C):
    # Logical IDs/dimensions/owner refs, probability slots and actual
    # rational limbs, shared scalar object overhead not hard RSS.
    return 32+24*len(C.ids)+sum(16+limbs(abs(p.numerator))+limbs(p.denominator)for p in C.weights)
def posterior_named(Q):return sum(component_named(C)for C in Q.C.values())

