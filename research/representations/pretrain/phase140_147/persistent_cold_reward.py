"""Exact neutral all-use reward compilation for arbitrary causal role DAGs.

Use the existing positive reusable-factor arithmetic compiler/backend.
At neutral emitted carriers, every observed target is an independent
posterior pi*z_unary; arbitrary internal stochastic operations and
persistent aliases retain their TRUE joint law. For each actual emitted
call, counterfactual ratio reward is E[sum_z P_emit(z|args)*w_y(z)].
Compile 1+sum rewards (positive even if all rewards zero), plus group
roots. Reverse existing log-root adjoint times root gives all-use absolute
row-cell gradients, INCLUDING zero current cells. Proper direction
(sum-zero rows) required; omitted normalized components fix a harmless
off-simplex gradient gauge.

Optional common causal provider menu: all actually possible earlier
parent handles retained in supplied union-liveness source; proper convex
choice of kernels per invocation with shared selector tickets. Exact
one-hot candidate values on this carrier, or honest fallback/refusal.
No raw source/CP access or execution here. Actual candidate code and full
decoded rounded/marginal source acceptance remain external authority.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from array import array
from contextlib import contextmanager
from collections import defaultdict,Counter
from math import prod
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved

ZERO=(F(0),F(0))
ONE=(F(1),F(1))
def box(x):
    if not isinstance(x,tuple):x=(x,x)
    if len(x)!=2:raise ValueError('actual directed interval')
    a,b=map(F,x)
    if a>b:raise ValueError('actual directed interval order')
    return a,b
def add(a,b):return a[0]+b[0],a[1]+b[1]
def sub(a,b):return a[0]-b[1],a[1]-b[0]
def mul(a,b):
    A=tuple(x*y for x in a for y in b);return min(A),max(A)
def extent(D,cap):
    z=1
    for d in D:
        if type(d)is not int or d<1:raise ValueError('actual finite carrier dimension')
        if z>cap//d:raise Refused('actual symbolic neutral component cell extent')
        z*=d
    return z
def ix(A,D):
    j=0
    for a,d in zip(A,D):
        if type(a)is not int or not 0<=a<d:raise ValueError('actual typed argument value')
        j=j*d+a
    return j
def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)

@dataclass(frozen=True)
class Kernel:
    """Actual conditional operation/argument use. key is physical
    shared semantic op ID, never inferred from equal coefficients.
    None means immutable proper prior (op None) or fixed operation.
    args are actual earlier Input handles including alias/fold semantics."""
    key:object
    op:object
    args:tuple
    prior:tuple=()
    def __post_init__(self):
        A=tuple(self.args);P=tuple(map(F,self.prior))
        if self.op is None:
            if A or not P or min(P)<0 or sum(P)!=1 or self.key is not None:raise ValueError('actual immutable neutral prior')
        elif len(A)!=len(self.op.inputs)or any(a.dim!=d for a,d in zip(A,self.op.inputs)):raise ValueError('actual typed conditional operation arguments')
        object.__setattr__(self,'args',A);object.__setattr__(self,'prior',P)
    @property
    def dim(self):return len(self.prior)if self.op is None else self.op.output
    def parents(self):return tuple(sorted(set(v for a in self.args for v in a.ids)))

@dataclass(frozen=True)
class Menu:
    """One actual occurrence, common output type, candidate kernels
    with distinctly named options. group ties a physical provider
    choice across all uses. One-hot endpoint deploys an actual option.
    Mixed tickets are analysis interpolation, not necessarily codec."""
    group:object
    variants:tuple
    initial:object
    def __post_init__(self):
        A=tuple(self.variants)
        if not A or len({k for k,v in A})!=len(A)or any(not isinstance(v,Kernel)for k,v in A)or any(v.dim!=A[0][1].dim for k,v in A)or self.initial not in {k for k,v in A}or self.group is None and len(A)!=1:raise ValueError('actual coherent typed causal choice menu')
        object.__setattr__(self,'variants',A)
    @property
    def dim(self):return self.variants[0][1].dim
    def parents(self):return tuple(sorted(set(v for k,K in self.variants for v in K.parents())))
    def tied(self):return tuple(dict.fromkeys(K.key for k,K in self.variants if K.key is not None))

def default_menu(M,V):
    if V.op is None:K=Kernel(None,None,(),V.prior)
    else:
        # BinaryOperation has explicit physical bank identity and index.
        i=getattr(V.op,'i',None);B=getattr(V.op,'bank',None)
        if B is not None and B is M.bank.binary and type(i)is int and 0<=i<len(M.bank.ops):pass
        else:
            J=tuple(j for j,q in enumerate(M.bank.ops)if q is V.op)
            if len(J)!=1:raise Refused('actual categorical bank ID ambiguous; supply explicit physical source op identity')
            i=J[0]
        K=Kernel(('bank',i),V.op,V.args)
    return Menu(None,((0,K),),0)

@dataclass(frozen=True)
class Comp:
    ids:tuple
    dims:tuple
    cells:tuple

class State:
    """Symbolic independent components, positive arithmetic node IDs.
    Same actual chronological component law as numeric neutral
    Posterior; only compile, never a second raw scorer."""
    def __init__(self,C,L,cap,named=lambda:0):
        self.C=C;self.L=L;self.cap=cap;self.owner={};self.comps={};self.cells=0;self.scratch=0;self.named=named
        self.admit()
    def admit(self,extra=0):
        if self.cells+self.scratch+extra>self.cap:raise Refused('actual symbolic neutral live cell cap')
        self.C.temp=self.named()+8*(self.cells+self.scratch+extra)+32*(len(self.owner)+len(self.comps))
        self.C.guard()
    @contextmanager
    def reserve(self,n):
        self.scratch+=n
        try:
            self.admit();yield
        finally:
            self.scratch-=n;self.admit()
    def install(self,x):
        if not x.ids:return
        if len(x.ids)!=len(x.dims)or any(i in self.owner for i in x.ids)or len(x.cells)!=extent(x.dims,self.cap):raise ValueError('actual fresh symbolic component')
        self.admit(len(x.cells));j=x.ids[0];self.comps[j]=x;self.cells+=len(x.cells)
        for i in x.ids:self.owner[i]=j
        self.admit()
    def remove(self,k):
        x=self.comps.pop(k);self.cells-=len(x.cells)
        for i in x.ids:del self.owner[i]
        self.admit()
    def scope(self,parents):
        # If caller's candidate parent has already been dropped,
        # cannot silently synthesize its posterior: require genuine
        # common union-liveness schedule or separate graph fallback.
        if any(i not in self.owner for i in parents):raise Refused('actual union provider parent not retained')
        K=tuple(sorted(set(self.owner[i]for i in parents)))
        D={i:d for k in K for i,d in zip(self.comps[k].ids,self.comps[k].dims)}
        I=tuple(sorted(D));return K,I,tuple(D[i]for i in I),{i:j for j,i in enumerate(I)}
    def assignments(self,K,A,D,I):
        n=extent(D,self.cap);self.admit()
        X=tuple((self.comps[k],tuple(I[i]for i in self.comps[k].ids))for k in K)
        for z in product(*(range(d)for d in D)):
            self.L.work(len(A)+len(K)+1,self.cells,'actual neutral symbolic assignment')
            p=1
            for W,T in X:
                p=self.C.op(4,p,W.cells[ix(tuple(z[j]for j in T),W.dims)])
                if p==0:break # algebraic zero ONLY, never current mutable value zero
            yield z,p
    def drop(self,ids):
        G=defaultdict(set)
        for i in ids:
            if i in self.owner:G[self.owner[i]].add(i)
        for k,Z in G.items():
            x=self.comps[k];T=tuple(j for j,i in enumerate(x.ids)if i not in Z)
            A=tuple(x.ids[j]for j in T);D=tuple(x.dims[j]for j in T)
            if not A:
                # Proper component mass=1 on semantic parameter domain.
                # Omitting independent normalized components preserves
                # ALL proper candidate scores/directions, not every
                # off-simplex partial derivative.
                self.remove(k);continue
            n=extent(D,self.cap)
            with self.reserve(2*n):
                B=[0]*n
                for z,p in zip(product(*(range(d)for d in x.dims)),x.cells):
                    i=ix(tuple(z[j]for j in T),D);B[i]=self.C.op(3,B[i],p)
                    self.L.work(1+len(T),self.cells+self.scratch,'actual symbolic neutral marginal')
                self.remove(k);Q=Comp(A,D,tuple(B));del B
            self.install(Q)

@dataclass(frozen=True)
class Node:
    # actual causal occurrence ancestry graph. A neutral observed role
    # root has id node with no parent/operation dependencies.
    parents:tuple
    signature:object
    span:object=None # reward terminal span (nonnegative), else None

class AncestryRefused(Refused):pass
class Ancestry:
    """Optional actual graph for finite-edit certificate. Records
    count and arithmetic work named; no claim whole Python RSS."""
    def __init__(self,cap,L):
        self.cap=cap;self.L=L;self.nodes=[];self.rewards=[];self.refs=0
    def add(self,P,sig,span=None):
        P=tuple(sorted(set(P)));n=len(self.nodes)
        if any(type(i)is not int or not 0<=i<n for i in P):raise ValueError('actual earlier causal ancestry IDs')
        if self.refs+len(P)+n+1>self.cap:raise AncestryRefused('actual optional ancestry cap')
        self.refs+=len(P);self.L.work(1+len(P),self.refs+n+1,'actual neutral ancestry record')
        self.nodes.append(Node(P,sig,span))
        if span is not None:self.rewards.append(n)
        return n
    def remainder(self,radius,cross=None,*,unique_cap=None):
        """For actual local kernel TV bounds epsilon and optional
        within-site bilinear parameter residual TV c, bound absolute
        deviation from old first-order aggregate reward gradient.
        Exact unique invocation ancestry when retained set cap admits;
        otherwise conservative unfolded path multiplicity bound.
        radius(signature)->[0,1], cross(signature)->nonnegative.
        """
        L=self.L;N=len(self.nodes);S=[];T=[];last=[];total=F(0);route='unfolded causal path upper'
        # Exact unique ancestor sets only if caller budgets cap.
        exact=unique_cap is not None;sets=[];used=0;eps=[];cr=[]
        for i,x in enumerate(self.nodes):
            e=F(0)if x.signature is None else F(radius(x.signature));c=F(0)if cross is None or x.signature is None else F(cross(x.signature))
            if not 0<=e<=1 or c<0:raise ValueError('actual local kernel perturbation bound')
            eps.append(e);cr.append(c)
            # Conservative path-unfold sum, exact if tree disjoint.
            s=e+sum((S[j]for j in x.parents),F(0));t=c+sum((T[j]for j in x.parents),F(0));S.append(s);T.append(t)
            L.work(1+len(x.parents),len(S)+len(T)+used,'actual ancestry perturbation upper')
            A=None
            if exact:
                # Count temporary union too; do not retain quadratic
                # ancestry merely for optional certificate.
                estimate=1+sum(len(sets[j])for j in x.parents)
                if used+estimate>unique_cap:
                    exact=False;sets=[];used=0
                else:
                    V=set()
                    for j in x.parents:V.update(sets[j])
                    if e or c:V.add(i)
                    A=frozenset(V);sets.append(A);used+=len(A)
            if x.span is None:continue
            m=F(x.span)
            if m<0:raise ValueError('actual reward oscillation')
            if A is not None:
                a=sum((eps[j]for j in A),F(0));b=sum((eps[j]*eps[j]for j in A),F(0));d=sum((cr[j]for j in A),F(0))
                # 2 span * (sum eps - union-coupling prob) <=
                # span*(sum eps² cross pairs), also <=2 span*sum eps.
                total+=m*(min(a*a-b,2*a)+d)
            else:total+=m*(min(s*s,2*s)+t)
        if exact:route='unique actual affected invocation ancestry quadratic/linear hybrid'
        return total,dict(route=route,rewards=len(self.rewards),nodes=N,named_exact_sets=used)

class Builder:
    def __init__(self,C,L,*,component_cells,ancestry_records=0):
        self.C=C;self.L=L;self.cap=component_cells
        if type(component_cells)is not int or component_cells<1:raise ValueError('actual symbolic component cap')
        self.fixed={};self.mutable={};self.rows={};self.selectors={};self.ops={};self.groups={};self.uses=Counter();self.root=1
        self.ancestry=Ancestry(ancestry_records,L)if ancestry_records else None
        self.doc=None;self.state=None;self.dep={};self.events=0;self.gates=0;self.emitted=0;self.ancestry_deferred=False
    def named(self):
        # Named retained metadata proxy; variable key objects, limbs
        # and Python allocator overhead excluded (external hard AS).
        return 40*(len(self.fixed)+len(self.mutable)+len(self.rows)+len(self.ops)+len(self.selectors)+len(self.groups)+len(self.uses)+len(self.dep))+(0 if self.ancestry is None else 32*len(self.ancestry.nodes)+8*self.ancestry.refs)
    def sync(self):
        if self.state is not None:self.state.admit()
        else:self.C.temp=self.named();self.C.guard()
    def leaf(self,key,value,mutable=False):
        v=box(value)
        if v[0]<0:raise ValueError('actual positive factor leaf')
        if not mutable and v[0]==v[1] and v[0]in(0,1):return int(v[0])
        j=self.C.leaf(key);s=self.C.slot(key);D=self.mutable if mutable else self.fixed
        if s in D and D[s]!=v:raise ValueError('actual immutable semantic leaf identity reused with different value')
        if s in (self.fixed if mutable else self.mutable):raise ValueError('actual distinct fixed/mutable slot')
        D[s]=v;self.sync();return j
    def const(self,v):
        v=F(v);return self.leaf(('const',v),v)
    def operation_row(self,K,a):
        L=self.L;C=self.C
        if K.op is None:return tuple(self.const(v)for v in K.prior)
        row=tuple(map(F,K.op.row(a,L)))
        if len(row)!=K.dim or min(row)<0 or sum(row)!=1:raise ValueError('actual proper conditional operation row')
        if K.key is None:return tuple(self.const(v)for v in row)
        H=(tuple(K.op.inputs),K.dim)
        if K.key in self.ops and self.ops[K.key]!=H:raise ValueError('actual tied typed operation interface')
        self.ops[K.key]=H;k=(K.key,tuple(a))
        out=[]
        for z,v in enumerate(row):out.append(self.leaf(('row',k,z),v,True))
        slots=tuple(C.slot(('row',k,z))for z in range(len(row)))
        if k in self.rows and self.rows[k]!=slots:raise AssertionError('actual row slot identity')
        self.rows[k]=slots;self.sync();return tuple(out)
    def choice_weights(self,M):
        if M.group is None:return (1,)
        K=tuple(k for k,v in M.variants);D={k:int(k==M.initial)for k in K}
        if M.group in self.selectors:
            old,slots=self.selectors[M.group]
            if old!=D:raise ValueError('actual tied provider option set/initial decision')
        A=[]
        for k in K:A.append(self.leaf(('selector',M.group,k),D[k],True))
        self.selectors[M.group]=(D,{k:self.C.slot(('selector',M.group,k))for k in K});self.sync()
        return tuple(A)
    def law(self,M,z,I,W):
        C=self.C;A=[0]*M.dim
        for w,(label,K)in zip(W,M.variants):
            if w==0:continue
            a=tuple(x.value(lambda i:z[I[i]])for x in K.args)
            for j,v in enumerate(self.operation_row(K,a)):A[j]=C.op(3,A[j],C.op(4,w,v))
        return tuple(A)
    def signature(self,M):
        # All actual op/provider choices, including alternatives
        # currently asleep. Duplicate op key retained in variant slot.
        return (M.group,tuple((k,K.key)for k,K in M.variants),M.initial)
    def ancestry_gate(self,M,parent,span=None):
        if self.ancestry is None:return None
        try:return self.ancestry.add(tuple(self.dep[i]for i in parent),self.signature(M),span)
        except AncestryRefused:self.ancestry=None;self.dep.clear();self.ancestry_deferred=True;self.sync();return None
    def internal(self,V,M):
        S=self.state;C=self.C;K,A,D,I=S.scope(M.parents());n=extent(D+(V.dim,),S.cap)
        if M.dim!=V.dim or V.id in S.owner or A and A[-1]>=V.id:raise ValueError('actual causal internal gate type/identity')
        W=self.choice_weights(M)
        with S.reserve(2*n):
            B=[0]*n
            for k,(z,p)in enumerate(S.assignments(K,A,D,I)):
                if p==0:continue
                for j,q in enumerate(self.law(M,z,I,W)):B[k*V.dim+j]=C.op(4,p,q)
            if self.ancestry is not None:
                j=self.ancestry_gate(M,M.parents())
                if j is not None:self.dep[V.id]=j
            for k in K:S.remove(k)
            Q=Comp(A+(V.id,),D+(V.dim,),tuple(B));del B
        S.install(Q)
    def emitted(self,r,V,M,channel,U,group,keep=True):
        C=self.C;S=self.state;pi=tuple(map(F,channel.prior));U=tuple(map(box,U))
        if M.dim!=V.dim or len(U)!=len(pi)or any(p<=0 for p in pi)or sum(pi)!=1 or any(not 0<=a<=b<=1/p for (a,b),p in zip(U,pi))or not sum(p*a for p,(a,b)in zip(pi,U))<=1<=sum(p*b for p,(a,b)in zip(pi,U)):raise ValueError('actual directed neutral observed channel law')
        w=tuple(self.leaf(('observed-unary',r.doc,r.pos,r.role,V.id,j),u)for j,u in enumerate(U))
        if r.program is not None:
            K,A,D,I=S.scope(M.parents());W=self.choice_weights(M);z=0
            for x,p in S.assignments(K,A,D,I):
                if p==0:continue
                q=0
                for a,b in zip(self.law(M,x,I,W),w):q=C.op(3,q,C.op(4,a,b))
                z=C.op(3,z,C.op(4,p,q))
            n,old,m=self.groups.get(group,(0,0,F(1,min(pi))))
            if m!=1/min(pi):raise ValueError('actual emitted reward group carrier bound')
            self.groups[group]=(n+1,C.op(3,old,z),m);self.root=C.op(3,self.root,z);self.emitted+=1
            if self.ancestry is not None:
                span=max(b for a,b in U)-min(a for a,b in U)
                self.ancestry_gate(M,M.parents(),span)
        # Crucial neutral actual target draw: no parents inherited
        # from counterfactual emitted operation. Future writes can
        # refer to THIS observed-role latent identity and its aliases.
        if keep:
            X=tuple(C.op(4,self.const(p),x)for p,x in zip(pi,w));S.install(Comp((V.id,),(V.dim,),X))
            if self.ancestry is not None:
                try:self.dep[V.id]=self.ancestry.add((),None)
                except AncestryRefused:self.ancestry=None;self.dep.clear();self.ancestry_deferred=True
        self.events+=1;self.sync()
    def collect(self,M,gates,unary,*,menu=None,group=None,demand=None):
        if getattr(M,'mode',0):raise ValueError('actual joint neutral reference required')
        if self.state is not None:raise ValueError('fresh actual cold source builder')
        counts=Counter()
        for r in gates:
            if self.doc!=r.doc:self.doc=r.doc;self.dep={};self.state=State(self.C,self.L,self.cap,self.named)
            V=r.gate
            if V is not None:
                self.gates+=1;counts[r.doc]+=1
                keep=demand is None or demand.needed(r.doc,V.id)
                if keep or r.role is not None and r.program is not None:
                    Q=default_menu(M,V)if menu is None else menu(r,V)
                    if not isinstance(Q,Menu):raise TypeError('actual typed causal provider menu')
                    self.uses[self.signature(Q)]+=1;self.sync()
                    if r.role is None:self.internal(V,Q)
                    else:
                        C=M.channels[M.roles[r.role].channel]
                        g=(r.program,tuple(C.prior))if group is None else group(r,C)
                        self.emitted(r,V,Q,C,unary(r,C),g,keep)
                elif r.role is not None:self.events+=1
            self.state.drop(r.drop)
            if self.ancestry is not None:
                for j in r.drop:self.dep.pop(j,None)
            self.sync()
        if demand is not None and (dict(counts)!=demand.counts or self.emitted!=demand.rewards):raise ValueError('actual same complete demand source graph')
        return self
    def finish(self):
        C=self.C
        # Positive group offsets make every requested scalar root
        # admissible even with zero actual reward mass.
        G={g:(n,C.op(3,1,z),m)for g,(n,z,m)in self.groups.items()}
        self.state=None;self.dep.clear();self.sync();P=C.finish()
        return Compiled(P,self.root,G,self.fixed,self.mutable,self.rows,self.selectors,self.ops,self.uses,self.ancestry,self.events,self.gates,self.emitted)

class Compiled:
    def __init__(self,P,root,groups,fixed,mutable,rows,selectors,ops,uses,ancestry,events,gates,emitted):
        self.P=P;self.root=root;self.groups=groups;self.fixed=dict(fixed);self.mutable=dict(mutable)
        self.rows=dict(rows);self.selectors=dict(selectors);self.ops=dict(ops);self.uses=Counter(uses);self.ancestry=ancestry
        self.events=events;self.gates=gates;self.emitted=emitted
    def request(self,L,*,scratch_cap,end,groups=False,retain_support=False):
        R=((v[1],1)for v in self.groups.values())if groups else ((self.root,1),)
        return self.P.request(tuple(R),L,scratch_cap=scratch_cap,end=end,retain_support=retain_support)
    def values(self,rows=(),selectors=()):
        """Actual complete proper tied rows and provider simplex.
        Return all mutable slots; independent source evidence fixed.
        Unmentioned semantic rows remain actual incumbent values."""
        D=dict(self.mutable)
        for k,row in dict(rows).items():
            if k not in self.rows:raise ValueError('actual compiled shared row identity')
            A=tuple(map(F,row));S=self.rows[k]
            if len(A)!=len(S)or min(A)<0 or sum(A)!=1:raise ValueError('actual proper shared conditional row')
            for j,v in zip(S,A):D[j]=(v,v)
        for k,w in dict(selectors).items():
            if k not in self.selectors:raise ValueError('actual compiled provider choice identity')
            _,S=self.selectors[k];w=dict(w)
            if set(w)!=set(S)or min(map(F,w.values()))<0 or sum(map(F,w.values()))!=1:raise ValueError('actual proper shared provider simplex')
            for a,j in S.items():
                z=F(w[a]);D[j]=(z,z)
        return D
    def row0(self,k):return tuple(self.mutable[j][0]for j in self.rows[k])
    def selector0(self,k):return {a:self.mutable[j][0]for a,j in self.selectors[k][1].items()}

def result_boxes(R,result,L):
    if len(R.roots)!=len(result.roots):raise ValueError('actual complete reward root receipt')
    A={}
    for (q,n),(m,x)in zip(R.roots,result.roots):
        if n!=m:raise ValueError('actual root multiplicity')
        A[q]=tuple(map(L.dyadic,x))if result.dyad else box(x)
    return A

def reward_receipt(C,R,result,L,*,groups=False):
    D=result_boxes(R,result,L)
    if groups:
        return {g:(n,(max(F(0),D[q][0]-1),max(F(0),D[q][1]-1)),m)for g,(n,q,m)in C.groups.items()}
    U=D[C.root];return sub(U,(F(1+C.emitted),F(1+C.emitted)))

def gradient(C,R,result,L):
    """Absolute derivative of positive reward root U, from existing
    derivative of ln U. Never divides by current cell probability,
    so neutral zero cells and asleep provider alternatives remain
    visible. Only proper row-simplex directions have invariant meaning."""
    if tuple(R.roots)!=((C.root,1),)or result.gradient is None:raise Refused('actual complete positive cold root adjoint required')
    U=result_boxes(R,result,L)[C.root];G={}
    for j in C.mutable:
        if j not in result.gradient:raise ValueError('actual requested complete mutable gradient')
        d=tuple(map(L.dyadic,result.gradient[j]))if result.dyad else box(result.gradient[j])
        if d[0]<0:raise ValueError('actual positive arithmetic adjoint')
        G[j]=mul(U,d)
    return G

def directional(C,G,rows=(),selectors=()):
    X=C.values(rows,selectors);Z=ZERO
    if set(G)!=set(C.mutable):raise ValueError('actual complete tied cold gradient')
    for j,p in X.items():
        q=C.mutable[j]
        if p[0]!=p[1]or q[0]!=q[1]:raise ValueError('actual exact proper parameter direction')
        d=p[0]-q[0];Z=add(Z,mul(G[j],(d,d)))
    return Z

def endogenous_rows(C,G,*,reserve=F(0)):
    """One robust endogenous proper row/selector direction per actual
    semantic tie, not fixed coordinate values. Same physical op row
    shared across all uses. Global linearization is proposal unless
    finite remainder or exact candidate contraction certifies it.
    reserve: explicit caller semantic constraint, probability mass
    retained from old row (strict emitted candidate requires >0).
    """
    v=F(reserve)
    if not 0<=v<=1:raise ValueError('actual proper retained reserve')
    rows={};sel={};rank=[]
    for k,J in C.rows.items():
        p=C.row0(k);best=None
        for i in range(len(J)):
            q=tuple(v*x+(1-v)*int(i==j)for j,x in enumerate(p))
            z=ZERO
            for j,a,b in zip(J,q,p):z=add(z,mul(G[j],(a-b,a-b)))
            if best is None or(z[0],z[1],-i)>best[0]:best=(z[0],z[1],-i),q,z
        if best is not None and best[2][1]>0:
            rows[k]=best[1];rank.append((best[2],('row',k)))
    for k,(_,J)in C.selectors.items():
        p=C.selector0(k);best=None
        for a in J:
            q={b:v*x+(1-v)*int(a==b)for b,x in p.items()};z=ZERO
            for b,j in J.items():d=q[b]-p[b];z=add(z,mul(G[j],(d,d)))
            if best is None or(z[0],z[1])>best[0]:best=(z[0],z[1]),q,z
        if best is not None and best[2][1]>0:sel[k]=best[1];rank.append((best[2],('selector',k)))
    return rows,sel,tuple(sorted(rank,key=lambda x:(x[0][0],x[0][1]),reverse=True))

def mix_direction(C,rows,selectors,t):
    t=F(t)
    if not 0<=t<=1:raise ValueError('actual proper convex parameter line')
    A={k:tuple((1-t)*a+t*b for a,b in zip(C.row0(k),q))for k,q in rows.items()}
    B={k:{a:(1-t)*p+t*q[a]for a,p in C.selector0(k).items()}for k,q in selectors.items()}
    return A,B

def tv(a,b):return sum((abs(x-y)for x,y in zip(a,b)),F(0))/2

def local_radii(C,rows=(),selectors=()):
    """Whole local kernel TV and within-site bilinear residual for
    simultaneous actual op-cell AND provider-ticket edits.
    Uniform over ALL formal argument assignments, incl zero old mass.
    Absent unchanged formal rows contribute0.
    """
    C.values(rows,selectors);D=defaultdict(F);W={}
    for k,q in dict(rows).items():
        g=k[0];D[g]=max(D[g],tv(C.row0(k),tuple(map(F,q))))
    for k,q in dict(selectors).items():
        p=C.selector0(k);W[k]=(p,{a:F(x)for a,x in q.items()})
    def parts(sig):
        group,variants,initial=sig
        if group in W:p,q=W[group]
        elif group is not None:p=q=C.selector0(group)
        else:p=q={initial:F(1)}
        e=tv(tuple(p[a]for a,k in variants),tuple(q[a]for a,k in variants))
        a=sum((p[x]*D[k]for x,k in variants),F(0));b=sum((q[x]*D[k]for x,k in variants),F(0))
        c=sum((abs(q[x]-p[x])*D[k]for x,k in variants),F(0))
        return min(F(1),e+min(a,b)),c
    return lambda sig:parts(sig)[0],lambda sig:parts(sig)[1]

def finite_certificate(C,G,rows=(),selectors=(),*,unique_cap=None):
    """Safe first-order finite-change enclosure for same compiled
    causal carrier (actual whole-law TV + local bilinear cross).
    This bounds COLD reward, not positive finite emitted raw gain.
    Use exact dirty circuit replay if available/cheaper."""
    if C.ancestry is None:raise Refused('actual optional ancestry certificate unavailable')
    D=directional(C,G,rows,selectors);r,c=local_radii(C,rows,selectors)
    e,R=C.ancestry.remainder(r,c,unique_cap=unique_cap)
    return (D[0]-e,D[1]+e),dict(**R,directional=D,remainder=e)

def jensen(groups,alphas,bits):
    """True source log-likelihood LOWER for actual emitted mixture
    P_alpha=(1-alpha)pi+alpha P, SAME internal neutral causal graph.
    groups mapping -> (N, directed sum E[P/π], maximum 1/minπ).
    Exact full likelihood is positive path expectation, may exceed
    this bound. Detached public neutral prediction always >= lower.
    """
    L=F(0);H=F(0)
    for g,(n,U,m)in groups.items():
        a=F(alphas.get(g,0));m=F(m);u,v=map(F,U)
        if not 0<=a<1 or m<1 or n<0 or not 0<=u<=v:raise ValueError('actual finite positive emission reserve')
        if u>n*m:raise ValueError('actual impossible cold lower mass')
        v=min(F(n)*m,v);x=u/m;y=v/m
        l,h=ticks(1-a,bits);p,q=ticks(1+a*(m-1),bits)
        L+=(n-x)*l+x*p;H+=(n-y)*h+y*q
    return floor(L),ceil(H) # upper on THIS chord, NOT true raw upper

@dataclass(frozen=True)
class Demand:
    """Trusted same immutable actual source/menu identity required.
    Mark byte arrays per doc, not a raw/target packet."""
    masks:object
    counts:object
    rewards:int
    source_token:object=None
    def needed(self,doc,i):
        A=self.masks[doc]
        if type(i)is not int or not 0<=i<len(A):raise ValueError('actual same demand latent ID')
        return bool(A[i])

def demand_pass(M,gates,L,*,menu=None,record_cap,source_token=None,include_reward_target=False):
    """Optional first pass of actual public gate graph (no unary query).
    Every actual reward demands its union-parent ancestor closure;
    neutral observed carrier is a root independent of emitter. Mark
    each needed node once, compact causal adjacency per document.
    Second identical provider stream compiles only demand. Noncontiguous
    IDs or cap explicitly defer this route; streaming full compiler
    remains legal. Actual source/graph immutability caller contract.
    """
    if type(record_cap)is not int or record_cap<1 or array('Q').itemsize!=8:raise ValueError('actual demand record/packing cap')
    D={};counts={};doc=None;P=array('Q',[0]);E=array('Q');A=bytearray();retained=0;rewards=0
    def flush():
        nonlocal retained
        if doc is not None:
            if retained+len(A)+len(P)+len(E)>record_cap:raise Refused('actual demand mask transfer cap')
            D[doc]=bytes(A);counts[doc]=len(A);retained+=len(A)
    for r in gates:
        if doc!=r.doc:
            flush();doc=r.doc;P=array('Q',[0]);E=array('Q');A=bytearray()
        V=r.gate
        if V is None:continue
        if V.id!=len(A):raise Refused('actual noncontiguous latent IDs: direct symbolic route')
        Q=default_menu(M,V)if menu is None else menu(r,V);parents=Q.parents()
        if any(i>=V.id for i in parents):raise ValueError('actual earlier provider argument IDs')
        R=parents if r.role is None else ()
        if retained+len(A)+len(P)+len(E)+2+len(R)>record_cap:raise Refused('actual compact causal demand cap')
        E.extend(R);P.append(len(E));A.append(0)
        if r.role is not None and r.program is not None:
            rewards+=1;stack=list(parents)+([V.id]if include_reward_target else [])
            while stack:
                i=stack.pop()
                if A[i]:continue
                A[i]=1;b,e=int(P[i]),int(P[i+1])
                if retained+len(A)+len(P)+len(E)+len(stack)+e-b>record_cap:raise Refused('actual demand closure scratch cap')
                stack.extend(E[b:e]);L.work(1+e-b,retained+len(A)+len(P)+len(E)+len(stack),'actual cold causal ancestry demand')
        L.work(1+len(R),retained+len(A)+len(P)+len(E),'actual packed neutral source topology')
    flush()
    return Demand(D,counts,rewards,source_token)

def optimal_alphas(groups,*,reserve_denominator=None):
    """Source-derived strongest robust per-group chord rates.
    Boundary strict positive reserve uses actual one-byte rounding
    theorem or explicit caller denominator. Physical emitted op
    scaling and full CP fee must still materialize."""
    A={}
    for g,(n,U,m)in groups.items():
        if n<=0 or m<=1 or U[0]<=n:A[g]=F(0);continue
        z=(F(U[0])-n)/(n*(m-1))
        if z>=1:
            D=2+3*n//16 if reserve_denominator is None else reserve_denominator
            if type(D)is not int or D<2:raise ValueError('actual positive emitted reserve')
            z=F(D-1,D)
        A[g]=z
    return A

