"""Learned finite causal positional operations, no supplied latent trace.
Forward/inverse folding of prefix constraints, first-use gauge coarsening,
exact min physical completion of shared operation library in packed codec.
All-byte future law decoded; FIT-only partition equality not population.
"""
from dataclasses import dataclass
from collections import defaultdict,deque,Counter
from itertools import product
from donor_key_structure import Budget,Refuse,ul
from operator_syntax import put,get,field,readfield,pack,unpack

class Trie:
    def __init__(self,docs,B=None):
        self.docs=tuple(bytes(w)for w in docs);self.edges=[];self.paths=[];C={};n=1
        for w in self.docs:
            p=0;R=[0]
            for a in w:
                if B:B.charge('prefix trie')
                k=p,a
                if k not in C:C[k]=n;self.edges.append((p,a,n));n+=1
                p=C[k];R.append(p)
            self.paths.append(tuple(R))
        self.n=n;self.edges=tuple(self.edges);self.paths=tuple(self.paths)
        if B:B.retain(n+len(self.edges))

@dataclass(frozen=True)
class Folded:
    partition:tuple # original prefix node -> forced component id
    edges:tuple     # quotient deterministic partial graph
    unequal:tuple  # demanded inequalities on quotient nodes
    @property
    def n(self):return max(self.partition)+1

def fold(T,equalities=(),inequalities=(),reversible=True,B=None):
    """Least forced equality closure of hypothesized prefix constraints.
    Inverse closure iff requiring permutation transitions. Exact
    existential feasibility over some finite unrestricted state count."""
    B=B or Budget();n=T.n;P=list(range(n));size=[1]*n
    O=[{}for _ in P];I=[{}for _ in P]
    for a,c,b in T.edges:O[a][c]=b;I[b][c]=a
    def find(x):
        while P[x]!=x:P[x]=P[P[x]];x=P[x]
        return x
    E=deque(equalities);neq=tuple(inequalities)
    if any(not(0<=a<n and 0<=b<n)for a,b in tuple(E)+neq):raise ValueError('prefix constraint range')
    while E:
        a,b=map(find,E.popleft());B.charge('fold equality')
        if a==b:continue
        if size[a]<size[b]:a,b=b,a
        P[b]=a;size[a]+=size[b]
        for Q in (O,I)if reversible else(O,):
            for c,v in Q[b].items():
                B.charge('fold map merge')
                if c in Q[a]:E.append((Q[a][c],v))
                else:Q[a][c]=v
            Q[b].clear()
        B.retain(n+sum(len(q)for q in O)+(sum(len(q)for q in I)if reversible else 0)+len(E))
    if any(find(a)==find(b)for a,b in neq):return None
    C={};R=tuple(C.setdefault(find(i),len(C))for i in range(n))
    U=tuple(sorted(set((R[a],c,R[b])for a,c,b in T.edges)))
    D=tuple(sorted(set(tuple(sorted((R[a],R[b])))for a,b in neq)))
    F={};G={}
    for a,c,b in U:
        if (c,a)in F and F[c,a]!=b:raise ArithmeticError('forward fold')
        if reversible and(c,b)in G and G[c,b]!=a:raise ArithmeticError('inverse fold')
        F[c,a]=b;G[c,b]=a
    return Folded(R,U,D)

@dataclass(frozen=True)
class Trace:
    states:tuple # actual original prefix node state
    partial:tuple # each (raw byte, tuple((source,dest),...))
    n:int
    reversible:bool

def traces(T,reversible=True,max_states=None,equalities=(),inequalities=(),B=None,exact_states=None):
    """Exactly one first-use representative for each feasible coarsening
    of the least required fold, under declared max states. No label
    permutation or unseen transition-table enumeration."""
    B=B or Budget();Q=fold(T,equalities,inequalities,reversible,B)
    if Q is None:return
    n=Q.n;cap=n if max_states is None else min(n,max_states)
    if cap<1:return
    A=[[]for _ in range(n)];O=[[]for _ in range(n)];N=[set()for _ in range(n)]
    for a,c,b in Q.edges:
        A[a].append((a,c,b))
        if b!=a:A[b].append((a,c,b))
        O[a].append(b)
    for a,b in Q.unequal:N[a].add(b);N[b].add(a)
    order=[0];seen={0}
    for a in order:
        for b in sorted(O[a]):
            if b not in seen:seen.add(b);order.append(b)
    assert len(order)==n
    V=[-1]*n;F={};G={}
    def go(i,m):
        B.charge('state quotient prefixes')
        if exact_states is not None and(m>exact_states or m+n-i<exact_states):return
        if i==n:
            D=defaultdict(list)
            for(c,a),b in F.items():D[c].append((a,b))
            yield Trace(tuple(V[x]for x in Q.partition),tuple((c,tuple(sorted(R)))for c,R in sorted(D.items())),m,reversible)
            return
        u=order[i]
        # Forced from any fully assigned source/target operation.
        forced=set()
        for a,c,b in A[u]:
            if b==u and a!=u and V[a]>=0 and(c,V[a])in F:forced.add(F[c,V[a]])
            if reversible and a==u and b!=u and V[b]>=0 and(c,V[b])in G:forced.add(G[c,V[b]])
        if len(forced)>1:return
        choices=(0,)if not i else tuple(forced)if forced else range(min(m+1,cap))
        for z in choices:
            if z<0 or z>m or z>=cap or any(V[v]==z for v in N[u]):continue
            V[u]=z;new=[];ok=True
            for a,c,b in A[u]:
                x,y=V[a],V[b]
                if x<0 or y<0:continue
                B.charge('state operation constraints')
                k=(c,x);l=(c,y)
                if k in F and F[k]!=y or reversible and l in G and G[l]!=x:ok=False;break
                if k not in F:F[k]=y;new.append((F,k))
                if reversible and l not in G:G[l]=x;new.append((G,l))
            if ok:yield from go(i+1,max(m,z+1))
            for D,k in reversed(new):del D[k]
            V[u]=-1
    yield from go(0,0)

def wbits(n):return(n-1).bit_length()
def op_wire(row):
    n=len(row);w=wbits(n)
    if n<1 or any(type(x)is not int or not 0<=x<n for x in row):raise ValueError('operation row')
    A=[b'\0'+pack(row,w)]
    J=[(i,x)for i,x in enumerate(row)if i!=x]
    A.append(b'\1'+put(len(J))+pack(tuple(v for p in J for v in p),w))
    C=Counter(row);k=max(C.values())
    # All modal values have same physical fee; choose canonical wire.
    for d,m in C.items():
        if m!=k:continue
        J=[(i,x)for i,x in enumerate(row)if x!=d]
        A.append(b'\2'+put(len(J))+pack((d,)+tuple(v for p in J for v in p),w))
    return min(A,key=lambda z:(len(z),z))
def op_read(z,n):
    if not z:raise ValueError('operation extent')
    w=wbits(n);tag=z[0];p=1
    if tag==0:R,p=unpack(z,p,n,w)
    elif tag in(1,2):
        k,p=get(z,p)
        if k>n:raise ValueError('operation exception count')
        V,p=unpack(z,p,2*k+int(tag==2),w)
        if tag==1:R=list(range(n));J=V
        else:R=[V[0]]*n;J=V[1:]
        for i,x in zip(J[::2],J[1::2]):
            if not 0<=i<n:raise ValueError('operation source')
            R[i]=x
        R=tuple(R)
    else:raise ValueError('operation mode')
    if p!=len(z)or op_wire(R)!=z:raise ValueError('canonical operation code')
    return R

def compatible(n,parts,reversible):
    P={};Q={}
    for a,b in parts:
        if not(0<=a<n and 0<=b<n):raise ValueError('partial map')
        if a in P and P[a]!=b:return None
        if reversible and b in Q and Q[b]!=a:return None
        P[a]=b;Q[b]=a
    return P

def complete_op(n,parts,reversible):
    """Minimum bytes for actual declared packed dense/identity/constant
    row codecs (not lex min across all completions). State ID width
    invariant under simultaneous gauge relabeling."""
    P=compatible(n,parts,reversible)
    if P is None:return None
    R=[]
    if reversible:
        Q=set(P.values());U=set(range(n))-set(P);V=set(range(n))-Q
        a=P.copy()
        for i in sorted(U&V):a[i]=i
        U=set(range(n))-set(a);V=set(range(n))-set(a.values())
        a.update(zip(sorted(U),sorted(V)))
        R.append(tuple(a[i]for i in range(n)))
        # Dense and constant sparse permutation widths are independent
        # of which completion. Identity sparse minimizes moved entries
        # by every independently available fixed point.
    else:
        R.append(tuple(P.get(i,i)for i in range(n)))
        R.append(tuple(P.get(i,0)for i in range(n)))
        C=Counter(P.values());k=max(C.values(),default=0)
        d=next((i for i,v in sorted(C.items())if v==k),0)
        R.append(tuple(P.get(i,d)for i in range(n)))
    return min(R,key=lambda v:(len(op_wire(v)),op_wire(v)))

@dataclass(frozen=True)
class Library:
    n:int
    default:tuple
    groups:tuple # ((bytes sorted disjoint symbols, op row), ...)
    def __post_init__(self):
        if self.n<1 or len(self.default)!=self.n:raise ValueError('library shape')
        op_wire(self.default);seen=set();prev=-1;rows=set()
        for s,r in self.groups:
            if not isinstance(s,bytes)or not s or s!=bytes(sorted(set(s)))or s[0]<=prev or seen.intersection(s)or len(r)!=self.n or r==self.default or r in rows:raise ValueError('canonical shared operation groups')
            seen.update(s);prev=s[0];rows.add(r);op_wire(r)
    @property
    def reversible(self):return all(len(set(r))==self.n for r in(self.default,)+tuple(r for s,r in self.groups))
    def delta(self,c):
        for s,r in self.groups:
            if c in s:return r
        return self.default
    def state(self,w):
        z=0
        for c in w:z=self.delta(c)[z]
        return z
    def wire(self):
        return b'PKL1'+put(self.n)+field(op_wire(self.default))+put(len(self.groups))+b''.join(field(s)+field(op_wire(r))for s,r in self.groups)
    @classmethod
    def read(cls,z):
        if z[:4]!=b'PKL1':raise ValueError('library magic')
        n,p=get(z,4);b,p=readfield(z,p);D=op_read(b,n);k,p=get(z,p);R=[]
        for _ in range(k):
            a,p=readfield(z,p);b,p=readfield(z,p);R.append((a,op_read(b,n)))
        X=cls(n,D,tuple(R))
        if p!=len(z)or X.wire()!=z:raise ValueError('canonical library')
        return X

def library_from(n,default,group):
    D=defaultdict(set)
    for symbols,r in group:
        if r!=default:D[r].update(symbols)
    return Library(n,default,tuple(sorted((bytes(sorted(s)),r)for r,s in D.items())))

def min_operation_bank(n,parts,reversible,make,keyset_wire,B=None):
    """Actual finite shared operation dictionary partition for arbitrary
    context-key namespace. make(default,[(key tuple,row),...]) returns
    canonical wire; exact keyset_wire tariff; merge/default collapse only
    decreases bytes. Same solver for raw bytes and lifted fiber contexts."""
    B=B or Budget();P=tuple(parts);m=len(P);allmask=(1<<m)-1
    identity=tuple(range(n));C={};symbols=tuple(c for c,_ in P)
    baseline=[]
    for c,R in P:
        x=complete_op(n,R,reversible);assert x is not None;baseline.append(((c,),x))
    best=min((make(d,baseline)for d in set([identity]+[r for s,r in baseline])),key=lambda x:len(x.wire()))
    if all(all(a==b for a,b in R)for c,R in P):return make(identity,()),dict(complete=True,partitions=0,groups=0)
    def group(mask):
        if mask in C:return C[mask]
        B.charge('operation group completion',1+mask.bit_count())
        A=[j for j in range(m)if mask>>j&1]
        R=complete_op(n,tuple(x for j in A for x in P[j][1]),reversible)
        C[mask]=None if R is None else(tuple(symbols[j]for j in A),R)
        B.retain(len(C))
        return C[mask]
    memo={0:{0:(0,())}}
    def solve(mask):
        if mask in memo:return memo[mask]
        D={};a=mask&-mask;r=mask
        while r:
            if r&a:
                G=group(r)
                if G is not None:
                    s,x=G;v=len(keyset_wire(s))+len(field(op_wire(x)))
                    for k,(b,Q)in solve(mask^r).items():
                        B.charge('operation partition join')
                        q=b+v;z=k+1
                        if z not in D or q<D[z][0]:D[z]=(q,Q+(G,))
            r=(r-1)&mask
        memo[mask]=D;B.retain(len(C)+sum(len(v)for v in memo.values()));return D
    complete=True
    try:
        d=allmask
        while True:
            B.charge('default operation choice')
            G=group(d)if d else((),identity)
            if G is not None:
                for k,(b,R)in solve(allmask^d).items():
                    X=make(G[1],R);B.charge('actual operation wire')
                    if len(X.wire())<len(best.wire()):best=X
            if not d:break
            d=(d-1)&allmask
    except(Refuse,RecursionError,MemoryError):complete=False
    return best,dict(complete=complete,partitions=len(memo),groups=len(C),bytes=len(best.wire()))

def min_library(trace,B=None):
    """Exact minimum physical shared raw-byte operation library for this
    observed trace, packed row codecs; refusal retains feasible fallback."""
    X,S=min_operation_bank(trace.n,trace.partial,trace.reversible,
            lambda d,R:library_from(trace.n,d,tuple((bytes(s),r)for s,r in R)),
            lambda s:field(bytes(s)),B)
    X=Library.read(X.wire())
    for c,R in trace.partial:assert all(X.delta(c)[a]==b for a,b in R)
    if trace.reversible:assert X.reversible
    return X,S
