"""Proper causal public odds model over actual old context event addresses.
A recipe selects any ancestor of its resolved current old leaf, any finite
age interval, and positive primitive odds by observed previous/remote group
or missing. This is the matched deterministic control, not a claim that
all persistent memory must use these address keys.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,deque
from causal_native_package import u,blob,Reader as Code,finish,index
from broad_mass_learning import FULL
from broad_public_odds import rate_read,rate_wire
from broad_role_transport import Channel
from leaf_role_policy import base_bank,pack,unpack,deltas,read_deltas,ref_codec,read_refs,LeafPolicy
from role_operator_library import Binding

@dataclass(frozen=True)
class Recipe:
    step:int
    lo:int
    hi:object
    rates:tuple
    def __post_init__(self):
        A=tuple(map(F,self.rates))
        if type(self.step)is not int or self.step<0 or type(self.lo)is not int or self.lo<1 or self.hi is not None and (type(self.hi)is not int or self.hi<self.lo)or len(A)!=6 or min(A)<=0:raise ValueError('actual causal address/age/positive odds')
        object.__setattr__(self,'rates',A)
    def neutral(self):return all(r==1 for r in self.rates)
    def key(self):return u(self.step)+u(self.lo)+u(0 if self.hi is None else self.hi)+b''.join(blob(rate_wire(r))for r in self.rates)
    def address(self,B,leaf):
        index(leaf,len(B.parent))
        for _ in range(self.step):
            if not leaf:raise ValueError('actual resolved ancestor path too short')
            leaf=B.parent[leaf]
        return leaf
    def rate(self,prev,remote):return self.rates[3*prev+remote]

def bank_wire(A):
    K=tuple(sorted({r for a in A for r in a.rates},key=rate_wire));I={r:i for i,r in enumerate(K)}
    p=b'\0'+u(len(A))+b''.join(a.key()for a in A)
    q=b'\1'+u(len(K))+b''.join(blob(rate_wire(r))for r in K)+u(len(A))+b''.join(u(a.step)+u(a.lo)+u(0 if a.hi is None else a.hi)+ref_codec(tuple(I[r]for r in a.rates),len(K))for a in A)
    return min((p,q),key=lambda x:(len(x),x))
def bank_read(w):
    R=Code(w);t=R.raw(1)[0];K=()
    if t==1:K=tuple(rate_read(R.blob())for _ in range(R.uint()))
    elif t!=0:raise ValueError('actual remote odds bank tag')
    A=[]
    for _ in range(R.uint()):
        a,b,c=R.uint(),R.uint(),R.uint();rates=tuple(rate_read(R.blob())for _ in range(6))if t==0 else tuple(K[i]for i in read_refs(R,6,len(K)))
        A.append(Recipe(a,b,c or None,rates))
    A=tuple(A);finish(R,bank_wire(A));return A

def policy_wire(B,A,k):
    N=len(B.parent)
    if len(A)!=N or k<1 or any(not 0<=x<k for x in A):raise ValueError('actual exact leaf policy')
    # 0=no recipe; remaining bank refs one-based. Three generic exact
    # encodings, actual bytes determine choice, including default/root.
    p=b'\0'+ref_codec(A,k);D=Counter(A);default=min(D,key=lambda j:(-D[j],len(u(j)),j));S=tuple(i for i,x in enumerate(A)if x!=default)
    q=b'\1'+u(default)+u(len(S))+deltas(S)+ref_codec(tuple(A[i]for i in S),k)
    opts=[p,q]
    if b'' not in B.ids or A[B.ids[b'']]==A[0]:
        def bind(x):return None if not x else Binding(x-1,())
        rows=tuple((i,bind(A[i]))for i in range(1,N)if B.contexts[i-1]and A[i]!=A[B.parent[i]])
        L=LeafPolicy(B,bind(A[0]),rows)
        if tuple(0 if b is None else b.program+1 for b in L.compiled_leaves())==A:opts.append(b'\2'+blob(L.wire()))
    return min(opts,key=lambda x:(len(x),x))
def policy_read(w,B,k):
    R=Code(w);t=R.raw(1)[0];N=len(B.parent)
    if t==0:A=read_refs(R,N,k)
    elif t==1:
        d=R.uint();index(d,k);S=read_deltas(R,R.uint());X=read_refs(R,len(S),k);A=[d]*N
        for i,x in zip(S,X):A[index(i,N)]=x
        A=tuple(A)
    elif t==2:
        L=LeafPolicy.read(R.blob(),B);A=tuple(0 if b is None else b.program+1 for b in L.compiled_leaves())
        if any(b is not None and b.selectors for b in L.compiled_leaves()):raise ValueError('actual remote policy no external selector')
    else:raise ValueError('actual remote odds policy')
    finish(R,policy_wire(B,A,k));return A

class RemoteOdds:
    def __init__(self,old,mask,recipes,warmup=2,write_start=1,base=None):
        if type(old)is not bytes or type(mask)is not int or not 0<mask<FULL or type(warmup)is not int or warmup<1 or type(write_start)is not int or write_start<0:raise ValueError('actual proper causal remote odds model')
        B=base_bank(old)if base is None else base_bank(base)
        if base is not None and B.cp!=base_bank(old).cp:raise ValueError('actual same old public FNG')
        A=tuple(recipes)
        if len(A)!=len(B.parent)or any(a is not None and not isinstance(a,Recipe)for a in A):raise ValueError('actual complete leaf assignment')
        A=tuple(None if a is None or a.neutral()else a for a in A)
        K=tuple(sorted({a for a in A if a is not None},key=Recipe.key));I={a:i+1 for i,a in enumerate(K)}
        self.old=old;self.mask=mask;self.channel=Channel.fair(mask);self.base=B;self.warmup=warmup;self.write_start=write_start;self.recipes=K;self.ids=tuple(0 if a is None else I[a]for a in A);self.R=A
        self.addresses=tuple(None if a is None else a.address(B,i)for i,a in enumerate(A));D={}
        for a,k in zip(A,self.addresses):
            if k is not None:D[k]=max(D.get(k,0),a.lo)
        self.required=D
    def wire(self):
        return b'ROP1'+blob(self.old)+blob(self.channel.wire())+u(self.warmup)+u(self.write_start)+blob(bank_wire(self.recipes))+blob(policy_wire(self.base,self.ids,len(self.recipes)+1))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'ROP1':raise ValueError('actual remote odds checkpoint')
        old=R.blob();A=Channel.read(R.blob());warmup=R.uint();write_start=R.uint()
        if not A.binary_set:raise ValueError('actual proper binary mass channel')
        B=base_bank(old);K=bank_read(R.blob());ids=policy_read(R.blob(),B,len(K)+1)
        M=cls(old,A.groups[0],tuple(None if not i else K[i-1]for i in ids),warmup,write_start,B);finish(R,M.wire());return M
    def reader(self):return Reader(self)
    @property
    def paid_bytes(self):return len(self.wire())-len(self.old)

class Reader:
    def __init__(self,M):self.M=M;self.reset()
    def reset(self):
        self.depth=0;self.history=b'';self.prev=None;self.memory={k:deque()for k in self.M.required}
    def rate(self):
        M=self.M
        if self.depth<M.warmup:return F(1)
        v=M.base.leaf(self.history);a=M.R[v]
        if a is None:return F(1)
        k=M.addresses[v];r=2
        for t,z in reversed(self.memory[k]):
            age=self.depth-t
            if age<a.lo:continue
            if a.hi is None or age<=a.hi:r=z
            break
        return a.rate(self.prev,r)
    def ratio(self,y,q):
        index(y,256);q=F(q);r=self.rate()
        if not 0<=q<=1:raise ValueError('actual old group mass')
        return (r if self.M.mask>>y&1 else 1)/(1+(r-1)*q)
    def law(self,B):
        B=tuple(map(F,B))
        if len(B)!=256 or min(B)<0 or sum(B)!=1:raise ValueError('actual old proper law')
        q=sum(B[y]for y in range(256)if self.M.mask>>y&1);r=self.rate();d=1+(r-1)*q
        return tuple(b*(r if self.M.mask>>y&1 else 1)/d for y,b in enumerate(B))
    def observe(self,y):
        index(y,256);M=self.M;g=(M.mask>>y)&1
        if self.depth>=M.write_start:
            k=M.base.leaf(self.history)
            while True:
                if k in self.memory:
                    Q=self.memory[k];Q.append((self.depth,g));lim=self.depth+1-M.required[k]
                    # For every possible future requested lower age <= max,
                    # all records before the newest <= lim are forever shadowed.
                    while len(Q)>1 and Q[1][0]<=lim:Q.popleft()
                if not k:break
                k=M.base.parent[k]
        self.depth+=1;self.prev=g;n=M.base.D;self.history=(self.history+bytes([y]))[-n:]if n else b''
