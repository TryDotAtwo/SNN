"""KEL1: proper observed-event mutable semantic memory.
Reuse the actual learned KWR1-schema operations and FNG base. A
completed observed LF frame triggers a proper tied write-effect row,
whether its bytes came from literal or native emission. No hidden
gold/current answer or sampled operation label enters the effect.
Gate 1 exactly KWR1, gate 0 removes that module (empty prior).
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from bisect import bisect_left
from reward_transducer_search import uv,blob,Reader,Refuse
import causal_keyed_writer as K
from frozen_context_native import ExactFrozen
from types import SimpleNamespace

def pq(q):
    q=F(q)
    if q<0:raise ValueError("positive ticket")
    return uv(q.numerator)+uv(q.denominator)
def key_wire(k):
    m,x=k;return uv(m)+uv(len(x))+b''.join(map(blob,x))
def world_wire(W):
    return uv(len(W))+b''.join(key_wire(k)+blob(v)for k,v in W)
def keyget(W,k):return dict(W).get(k)
def apply(W,D):
    V=dict(W);V.update(D);return tuple(sorted(V.items()))
class Model:
    def __init__(self,KWR,gates):
        G=tuple(map(F,gates))
        if len(G)!=len(KWR.modules)or any(not 0<=q<=1 for q in G):raise ValueError("actual write gates")
        A=tuple((m,q)for m,q in zip(KWR.modules,G)if q)
        self.K=K.Model(KWR.base,tuple(m for m,q in A));self.G=tuple(q for m,q in A)
    @property
    def base(self):return self.K.base
    @property
    def modules(self):return self.K.modules
    def wire(self):
        old=self.K.wire()
        if all(q==1 for q in self.G):return old
        h=b'KEL1'+blob(old);G=self.G;C=[h+b'\0'+b''.join(map(pq,G))]
        A=tuple((i,q)for i,q in enumerate(G)if q!=1);C.append(h+b'\1'+uv(len(A))+b''.join(uv(i)+pq(q)for i,q in A))
        if len(set(G))==1:C.append(h+b'\2'+pq(G[0]))
        return min(C,key=lambda w:(len(w),w))
    @classmethod
    def load(cls,w):
        if w[:4]!=b'KEL1':
            old=K.Model.read(w);return cls(old,(F(1),)*len(old.modules))
        R=Reader(w);R.raw(4);M=K.Model.read(R.word());n=len(M.modules);tag=R.raw(1)[0]
        def get():return F(R.uint(),R.uint())
        if tag==0:G=tuple(get()for _ in range(n))
        elif tag==1:
            G=[F(1)]*n;seen=set()
            for _ in range(R.uint()):
                i=R.uint()
                if i>=n or i in seen:raise ValueError("gate row")
                seen.add(i);G[i]=get()
        elif tag==2:G=(get(),)*n
        else:raise ValueError("gate layout")
        X=cls(M,G)
        if R.i!=len(w)or X.wire()!=w:raise ValueError("canonical KEL1")
        return X

def writes(M,X):
    """Actual completed observed token sequence. Match all ordered
    writer programs of each module; exact KWR last-writer tie order.
    One module-level atomic delta; each event draws its gate once.
    """
    out=[]
    for j,m in enumerate(M.modules):
        D={}
        for w in m.writers:
            z=w.match(X)
            if z is not None:
                k,v=z;v=K.emit(v)
                if v:D[(j,k)]=v
        if D:out.append((j,tuple(sorted(D.items()))))
    return tuple(out)
def reads(M,X):
    R=[]
    for j,m in enumerate(M.modules):
        z=m.reader.match(X)
        if z is not None:R.append((j,z[0]))
    return tuple(R)
def changes(W,R,G,charge=None):
    """Disjoint positive mixture over actual module-level effects.
    Atomic cross-key writes, shared gate parameter not shared coin.
    """
    X={W:F(1)}
    for j,D in R:
        q=G[j]
        if not q:continue
        Y=defaultdict(F)
        for w,p in X.items():
            if charge is not None:charge(1,len(Y)+1)
            if q!=1:Y[w]+=p*(1-q)
            Y[apply(w,D)]+=p*q
        X=Y
    return X

class Online:
    """Exact proper full and selected byte consumer. No future
    liveness from FIT is used in generation. Raw state/map costs paid.
    """
    def __init__(self,M,work=None,max_records=None,max_payload=None,max_bits=None,cache_bytes=0):
        self.M=M;self.B=ExactFrozen(M.base);self.S=SimpleNamespace(B=SimpleNamespace(alphabet=tuple(range(256))));self.W=work;self.rcap=max_records;self.bcap=max_payload;self.limbs=max_bits;self.cache_cap=cache_bytes;self.cache=[{},0];self.peak_payload=0;self.peak_rows=0;self.reset()
    def charge(self,n=1,records=0):
        if self.W is not None:self.W.charge(n,records)
    def checkq(self,p):
        if self.limbs is not None and max(p.numerator.bit_length(),p.denominator.bit_length())>self.limbs:raise Refuse("actual exact coefficient bit admission")
        return p
    def reset(self):
        self.hist=b'';self.line=b'';self.keys=();self.R={((),None):F(1)}
    def wire_state(self,R=None,hist=None,line=None,keys=None):
        R=self.R if R is None else R;hist=self.hist if hist is None else hist;line=self.line if line is None else line;keys=self.keys if keys is None else keys
        q=blob(hist)+blob(line)+uv(len(keys))+b''.join(map(key_wire,keys))+uv(len(R))
        A=tuple(sorted(world_wire(w)+(b'\0'if k is None else b'\1'+blob(k))+pq(p)for (w,k),p in R.items()))
        return q+b''.join(map(blob,A))
    def check(self,R,hist,line,keys):
        n=len(R);b=len(self.wire_state(R,hist,line,keys));self.peak_rows=max(n,self.peak_rows);self.peak_payload=max(b,self.peak_payload)
        self.charge(0,n)
        if self.rcap is not None and n>self.rcap or self.bcap is not None and b>self.bcap:raise Refuse("actual KEL live rows/payload")
    def probability(self,y):
        self.charge();l=self.B.leaf(self.hist);k=(l,y);D=self.cache[0]
        if k in D:return D[k]
        from semantic_shared_renewal_io import Unresolved
        try:p=self.checkq(self.B.probability(l,y,bitcap=self.limbs))
        except Unresolved as ex:raise Refuse(str(ex))from ex
        z=len(uv(l))+1+len(pq(p))
        if self.cache[1]+z<=self.cache_cap:D[k]=p;self.cache[1]+=z
        return p
    def arms(self,W):
        D=dict(W);R=[]
        for j,k in self.keys:
            v=D.get((j,k))
            if v is not None:R.append((v,self.M.modules[j].rate))
        return R
    def law(self):
        b=F(0);A=defaultdict(F)
        for (W,k),p in self.R.items():
            self.charge()
            if k is not None:A[k[0]]+=p;continue
            R=self.arms(W);z=1+sum((q for w,q in R),F(0));b+=p/z
            for w,q in R:A[w[0]]+=p*q/z
        q=tuple(self.checkq(b*self.probability(y)+A[y])for y in range(256))
        if sum(q)!=1:raise RuntimeError("proper KEL next law")
        return q
    def greedy(self):
        q=self.law();return min(range(256),key=lambda y:(-q[y],y))
    def observe(self,y):
        p0=self.probability(y);A=defaultdict(F)
        def put(W,k,p):
            self.charge()
            if p:A[W,k]=self.checkq(A[W,k]+p);self.charge(0,len(A))
        for (W,k),p in self.R.items():
            self.charge()
            if k is not None:
                if k[0]==y:put(W,k[1:]or None,p)
                continue
            R=self.arms(W);z=self.checkq(1+sum((q for w,q in R),F(0)));put(W,None,p*p0/z)
            for w,q in R:
                if w[0]==y:put(W,w[1:]or None,p*q/z)
        z=self.checkq(sum(A.values(),F(0)))
        if not z:return F(0)
        hist=(self.hist+bytes((y,)))[-self.B.D:]if self.B.D else b'';line=self.line;keys=()
        if y==10:
            if any(k is not None for W,k in A):raise RuntimeError("LF must synchronize native suffix")
            self.charge(sum(len(m.writers)for m in self.M.modules));E=writes(self.M,K.lex(line));Q=defaultdict(F)
            for (W,k),p in A.items():
                for W1,q in changes(W,E,self.M.G,self.charge).items():
                    self.charge();Q[W1,None]=self.checkq(Q[W1,None]+p*q);self.charge(0,len(Q))
            A=Q;line=b''
        else:
            if y==9:
                if any(k is not None for W,k in A):raise RuntimeError("TAB must synchronize native suffix")
                self.charge(len(self.M.modules));keys=reads(self.M,K.lex(line))
            line=line+bytes((y,))
        R={k:self.checkq(p/z)for k,p in A.items()}
        self.check(R,hist,line,keys);self.R=R;self.hist=hist;self.line=line;self.keys=keys;return z
    step=observe

