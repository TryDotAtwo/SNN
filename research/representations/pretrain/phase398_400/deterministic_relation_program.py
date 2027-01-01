"""Standalone deterministic WRL1 typed positive BAG operation runtime.

Exact SAME physical WRL1 Call/Clause/Operation/Program wire and typed
schemas as the general event-owner moment program. Here primitive
rows are actually deterministic observed tuples, so duplicate equal
occurrences aggregate integer multiplicities exactly. No hidden
owner correlations, no historical graph/latent parser dependencies.

Arbitrary finite earlier-operation call DAG, repeated aliases, clause
weights, existential local variables over actual typed observed value
domain. Stream bound calls/joins with actual sparse postings when
admitted; complete direct scan fallback. Distinct proof choices add;
ordinary homomorphism may reuse the same actual row occurrence.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from causal_native_package import Reader,u,finish,index
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

@dataclass(frozen=True)
class Spec:
    ports:tuple
    def __post_init__(self):
        if type(self.ports)is not tuple or any(type(r)is not tuple or any(type(t)is not int or t<0 for t in r)for r in self.ports):raise ValueError("actual typed relational carrier")

def _nat(a):return type(a)is int and a>=0
def _tuple(X):return type(X)is tuple and all(_nat(x)for x in X)
def _canon(X):
    D={};return tuple(D.setdefault(x,len(D))for x in X)
def _vec(X):return u(len(X))+b"".join(map(u,X))
def _readvec(R):return tuple(R.uint()for _ in range(R.uint()))

@dataclass(frozen=True)
class Call:
    kind:int # 0 actual primitive route, 1 actual earlier definition
    ref:int
    args:tuple # actual ordered local typed variables
    alias:object=None # optional exact primitive WITHIN-edge alias partition
    def __post_init__(self):
        if type(self.kind)is not int or self.kind not in(0,1)or not _nat(self.ref)or not _tuple(self.args):raise ValueError("actual typed reusable relation call")
        if self.alias is not None and(self.kind or not _tuple(self.alias)or _canon(self.alias)!=self.alias or len(self.alias)!=len(self.args)):raise ValueError("actual primitive full alias condition")
    def wire(self):return bytes((self.kind,))+u(self.ref)+_vec(self.args)+bytes((self.alias is not None,))+(b""if self.alias is None else _vec(self.alias))
    @classmethod
    def read(cls,R):
        k,j,A,b=R.raw(1)[0],R.uint(),_readvec(R),R.raw(1)[0]
        if b not in(0,1):raise ValueError("actual primitive alias flag")
        return cls(k,j,A,_readvec(R)if b else None)
    def remap(self,M):return Call(self.kind,self.ref,tuple(M[x]for x in self.args),self.alias)

@dataclass(frozen=True)
class Clause:
    types:tuple # all actual local value sorts
    head:tuple # ordered output ports, repetition allowed
    body:tuple # physical positive bag conjunction
    weight:int=1 # nonnegative learned tickets, omit zero clause
    def __post_init__(self):
        if not _tuple(self.types)or not _tuple(self.head)or type(self.body)is not tuple or any(not isinstance(c,Call)for c in self.body)or not _nat(self.weight)or not self.weight:raise ValueError("actual positive typed relation clause")
        X=set(self.head)
        for c in self.body:X.update(c.args)
        if X!=set(range(len(self.types))):raise ValueError("every local variable participates in actual clause")
    def wire(self):return _vec(self.types)+_vec(self.head)+u(self.weight)+u(len(self.body))+b"".join(c.wire()for c in self.body)
    @classmethod
    def read(cls,R):
        T,O,q=_readvec(R),_readvec(R),R.uint()
        return cls(T,O,tuple(Call.read(R)for _ in range(R.uint())),q)

@dataclass(frozen=True)
class Operation:
    signature:tuple # physical ordered output value sorts
    clauses:tuple
    def __post_init__(self):
        if not _tuple(self.signature)or type(self.clauses)is not tuple or any(not isinstance(c,Clause)for c in self.clauses):raise ValueError("actual finite relation definition")
        for c in self.clauses:
            if tuple(c.types[v]for v in c.head)!=self.signature:raise ValueError("actual typed ordered clause head")
    def wire(self):return _vec(self.signature)+u(len(self.clauses))+b"".join(c.wire()for c in self.clauses)
    @classmethod
    def read(cls,R):return cls(_readvec(R),tuple(Clause.read(R)for _ in range(R.uint())))

@dataclass(frozen=True)
class Program:
    spec:Spec # actual primitive route schema external to contextual wire
    operations:tuple
    def __post_init__(self):
        if not isinstance(self.spec,Spec)or type(self.operations)is not tuple or any(not isinstance(o,Operation)for o in self.operations):raise ValueError("actual typed relational operation bank")
        for i,o in enumerate(self.operations):
            for c in o.clauses:
                for f in c.body:
                    S=self.spec.ports[index(f.ref,len(self.spec.ports))]if not f.kind else self.operations[index(f.ref,i)].signature
                    if tuple(c.types[j]for j in f.args)!=S:raise ValueError("actual typed call signature")
    def wire(self):return b"WRL1"+u(len(self.operations))+b"".join(o.wire()for o in self.operations)
    @classmethod
    def read(cls,w,S):
        R=Reader(w)
        if R.raw(4)!=b"WRL1":raise ValueError("actual WRL1 relation bank")
        P=cls(S,tuple(Operation.read(R)for _ in range(R.uint())));finish(R,P.wire());return P
    def rows(self,op,G,bindings,A,joint=None,*,mode="auto"):
        """Exact complete streamed weighted output rows on the
        deterministic actual graph. Same positive WRL law; no
        moment oracle calls (every inserted occurrence deterministic).
        Optional indexed candidate join is selected from actual bound
        postings. Resource refusal after emitted rows propagates.
        """
        if not isinstance(G,Graph)or not G.valid or G.S!=self.spec or A.L is not G.L or mode not in("auto","direct"):raise ValueError("actual deterministic relation query")
        S=self.operations[index(op,len(self.operations))].signature
        if isinstance(bindings,dict):B=dict(bindings)
        else:
            X=tuple(bindings);B=dict(X)
            if len(X)!=len(B):raise ValueError("actual unique output port binding")
        for i,v in B.items():
            if not G.value(v)or S[index(i,len(S))]!=v.sort:raise ValueError("actual typed relation argument")
        if any(v not in G.values for v in B.values()):return
        L=G.L
        def mul(a,b):
            L.charge()
            cap=L.bits
            if cap is not None and a and b and a.bit_length()+b.bit_length()-1>cap:raise Refused("actual relation integer product cap")
            z=a*b
            if cap is not None and z.bit_length()>cap:raise Refused("actual relation integer count cap")
            return z
        def operation(k,B0):
            O=self.operations[k]
            for c in O.clauses:
                D={};ok=True
                for p,v in B0.items():
                    j=c.head[p]
                    if j in D and D[j]!=v:ok=False;break
                    D[j]=v
                if not ok:continue
                J=tuple(range(len(c.body)))
                def descend(J,D,w):
                    H=Arena(L)
                    try:
                        H.add(3+len(J)+2*len(D));L.charge()
                        if not J:
                            # Every local variable occurs in body or
                            # head. Unbound isolated head variables
                            # draw from actual typed value domain.
                            U=tuple(i for i in range(len(c.types))if i not in D)
                            for V in product(*(G.domains.get(c.types[i],())for i in U)):
                                L.charge(1+len(U));Q=dict(D);Q.update(zip(U,V));yield tuple(Q[i]for i in c.head),w
                            return
                        def args(i):
                            f=c.body[i];return {p:D[v]for p,v in enumerate(f.args)if v in D}
                        def quote(i):
                            f=c.body[i]
                            return len(G.candidates(f.ref,args(i),mode))if not f.kind else sum(len(R)for R in G.rows)
                        # Native smallest actual primitive candidate
                        # list, derived calls conservatively ordered by
                        # actual graph extent. No semantic pruning.
                        i=min(J,key=lambda i:(quote(i),i));f=c.body[i];B=args(i);Q=tuple(j for j in J if j!=i)
                        if not f.kind:R=G.matches(f.ref,B,f.alias,mode)
                        else:R=operation(f.ref,B)
                        try:
                            for X,n in R:
                                L.charge(1+len(X));E=dict(D);ok=True
                                for j,v in zip(f.args,X):
                                    if j in E and E[j]!=v:ok=False;break
                                    E[j]=v
                                if ok:yield from descend(Q,E,mul(w,n))
                        finally:R.close()
                    finally:H.close()
                yield from descend(J,D,c.weight)
        try:
            for X,n in operation(op,B):yield X,A.number(n)
        except RecursionError as e:raise Refused("actual finite deterministic relation join stack")from e

class Graph:
    """Actual deterministic primitive relation count bag. Optional
    postings are admitted incrementally, exact direct route if shed.
    """
    def __init__(self,S,L,*,owner_certified=False,indexed=True):
        if not isinstance(S,Spec)or owner_certified is not True or type(indexed)is not bool:raise ValueError("actual deterministic typed graph owner")
        self.S=S;self.L=L;self.H=Arena(L);self.I=Arena(L);self.rows=[{}for _ in S.ports];self.postings={};self.values=set();self.domains=defaultdict(list);self.occurrences=0;self.indexed=indexed;self.valid=True
        self.H.add(len(self.rows))
    @staticmethod
    def value(v):
        return type(getattr(v,"sort",None))is int and v.sort>=0 and type(getattr(v,"key",None))is bytes
    def close(self):
        self.valid=False;self.rows=[];self.postings.clear();self.values.clear();self.domains.clear();self.H.close();self.I.close()
    def shed(self):self.postings.clear();self.I.close();self.indexed=False
    def add(self,r,X,copies=1):
        S=self.S.ports[index(r,len(self.S.ports))]
        if not self.valid or type(X)is not tuple or len(X)!=len(S)or any(not self.value(v)or v.sort!=t for v,t in zip(X,S))or not _nat(copies)or not copies:raise ValueError("actual deterministic ordered occurrence")
        L=self.L;R=self.rows[r];old=R.get(X,0);n=old+copies
        if L.bits is not None and n.bit_length()>L.bits:raise Refused("actual primitive integer count cap")
        try:
            L.charge(1+len(X))
            if not old:
                self.H.add(2+len(X))
                for v in X:
                    if v not in self.values:self.H.add(3+len(v.key));self.values.add(v);self.domains[v.sort].append(v)
            R[X]=n;self.occurrences+=copies
            if self.indexed and not old:
                try:
                    for p,v in enumerate(X):
                        k=r,p,v
                        if k not in self.postings:self.I.add(3);self.postings[k]=[]
                        self.I.add(1);self.postings[k].append(X)
                except Refused:self.shed()
        except BaseException:self.valid=False;raise
    def candidates(self,r,B,mode="auto"):
        R=self.rows[r]
        if self.indexed and mode!="direct":
            for p,v in B.items():
                Q=self.postings.get((r,p,v),())
                if len(Q)<len(R):R=Q
        return R
    def matches(self,r,B,alias,mode="auto"):
        R=self.rows[r]
        for X in self.candidates(r,B,mode):
            self.L.charge(1+len(B))
            if any(X[p]!=v for p,v in B.items())or alias is not None and _canon(X)!=alias:continue
            yield X,R[X]

