"""Symbolic unnormalized joint table and portable represented state.
Pointwise semantics over one global parameter assignment. Factorized
mode valid only after exact uniform independent-partition certificate."""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from math import prod
from latent_symbolic_decision import Arena
from latent_capture_factor import Factor
from stack_condition_core import uv,pq,Decode,Refused
@dataclass(frozen=True)
class Table:
    scope:tuple
    rows:tuple # actual value tuple -> decision function ID, positive support union
    def __post_init__(self):
        s=tuple(self.scope);R=tuple(sorted((tuple(x),i)for x,i in self.rows))
        if tuple(sorted(set(s)))!=s or any(type(v)!=int or v<1 for v in s)or len({x for x,i in R})!=len(R)or any(len(x)!=len(s)or any(type(v)!=int or v<0 for v in x)or type(i)!=int or i<0 for x,i in R):raise ValueError("symbolic table")
        object.__setattr__(self,'scope',s);object.__setattr__(self,'rows',R)
    @classmethod
    def make(cls,A,scope,D):return cls(tuple(scope),tuple((x,i)for x,i in D.items()if i!=A.zero))
    def check(self,A):
        if any(i>=len(A.N)or i==A.zero for x,i in self.rows):raise ValueError("symbolic support root")
    def total(self,A):return A.sum(i for x,i in self.rows)
    def numeric(self,A,d,cache):
        return Factor(self.scope,tuple((x,A.eval(i,d,cache))for x,i in self.rows))
    def marginal(self,A,keep):
        ix=tuple(i for i,v in enumerate(self.scope)if v in keep);R={}
        for x,j in self.rows:
            k=tuple(x[i]for i in ix);R[k]=A.add(R.get(k,A.zero),j)
        return Table.make(A,tuple(self.scope[i]for i in ix),R)
    def divide(self,A,Z):
        return Table.make(A,self.scope,{x:A.div(j,Z)for x,j in self.rows})
    def care(self,A,Z):
        return Table.make(A,self.scope,{x:A.care_fill(j,Z)for x,j in self.rows})
class Rep:
    """mode0 unnormalized original joint; mode1 exact independent
    unnormalized marginals (divide once at evaluation); mode2
    normalized component functions (mode3 arbitrary on zero-event
    assignments); positive event mass Z separate.
    State-only checkpoint, not proof relative to an arbitrary old CP."""
    def __init__(self,A,mode,Z,tables,verify=True):
        self.A=A;self.mode=mode;self.Z=Z;self.T=tuple(tables)
        if mode not in(0,1,2,3)or type(Z)!=int or not 0<=Z<len(A.N)or mode==0 and len(self.T)!=1:raise ValueError("representation")
        S=set()
        for f in self.T:
            f.check(A)
            if S&set(f.scope):raise ValueError("disjoint component scope")
            S.update(f.scope)
        if verify:
            target=Z if mode in(0,1)else A.div(Z,Z)
            if any((A.mul(f.total(A),target)if mode==3 else f.total(A))!=target for f in self.T):raise ValueError("symbolic component mass")
        self.scope=tuple(sorted(S))
    def wire(self):
        roots=[self.Z]+[i for f in self.T for x,i in f.rows];b,at,n=self.A.arena_wire(roots);w=bytearray(b'LSY1'+bytes([self.mode])+b+uv(at[self.Z])+uv(len(self.T)))
        for f in self.T:
            w+=uv(len(f.scope))+b''.join(map(uv,f.scope))+uv(len(f.rows))
            for x,i in f.rows:w+=b''.join(map(uv,x))+uv(at[i])
        return bytes(w)
    @classmethod
    def load(cls,w,max_nodes=None,max_apply=None):
        if w[:4]!=b'LSY1':raise ValueError("symbolic wire")
        D=Decode(w,4);mode=D.byte();S=tuple(D.count()for _ in range(D.count()));A=Arena(S,max_nodes,max_apply)
        N=D.count()
        if N<2:raise ValueError("mandatory constants")
        for i in range(N):
            t=D.byte()
            if t==0:j=A.const(D.q())
            elif t==1:
                g=D.u()
                if g>=len(S):raise ValueError("group")
                C=tuple(D.u()for _ in range(S[g]))
                if any(x>=i for x in C):raise ValueError("child-first")
                j=A.node(g,C)
            else:raise ValueError("node tag")
            if i!=j or i<2 and (A.N[i][0]!=len(S)or A.N[i][1]!=i):raise ValueError("canonical node table")
        Z=D.u();T=[]
        for _ in range(D.count()):
            s=tuple(D.u()for _ in range(D.count()));R=[]
            for _ in range(D.count()):
                x=tuple(D.u()for _ in s);j=D.u()
                if j>=N:raise ValueError("root")
                R.append((x,j))
            T.append(Table(s,R))
        if Z>=N:raise ValueError("event root")
        M=cls(A,mode,Z,T)
        if D.i!=len(w)or M.wire()!=w:raise ValueError("canonical representation")
        return M
    def numeric(self,d):
        A=self.A;C={};Z=A.eval(self.Z,d,C)
        if not Z:return Z,() # absent event: no conditional distribution
        V=tuple(f.numeric(A,d,C)for f in self.T)
        if self.mode in(0,1):V=tuple(f.scale(1/Z)for f in V)
        if any(sum(p for x,p in f.rows)!=1 for f in V):raise RuntimeError("proper represented state")
        return Z,V
    def report(self):
        w,at,n=self.A.arena_wire([self.Z]+[i for f in self.T for x,i in f.rows])
        return dict(mode=self.mode,wire_bytes=len(self.wire()),row_records=sum(len(f.rows)for f in self.T),reachable_nodes=n,arena_payload_bytes=len(w))
