"""Exact guarded factorization of a completely compiled dynamic demand DAG.

Local complete transcripts from pure Read/Call compiler become trace
selector variables; 0=not demanded. Parameter reads and child responses
are small local constraints, activation iff a root or any actual selected
parent trace calls child (OR chain with unique auxiliaries). For every
parameter assignment, ONE compatible selected active trace graph, all
other nodes OFF. Thus no latent multiplicity; max-product or sum-product
with actual code factors legitimate. Scope requires complete actual trace
cover over declared finite domain; never infer this from partial cache.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from dynamic_edit_compiler import Read,Call,ABSENT

@dataclass(frozen=True)
class Trace:
    requests:tuple
    value:object

@dataclass(frozen=True)
class Factor:
    scope:tuple
    fn:object
    def value(self,A):return self.fn(*(A[k]for k in self.scope))

def trie_traces(L):
    D={}
    for n,T in L.tries.items():
        Q=[(T,())];R=[]
        while Q:
            t,p=Q.pop()
            if t.kind==2:R.append(Trace(p,t.value))
            elif t.kind==1:
                for v,z in t.child.items():Q.append((z,p+((t.req,v),)))
        D[n]=tuple(R)
    return D

class Graph:
    def __init__(self,traces,roots,base,domains,rank,weight,complete=False):
        if not complete:raise ValueError('exact trace cover over declared domain must be certified by caller')
        self.T={n:tuple(dict.fromkeys(R))for n,R in traces.items()};self.roots=tuple(roots);self.base=dict(base);self.parameters={k:tuple(dict.fromkeys(v))for k,v in domains.items()}
        if any(not v for v in self.parameters.values())or any(n not in self.T or not self.T[n]for n in self.roots):raise ValueError('finite parameter/root domain')
        self.dom={('p',k):v for k,v in self.parameters.items()};self.factors=[];self.read={};self.call={};parents=defaultdict(list)
        # Every selector 0=off; trace indices1.., actual immutable equality.
        for n,R in self.T.items():
            self.dom['t',n]=tuple(range(len(R)+1));A=[{}];B=[{}]
            for t in R:
                x={};y={}
                for q,v in t.requests:
                    if isinstance(q,Read):
                        if q.cell in x and x[q.cell]!=v:raise ValueError('immutable read')
                        x[q.cell]=v
                    elif isinstance(q,Call):
                        if q.node not in self.T or rank(q.node)>=rank(n):raise ValueError('actual acyclic child domain')
                        if q.node in y and y[q.node]!=v:raise ValueError('pure child response')
                        y[q.node]=v
                    else:raise ValueError('semantic request')
                A.append(x);B.append(y)
            self.read[n]=tuple(A);self.call[n]=tuple(B)
            for b in dict.fromkeys(k for D in B for k in D):parents[b].append(n)
        # Exact local response constraints.
        for n in self.T:
            A=self.read[n];B=self.call[n];t=('t',n)
            for k in dict.fromkeys(k for D in A for k in D):
                if k in self.parameters:
                    self.factors.append(Factor((t,('p',k)),lambda z,x,A=A,k=k:int(k not in A[z]or A[z][k]==x)))
                else:
                    x=self.base.get(k,ABSENT);self.factors.append(Factor((t,),lambda z,A=A,k=k,x=x:int(k not in A[z]or A[z][k]==x)))
            for c in dict.fromkeys(k for D in B for k in D):
                O=self.T[c];self.factors.append(Factor((t,('t',c)),lambda z,y,B=B,c=c,O=O:int(c not in B[z]or y>0 and O[y-1].value==B[z][c])))
        # Activation least reachable demand in acyclic graph, exact OR
        # circuit (unique auxiliary values) rather than high-arity factor.
        R=set(self.roots)
        for n in self.T:
            t=('t',n)
            if n in R:self.factors.append(Factor((t,),lambda z:int(z>0)));continue
            P=parents[n]
            if not P:self.factors.append(Factor((t,),lambda z:int(z==0)));continue
            prev=('a',n,0);self.dom[prev]=(0,)
            for j,p in enumerate(P,1):
                nxt=('a',n,j);self.dom[nxt]=(0,1);C=self.call[p]
                self.factors.append(Factor((prev,('t',p),nxt),lambda a,z,b,C=C,n=n:int(bool(b)==(bool(a)or n in C[z]))));prev=nxt
            self.factors.append(Factor((t,prev),lambda z,a:int(bool(z)==bool(a))))
        # Actual root objective factors; repeated root use intentionally
        # charged by actual supplied objective. Off root never feasible.
        for n in self.roots:
            O=self.T[n];self.factors.append(Factor((('t',n),),lambda z,O=O,n=n:F(weight(n,O[z-1].value))if z else F(0)))
    def value(self,A):
        if any(k not in A or A[k]not in V for k,V in self.dom.items()):raise ValueError('actual finite assignment')
        p=F(1)
        for f in self.factors:
            x=F(f.value(A))
            if x<0:raise ValueError('nonnegative factor')
            p*=x
            if not p:break
        return p
    def scopes(self):return tuple(f.scope for f in self.factors)

