"""Portable learned causal relational key operation.

Actual ContextGraph Schema/GraphSet, arbitrary ordered hyperedge arity,
alias-aware multilinear incidence contractions, finite scalar arithmetic,
compositional pure shared operation DAG. No source color IDs or raw
example keys serialized. Same decoded law on every actual prior View.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from context_key_graph import Schema,GraphSet
from linear_key_operation import _pack,_bytes

def _uint(x):
    if type(x)is not int or x<0:raise ValueError("actual nonnegative integer")
    return x

def _alias(A):
    D={};return tuple(D.setdefault(v,len(D))for v in A)

@dataclass(frozen=True)
class Step:
    tag:int
    args:tuple
    @property
    def refs(self):
        t,a=self.tag,self.args
        if t in (0,1,6):return ()
        if t==2:return (a[0],)
        if t==3:return tuple(r for r,c in a[1])
        if t==4:return a
        if t==5:return tuple(r for p,r in a[3])
        raise ValueError("actual context operation tag")
    def check(self,S,q,i):
        t,a=self.tag,self.args
        if type(t)is not int or type(a)is not tuple or any(type(r)is not int or not 0<=r<i for r in self.refs):raise ValueError("actual context operation dependencies")
        if t==0:
            if len(a)!=1 or _uint(a[0])>=q:raise ValueError("actual scalar literal")
        elif t==1:
            if len(a)!=1:_bad()
            _uint(a[0])
        elif t==2:
            if len(a)!=2 or _uint(a[1])>=q:_bad()
        elif t==3:
            b,C=a
            if _uint(b)>=q or type(C)is not tuple or tuple(sorted(set(r for r,c in C)))!=tuple(r for r,c in C)or any(type(c)is not int or not 0<c<q for r,c in C):_bad()
        elif t==4:
            if len(a)<2 or tuple(sorted(a))!=a:_bad()
        elif t==5:
            route,p,A,C=a;R=S.routes[index(route,len(S.routes))];n=len(R.ports)
            index(p,n)
            if A is not None and(type(A)is not tuple or len(A)!=n or any(type(v)is not int or v<0 for v in A)or _alias(A)!=A):_bad()
            if type(C)is not tuple or tuple(sorted(C))!=C:_bad()
            for j,r in C:index(j,n)
        elif t==6:
            if len(a)!=1:_bad()
            if a[0] is not None and S.bank.ops[index(a[0],len(S.bank.ops))].arity!=1:_bad()
        else:_bad()
    def wire(self,S):
        t,a=self.tag,self.args;w=bytes((t,))
        if t in (0,1):return w+u(a[0])
        if t==2:return w+u(a[0])+u(a[1])
        if t==3:
            b,C=a;return w+u(b)+u(len(C))+b"".join(u(r)+u(c)for r,c in C)
        if t==4:return w+u(len(a))+b"".join(map(u,a))
        if t==5:
            j,p,A,C=a
            return w+u(j)+u(p)+(b"\0"if A is None else b"\1"+b"".join(map(u,A)))+u(len(C))+b"".join(u(k)+u(r)for k,r in C)
        if t==6:return w+u(0 if a[0] is None else a[0]+1)
        _bad()
    @classmethod
    def read(cls,R,S):
        t=R.raw(1)[0]
        if t in (0,1):return cls(t,(R.uint(),))
        if t==2:return cls(t,(R.uint(),R.uint()))
        if t==3:return cls(t,(R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint()))))
        if t==4:return cls(t,tuple(R.uint()for _ in range(R.uint())))
        if t==5:
            j,p,k=R.uint(),R.uint(),R.raw(1)[0]
            if k not in (0,1):_bad()
            n=len(S.routes[index(j,len(S.routes))].ports);A=tuple(R.uint()for _ in range(n))if k else None
            return cls(t,(j,p,A,tuple((R.uint(),R.uint())for _ in range(R.uint()))))
        if t==6:
            x=R.uint();return cls(t,(x-1 if x else None,))
        _bad()
    def remap(self,J):
        t,a=self.tag,self.args
        if t in (0,1,6):return self
        if t==2:return Step(t,(J[a[0]],a[1]))
        if t==3:return Step(t,(a[0],tuple((J[r],c)for r,c in a[1])))
        if t==4:return Step(t,tuple(J[r]for r in a))
        if t==5:
            j,p,A,C=a;return Step(t,(j,p,A,tuple((k,J[r])for k,r in C)))
        _bad()

def _bad():raise ValueError("actual contextual algebra operation")

@dataclass(frozen=True)
class Program:
    schema:Schema
    modulus:int
    steps:tuple
    outputs:tuple
    def __post_init__(self):
        if not isinstance(self.schema,Schema)or type(self.modulus)is not int or self.modulus<2 or type(self.steps)is not tuple or type(self.outputs)is not tuple:
            raise ValueError("actual complete contextual key program")
        for i,s in enumerate(self.steps):
            if not isinstance(s,Step):_bad()
            s.check(self.schema,self.modulus,i)
        if any(type(r)is not int or not 0<=r<len(self.steps)for r in self.outputs):_bad()
    def wire(self):
        return b"CKP1"+blob(self.schema.wire())+u(self.modulus)+u(len(self.steps))+b"".join(s.wire(self.schema)for s in self.steps)+u(len(self.outputs))+b"".join(map(u,self.outputs))
    @classmethod
    def read(cls,w,G,bank):
        R=Code(w)
        if R.raw(4)!=b"CKP1":raise ValueError("actual contextual key program wire")
        S=Schema.read(R.blob(),G,bank);q=R.uint();A=tuple(Step.read(R,S)for _ in range(R.uint()));O=tuple(R.uint()for _ in range(R.uint()))
        P=cls(S,q,A,O);finish(R,P.wire());return P
    def matches(self,G):
        S=G.schema
        return G.sealed and S.wire()==self.schema.wire()and S.G.wire()==self.schema.G.wire()and S.bank.wire()==self.schema.bank.wire()
    def evaluate(self,G,nodes=None):return Evaluation(self,G,nodes)

class Builder:
    def __init__(self,S,modulus,L=None):
        if not isinstance(S,Schema)or type(modulus)is not int or modulus<2:_bad()
        self.S=S;self.q=modulus;self.L=L;self.A=[];self.I={}
    def emit(self,t,a):
        s=Step(t,tuple(a));s.check(self.S,self.q,len(self.A))
        j=self.I.get(s)
        if j is None:
            if self.L is not None:self.L.charge(1+len(s.refs))
            j=len(self.A);self.I[s]=j;self.A.append(s)
        return j
    def constant(self,v):return self.emit(0,(v%self.q,))
    def namespace(self,n):return self.emit(1,(n,))
    def equal(self,r,v):
        index(r,len(self.A))
        if type(v)is not int or not 0<=v<self.q:_bad()
        x=self.A[r]
        return self.constant(int(x.args[0]==v))if x.tag==0 else self.emit(2,(r,v))
    def affine(self,pairs=(),bias=0):
        q=self.q;D=Counter()
        if type(bias)is not int:_bad()
        for r,c in pairs:
            s=self.A[index(r,len(self.A))]
            if type(c)is not int:_bad()
            if s.tag==0:bias+=c*s.args[0]
            else:D[r]+=c
        b=bias%q;C=tuple((r,c%q)for r,c in sorted(D.items())if c%q)
        if not C:return self.constant(b)
        if not b and len(C)==1 and C[0][1]==1:return C[0][0]
        return self.emit(3,(b,C))
    def product(self,refs):
        A=[];v=1
        for r in refs:
            s=self.A[index(r,len(self.A))]
            if s.tag==0:v=v*s.args[0]%self.q
            else:A.append(r)
        if not v:return self.constant(0)
        if not A:return self.constant(v)
        if self.q==2:A=sorted(set(A))
        else:A=sorted(A)
        r=A[0]if len(A)==1 else self.emit(4,tuple(A))
        return r if v==1 else self.affine(((r,v),))
    def contract(self,route,out_port,inputs=(),alias=None):
        inputs=tuple(inputs);C=[];v=1
        for j,r in inputs:
            s=self.A[index(r,len(self.A))]
            if s.tag==0:v=v*s.args[0]%self.q
            else:C.append((j,r))
        # Validate all raw ports before constant simplification.
        R=self.S.routes[index(route,len(self.S.routes))]
        index(out_port,len(R.ports))
        C0=tuple(sorted(C));A=None if alias is None else tuple(alias)
        for j,r in inputs:index(j,len(R.ports))
        if A is not None and(len(A)!=len(R.ports)or _alias(A)!=A):_bad()
        if not v:return self.constant(0)
        r=self.emit(5,(route,out_port,A,C0))
        return r if v==1 else self.affine(((r,v),))
    def raw(self,op=None):return self.emit(6,(op,))
    def finish(self,outputs):
        O=tuple(outputs);seen=set();Q=list(O)
        while Q:
            r=Q.pop();index(r,len(self.A))
            if r in seen:continue
            seen.add(r);Q.extend(self.A[r].refs)
        J={r:i for i,r in enumerate(sorted(seen))}
        return Program(self.S,self.q,tuple(self.A[r].remap(J)for r in sorted(seen)),tuple(J[r]for r in O))

class Evaluation:
    """Exact direct full or demand-sparse evaluation. Sparse demand is
    structural (not target/answer dependent) and only follows actual
    incidence edges. All expression values are finite residues.
    Retained-vector accounting includes live rows and demand sets; Python
    allocation and total-time cap remain caller's responsibility.
    """
    def __init__(self,P,G,nodes=None):
        if not P.matches(G):raise ValueError("actual decoded same contextual graph schema")
        self.P=P;self.G=G;L=G.L;self.L=L;self.A=Arena(L);self.rows={};self.closed=False
        q=P.modulus
        if L.bits is not None and max(2*q.bit_length()+1,q.bit_length()+9 if any(s.tag==6 for s in P.steps)else 0)>L.bits:raise Refused("actual contextual scalar limb cap")
        n=len(G.node_types);D=tuple(range(n))if nodes is None else tuple(sorted(set(nodes)))
        if any(type(i)is not int or not 0<=i<n for i in D):_bad()
        self.D=frozenset(D);self.sparse=False
        self.receipt={}
        try:
            self.A.add(len(D)+len(P.steps))
            need=self._choose(D,n)
            if need is not None:self.sparse=True
            self._forward(need,n)
        except BaseException:self.close();raise
    def _matching(self,s,v):
        j,p,A,C=s.args;G=self.G;L=self.L
        for e,h in G.incidence[v]:
            L.charge();x=G.edges[e]
            if h==p and x.route==j and(A is None or A==x.alias):yield x
    def _choose(self,D,n):
        P=self.P;G=self.G;L=self.L
        if len(D)==n:return None
        M=len(P.steps);Q=[0]*M
        route_count=Counter(e.route for e in G.edges);maxdeg=max(map(len,G.incidence),default=0)
        L.charge(n+len(G.edges)+M)
        for r in P.outputs:Q[r]=len(D)
        full=sparse=0
        for i in range(M-1,-1,-1):
            s=P.steps[i];a=Q[i];k=len(s.refs)
            if s.tag==5:
                e=route_count[s.args[0]]
                full+=n+len(G.edges)+e*k
                sparse+=a*(2+maxdeg*(2+2*k))
                u=min(n,a*maxdeg)
            else:
                full+=n*(1+k);sparse+=a*(2+2*k);u=a
            for r in s.refs:Q[r]=min(n,Q[r]+u)
        full_cells=n*M;sparse_cells=sum(Q)
        # This is a robust named-operation/cap offer, not a time prediction.
        if sparse>=full and not(full_cells>L.cells-L.live and sparse_cells<=L.cells-L.live):return None
        H=Arena(L);X=[set()for _ in P.steps]
        def add(r,v):
            if v not in X[r]:H.add(1);X[r].add(v)
        try:
            for r in P.outputs:
                for v in D:add(r,v)
            for i in range(M-1,-1,-1):
                s=P.steps[i]
                for v in X[i]:
                    L.charge()
                    if s.tag==5:
                        for e in self._matching(s,v):
                            for j,r in s.args[3]:L.charge();add(r,e.nodes[j])
                    else:
                        for r in s.refs:L.charge();add(r,v)
            self.A.n+=H.n;H.n=0
            self.receipt["demand_cells"]=sum(map(len,X));return X
        except Refused:
            # Optional structural indexing can refuse; exact dense route
            # remains admissible only if actual remaining resource fits.
            return None
        finally:H.close()
    def _forward(self,need,n):
        P=self.P;G=self.G;L=self.L;q=P.modulus;C=Counter(r for s in P.steps for r in s.refs)
        C.update(P.outputs);V=self.rows;held={};raw=None
        A=self.A
        def get(r,v):return V[r][v]
        for i,s in enumerate(P.steps):
            t,a=s.tag,s.args;NN=range(n)if need is None else need[i]
            m=len(NN);cost=m if need is None else 2*m
            A.add(cost);held[i]=cost;out=[0]*n if need is None else {}
            if t==5:
                j,p,B,CC=a
                if need is None:
                    for e in G.edges:
                        L.charge()
                        if e.route!=j or(B is not None and e.alias!=B):continue
                        z=1
                        for k,r in CC:L.charge();z=z*get(r,e.nodes[k])%q
                        v=e.nodes[p];out[v]=(out[v]+z)%q
                else:
                    for v in NN:
                        z=0
                        for e in self._matching(s,v):
                            w=1
                            for k,r in CC:L.charge();w=w*get(r,e.nodes[k])%q
                            z=(z+w)%q
                        out[v]=z
                L.charge(m)
            else:
                if t==6 and raw is None:
                    A.add(n);raw=[None]*n
                    for ctx in G.contexts:
                        for (ns,w),v in ctx.nodes.items():L.charge();raw[v]=w
                for v in NN:
                    L.charge(1+len(s.refs))
                    if t==0:z=a[0]
                    elif t==1:z=int(G.node_types[v]==a[0])
                    elif t==2:z=int(get(a[0],v)==a[1])
                    elif t==3:
                        z=a[0]
                        for r,c in a[1]:z=(z+c*get(r,v))%q
                    elif t==4:
                        z=1
                        for r in a:z=z*get(r,v)%q
                    elif t==6:
                        w=raw[v]
                        if w is None:raise AssertionError("actual graph node raw provenance")
                        if a[0] is not None:w=P.schema.bank.apply(a[0],(w,),L)
                        z=0
                        for b in reversed(w):L.charge();z=(256*z+b)%q
                    else:_bad()
                    out[v]=z
            V[i]=out
            if need is not None:
                A.drop(len(need[i]));need[i].clear()
            for r in s.refs:
                C[r]-=1
                if not C[r]:del V[r];A.drop(held.pop(r))
            if not C[i]:del V[i];A.drop(held.pop(i))
        if raw is not None:A.drop(n)
        self.receipt.update(route="demand"if need is not None else "direct",nodes=len(self.D),outputs=len(P.outputs))
    def values(self,v,outputs=None):
        if self.closed or v not in self.D:raise ValueError("actual evaluated contextual key node")
        I=range(len(self.P.outputs))if outputs is None else tuple(outputs)
        self.L.charge(len(I));return tuple(self.rows[self.P.outputs[index(i,len(self.P.outputs))]][v]for i in I)
    def key(self,v,outputs=None):
        z=self.values(v,outputs);n=_bytes(len(z),self.P.modulus);self.L.take(n)
        try:return _pack(z,self.P.modulus)
        finally:self.L.release(n)
    def close(self):
        if not self.closed:self.closed=True;self.rows.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

