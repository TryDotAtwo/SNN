"""Portable positive relational operation DAG over event-owned moments.

Physical reusable definitions: typed finite bag union of existential
conjunctive calls, ordered arbitrary-arity output ports (including
aliases), strictly earlier definitions, primitive route full alias
tests. No learned source occurrence ID is serialized.

IMPORTANT: a derived relation is NOT replaced by its expected scalar
table before another derivation. Exact reference evaluation inlines
actual calls with fresh local variables, unifies passed argument aliases,
and contracts primitive owner requirements at the final query. This
preserves same-event dependence under arbitrarily repeated definitions.
Finite expansion is a general resource-guarded fallback, not a universal
efficient bound for arbitrary DAGs. Actual shared provenance/cumulant
materializations can be selected by the caller under the same semantics.
"""
from dataclasses import dataclass
from causal_native_package import Reader,u,finish,index
from persistent_incidence_memory import Spec
from rooted_pattern_contract import Edge,Pattern
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from event_owned_relation_moments import rows as positive_rows,monomials as primitive_monomials
from event_cumulant_relations import cumulant_rows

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
    def patterns(self,op,L):
        """Stream every complete primitive Pattern plus actual product
        of clause weights. Distinct expanded proof choices remain
        separate physical bag mass, even when same alpha pattern.
        """
        o=self.operations[index(op,len(self.operations))];n=len(o.signature);H=Arena(L)
        def find(D,i):
            while D[i]!=i:i=D[i]
            return i
        def union(D,a,b):
            a,b=find(D,a),find(D,b)
            if a!=b:D[max(a,b)]=min(a,b)
        def emit(T,D,E):
            V={};M=[]
            for i in range(len(T)):
                j=find(D,i);M.append(V.setdefault(j,len(V)))
            P=Pattern(tuple(T[j]for j in V),tuple(Edge(e.route,tuple(sorted(set((j,M[v])for j,v in e.links))),e.alias)for e in E),tuple(M[i]for i in range(n)))
            self.spec.check_pattern(P);return P
        def descend(T,D,E,Q,q):
            # Each retained recursive prefix is actual named scratch;
            # physical Python allocation bounded separately by owner AS.
            A=Arena(L)
            try:
                A.add(3+2*len(T)+sum(3+len(e.links)for e in E)+sum(3+len(c.args)for c in Q));L.charge()
                if not Q:yield emit(T,D,E),q;return
                f,*tail=Q;tail=tuple(tail)
                if not f.kind:
                    X=Edge(f.ref,tuple(enumerate(f.args)),f.alias)
                    yield from descend(T,D,E+(X,),tail,q);return
                for c in self.operations[f.ref].clauses:
                    L.charge(1+len(c.types)+len(c.body))
                    b=len(T);R=tuple(range(b,b+len(c.types)));U=list(D)+list(R);V=T+c.types
                    for a,h in zip(f.args,c.head):
                        j=R[h]
                        if V[a]!=V[j]:raise ValueError("actual typed formal argument alias")
                        union(U,a,j)
                    if L.bits is not None and q.bit_length()+c.weight.bit_length()-1>L.bits:raise Refused("actual relational clause ticket temporary limbs")
                    w=q*c.weight
                    if L.bits is not None and w.bit_length()>L.bits:raise Refused("actual relational clause ticket limbs")
                    yield from descend(V,tuple(U),E,tuple(g.remap(R)for g in c.body)+tail,w)
            finally:A.close()
        try:
            H.add(2*n+1)
            yield from descend(o.signature,tuple(range(n)),(),(Call(1,op,tuple(range(n))),),1)
        except RecursionError as e:raise Refused("actual relation expression expansion stack")from e
        finally:H.close()
    def _bound_patterns(self,op,G,bindings,A):
        """Bind actual ordered output port positions before primitive
        expansion. Repeated outputs are genuine formal aliases."""
        if G.S!=self.spec or A.L is not G.L:raise ValueError("actual weighted prior operation law")
        S=self.operations[index(op,len(self.operations))].signature
        if isinstance(bindings,dict):D=dict(bindings)
        else:
            X=tuple(bindings);D=dict(X)
            if len(D)!=len(X):raise ValueError("actual output port bindings")
        from event_owned_relation_moments import Value
        for i,v in D.items():
            if not isinstance(v,Value)or S[index(i,len(S))]!=v.sort:raise ValueError("actual typed argument binding")
        Q=self.patterns(op,G.L)
        try:
            for P,q in Q:
                B={};ok=True
                for i,v in D.items():
                    j=P.roots[i]
                    if j in B and B[j]!=v:ok=False;break
                    B[j]=v
                if ok:yield P,B,q
        finally:Q.close()
    def monomials(self,op,G,bindings,A):
        """Complete symbolic same-owner dependency tuples, no current
        probability prune, for actual linked moment tape."""
        Q=self._bound_patterns(op,G,bindings,A)
        try:
            for P,B,q in Q:
                R=primitive_monomials(G,P,B,A)
                try:
                    w=A.number(q)
                    for X,c,D in R:yield X,A.mul(w,c),D
                finally:R.close()
        finally:Q.close()
    def rows(self,op,G,bindings,A,joint,*,mode="auto"):
        """Bindings map actual OUTPUT PORT NUMBER to actual typed Value.
        Output is streamed duplicate-ADD weighted root tuples. Actual
        owner-component auto or direct reference; optional cumulant
        route uses its own admission and same-law positive fallback.
        """
        if mode not in("auto","direct","cumulant"):raise ValueError("actual weighted relation route")
        Q=self._bound_patterns(op,G,bindings,A)
        try:
            for P,B,q in Q:
                R=positive_rows(G,P,B,A,joint,mode=mode)if mode!="cumulant"else cumulant_rows(G,P,B,A,joint,mode="auto")
                try:
                    w=A.number(q)
                    for X,a in R:yield X,A.mul(w,a)
                finally:R.close()
        finally:Q.close()

