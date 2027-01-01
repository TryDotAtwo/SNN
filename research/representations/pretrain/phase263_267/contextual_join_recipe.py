"""Portable context-dependent typed join keys on actual prior View.

Shared decoded graph program once per source context, arbitrary number
of donor roles, exact private raw witness retention. No source color ID
used in execution. Coupled recipe uses ordinary exact weighted/count
join, detached mode independently draws the actual coupled role marginals.
Owner normalizes over actual witness count and retains proper old reserve.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from contextlib import contextmanager
from itertools import product
from causal_native_package import u,blob,Reader as Code,finish,index
from causal_join_emitter import Recipe,Render,refcode,refread,ref_validate,add,mul
from dynamic_clause_memory import Ref
from context_key_graph import GraphSet
from context_key_program import Program
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

@dataclass(frozen=True)
class Keys:
    """The actual equality gauge is PACKED BYTE equality, not tuple
    dimension equality. If the learned family requires equal vector
    dimensions, bind equal slice lengths in every physical group. A
    differing length with identical zero-padded byte code intentionally
    denotes the same key under the actual decoded join law."""
    program:Program
    groups:tuple=() # empty: all physical groups use all actual outputs
    def __post_init__(self):
        if not isinstance(self.program,Program)or type(self.groups)is not tuple:raise ValueError("actual shared contextual key program")
        old=-1
        for g,I in self.groups:
            if type(g)is not int or g<=old or type(I)is not tuple or any(type(i)is not int or not 0<=i<len(self.program.outputs)for i in I):raise ValueError("actual group output route")
            old=g
    @property
    def schema(self):return self.program.schema
    def outputs(self,g):
        if type(g)is not int or g<0:raise ValueError("actual contextual physical group")
        if not self.groups:return None
        D=dict(self.groups)
        if g not in D:raise ValueError("actual undeclared contextual group")
        return D[g]
    def key(self,E,v,g):return E.key(v,self.outputs(g))
    def wire(self):
        return b"CKK1"+blob(self.program.wire())+u(len(self.groups))+b"".join(u(g)+u(len(I))+b"".join(map(u,I))for g,I in self.groups)
    @classmethod
    def read(cls,w,G,bank):
        R=Code(w)
        if R.raw(4)!=b"CKK1":raise ValueError("actual shared contextual keys wire")
        P=Program.read(R.blob(),G,bank);K=cls(P,tuple((R.uint(),tuple(R.uint()for _ in range(R.uint())))for _ in range(R.uint())))
        finish(R,K.wire());return K

@dataclass(frozen=True)
class KeyRef:
    group:int
    ref:Ref
    namespace:int
    def __post_init__(self):
        if type(self.group)is not int or self.group<0 or type(self.namespace)is not int or self.namespace<0 or not isinstance(self.ref,Ref):raise ValueError("actual contextual source key reference")

class _Work:
    def __init__(self,L):self.L=L
    def charge(self,n=1,kind=None):self.L.charge(n)

class ContextView:
    """Actual same chronological prior View; graph and shared operation
    evaluated once. Original View owned by caller. Local token only binds
    same immutable fields, is NOT model data or hidden recipe argument.
    """
    def __init__(self,V,K,*,W=None,cache_cells=0):
        if not isinstance(K,Keys)or not K.schema.matches(V)or type(cache_cells)is not int or cache_cells<0:raise ValueError("actual prior contextual View")
        self.raw=V;self.K=K;self.G=V.G;self.bank=V.bank;self.target_field=V.target_field;self.fields=V.fields;self.L=V.L
        self.cache_cap=cache_cells;self.used=0;self.cache={};self.keys={};self.A=Arena(self.L);self.graph=None;self.E=None;self.closed=False
        try:
            token=object();self.graph=GraphSet(K.schema,self.L,_Work(self.L)if W is None else W,token)
            self.graph.add(V,token);self.graph.seal(1);self.E=K.program.evaluate(self.graph)
        except BaseException:self.close();raise
    def close(self):
        if not self.closed:
            self.closed=True;self.cache.clear();self.keys.clear();self.A.close()
            if self.E is not None:self.E.close()
            if self.graph is not None:self.graph.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def key(self,route,r,w):
        if self.closed:raise ValueError("actual live contextual prior")
        self.K.schema.verify_feature(route,r.ref,r.namespace)
        v=self.graph.contexts[0].nodes.get((r.namespace,w))
        if v is None:raise ValueError("actual complete prior incidence lacks declared raw donor")
        k=r.group,v;z=self.keys.get(k)
        if z is None:
            z=self.K.key(self.E,v,r.group);n=2+len(z)
            if self.used+n<=self.cache_cap:
                self.A.add(n);self.used+=n;self.keys[k]=z
        return z
    @contextmanager
    def projected(self,route,R):
        if self.closed:raise ValueError("actual live contextual prior")
        R=tuple(R)
        if not any(isinstance(r,KeyRef)for r in R):
            with self.raw.projected(route,R)as D:yield D;return
        code=route,R
        if code in self.cache:yield self.cache[code];return
        B=tuple(r.ref if isinstance(r,KeyRef)else r for r in R);A=Arena(self.L)
        try:
            D=set()
            with self.raw.projected(route,B)as T:
                for row in T:
                    self.L.charge(1+len(R))
                    v=tuple(self.key(route,r,w)if isinstance(r,KeyRef)else w for r,w in zip(R,row))
                    if v not in D:A.add(1+len(v)+sum(map(len,v)));D.add(v)
            Q=frozenset(D);n=A.n
            if self.used+n<=self.cache_cap:
                self.A.n+=n;A.n=0;self.used+=n;self.cache[code]=Q
            yield Q
        finally:A.close()

@dataclass(frozen=True)
class Feature:
    group:int
    ref:Ref
    namespace:object=None
    def __post_init__(self):
        if type(self.group)is not int or self.group<0 or not isinstance(self.ref,Ref)or(self.namespace is not None and(type(self.namespace)is not int or self.namespace<0)):raise ValueError("actual contextual donor feature")
    def wire(self):
        return u(self.group)+refcode(self.ref)+u(0 if self.namespace is None else self.namespace+1)
    @classmethod
    def read(cls,R):
        g,r,k=R.uint(),refread(R),R.uint();return cls(g,r,k-1 if k else None)

@dataclass(frozen=True)
class ContextRecipe:
    base:Recipe
    features:tuple
    mode:int=0 # joint equality, or independently sampled coupled role marginals
    def __post_init__(self):
        if not isinstance(self.base,Recipe)or len(self.base.atoms)<2 or type(self.features)is not tuple or len(self.features)!=len(self.base.atoms)or any(not isinstance(f,Feature)for f in self.features)or type(self.mode)is not int or self.mode not in (0,1):
            raise ValueError("actual arbitrary-arity contextual recipe")
        # Match actual latent_join_keys independent donor scope. Full
        # coupled generic Recipe handles any additional prior joins; this
        # wrapper does not silently redefine detached general joint law.
        if self.mode:
            S=set()
            for a in self.base.atoms:
                T={v for r,v in a.columns}
                if S&T:raise ValueError("actual detached role marginals require disjoint raw donor variables")
                S.update(T)
    @classmethod
    def from_problem(cls,P,namespaces=None,mode=0):
        N=tuple(getattr(P,"namespaces",(None,)*len(P.features)))if namespaces is None else tuple(namespaces)
        if len(N)!=len(P.features):raise ValueError("actual feature namespaces")
        return cls(P.base,tuple(Feature(f.group,f.ref,n)for f,n in zip(P.features,N)),mode)
    def validate(self,K,G,bank,target_field):
        self.base.validate(G,bank,target_field);S=K.schema
        if S.G.wire()!=G.wire()or S.bank.wire()!=bank.wire()or S.target_field!=target_field:raise ValueError("actual same contextual prior schema")
        for a,f in zip(self.base.atoms,self.features):
            ref_validate(f.ref,a.field,bank);K.outputs(f.group)
            n=S.namespace(a.route,f.ref)if f.namespace is None else f.namespace
            S.verify_feature(a.route,f.ref,n)
    def wire(self,G):
        return bytes((self.mode,))+blob(self.base.wire(G))+b"".join(f.wire()for f in self.features)
    @classmethod
    def read(cls,R,G):
        m=R.raw(1)[0];w=R.blob();Q=Code(w);B=Recipe.read(Q,G);finish(Q,B.wire(G))
        return cls(B,tuple(Feature.read(R)for _ in B.atoms),m)
    def execute(self,K):
        S=K.schema;self.validate(K,S.G,S.bank,S.target_field);return Executable(self,K)

@dataclass(frozen=True)
class Atom:
    route:tuple
    columns:tuple

class Executable:
    """Actual projected rows with one shared contextual latent byte-key
    variable plus all private raw donor bindings. Existing generic join
    engine is used unchanged for the coupled recipe.
    """
    def __init__(self,R,K):
        self.R=R;self.K=K;A=[];k=R.base.arity;self.latent=k;k+=1
        for a,f in zip(R.base.atoms,R.features):
            C=list(a.columns);n=K.schema.namespace(a.route,f.ref)if f.namespace is None else f.namespace
            if not any(r==f.ref for r,v in C):C.append((f.ref,k));k+=1
            C.append((KeyRef(f.group,f.ref,n),self.latent));A.append(Atom(a.route,tuple(C)))
        self.atoms=tuple(A);self.arity=k;self.render=R.base.render
    def validate(self,G,bank,target_field):self.R.validate(self.K,G,bank,target_field)
    def _bind(self,V):
        if not isinstance(V,ContextView)or (V.K is not self.K and V.K.wire()!=self.K.wire()):raise ValueError("actual decoded same contextual keys")
        self.validate(V.G,V.bank,V.target_field)
    def count(self,V,bound=None):
        self._bind(V)
        if self.R.mode:raise ValueError("actual detached count requires proper marginal law")
        return Recipe.count(self,V,bound)
    def assignments(self,V):
        self._bind(V)
        if self.R.mode:raise ValueError("actual detached assignments weighted")
        yield from Recipe.assignments(self,V)
    @contextmanager
    def _roles(self,V):
        """Actual complete distinct role assignment table; current direct
        donor scopes disjoint after removing newly added latent equality."""
        self._bind(V);L=V.L;A=Arena(L);Z=[];seen=set()
        try:
            for a in self.atoms:
                S=tuple(sorted({v for r,v in a.columns}-{self.latent}))
                if seen&set(S):raise Refused("actual role factorization requires disjoint private variables")
                seen.update(S);T=set()
                with V.projected(a.route,tuple(r for r,v in a.columns))as D:
                    for row in D:
                        E={};ok=True;L.charge(1+len(row))
                        for (r,v),w in zip(a.columns,row):
                            if v in E and E[v]!=w:ok=False;break
                            E[v]=w
                        if ok:
                            z=E[self.latent],tuple(E[v]for v in S)
                            if z not in T:A.add(2+len(z[1])+len(z[0])+sum(map(len,z[1])));T.add(z)
                C=Counter(c for c,w in T);A.add(len(S)+len(C));Z.append((S,T,C))
            yield tuple(Z)
        finally:A.close()
    @staticmethod
    def _hits(S,T,E,c,L):
        z=0
        for q,w in T:
            L.charge(1+len(S))
            if q==c and all(v not in E or E[v]==x for v,x in zip(S,w)):z=add(z,1,L)
        return z
    @staticmethod
    def _prod(A,L):
        z=1
        for a in A:z=mul(z,a,L)
        return z
    def class_counts(self,V,target):
        """Exact (actual key,n,h) for every common key. General cyclic
        raw joins or arbitrary output operations use actual sparse replay.
        Coupled law only; detached has no single shared key draw."""
        if self.R.mode:raise ValueError("actual detached lacks common latent variable")
        L=V.L;self._bind(V)
        try:
            S=set()
            for a in self.atoms:
                Q={v for r,v in a.columns}-{self.latent}
                if S&Q:raise _Direct()
                S.update(Q)
            if self.render.op is not None:raise _Direct()
            with self._roles(V)as Z:
                K=set.intersection(*(set(C)for S,T,C in Z))if Z else set();out=[]
                for c in sorted(K):
                    n=self._prod((C[c]for S,T,C in Z),L);h=0
                    for E in self.render.inverse(target,L):h=add(h,self._prod((self._hits(S,T,E,c,L)for S,T,C in Z),L),L)
                    if not 0<=h<=n:raise AssertionError("actual contextual class mass")
                    out.append((c,n,h))
                return tuple(out)
        except _Direct:pass
        # Generic complete actual assignment semantics.
        D={}
        for E in self.assignments(V):
            c=E[self.latent];n,h=D.get(c,(0,0));D[c]=(add(n,1,L),add(h,int(self.render.apply(E,V.bank,L)==target),L))
        return tuple((c,n,h)for c,(n,h)in sorted(D.items()))
    @contextmanager
    def _detached(self,V):
        """Positive independent marginal weights derived from the actual
        common-key joint. Each original role assignment with class c gets
        product of all OTHER role class counts. Each role sums to n.
        """
        L=V.L
        with self._roles(V)as Z:
            K=set.intersection(*(set(C)for S,T,C in Z))if Z else set();n=0;W=[]
            for c in K:n=add(n,self._prod((C[c]for S,T,C in Z),L),L)
            A=Arena(L)
            try:
                for i,(S,T,C)in enumerate(Z):
                    D={c:self._prod((Q[c]for j,(U,R,Q)in enumerate(Z)if j!=i),L)for c in K}
                    A.add(len(D));Q=[]
                    for c,w in T:
                        z=D.get(c,0)
                        if z:A.add(2);Q.append((w,z))
                    yield_law=(S,tuple(Q));W.append(yield_law)
                yield n,tuple(W)
            finally:A.close()
    def weighted_assignments(self,V):
        if not self.R.mode:
            for E in self.assignments(V):yield E,1
            return
        L=V.L
        with self._detached(V)as (n,W):
            if not n:return
            for A in product(*(T for S,T in W)):
                E=[b""]*self.arity;w=1
                for (S,T),(row,z)in zip(W,A):
                    for v,x in zip(S,row):E[v]=x
                    w=mul(w,z,L)
                # latent slot is intentionally not a shared draw. Visible
                # renderer is restricted to actual raw donor variables.
                yield tuple(E),w
    def counts(self,V,target,answer=None,answer_render=None,*,max_output=None):
        self._bind(V);L=V.L
        if not self.R.mode:return Recipe.counts(self,V,target,answer,answer_render,max_output=max_output)
        if answer_render is not None:
            if any(v>=self.arity or v==self.latent for v in answer_render.variables):raise ValueError("actual detached head cannot read absent common-key draw")
            if answer_render.op is not None and V.bank.ops[index(answer_render.op,len(V.bank.ops))].arity!=len(answer_render.variables):raise ValueError("actual answer renderer arity")
        if self.render.op is not None or(answer_render is not None and answer_render.op is not None):
            n=h=k=0
            for E,w in self.weighted_assignments(V):
                n=add(n,w,L)
                if self.render.apply(E,V.bank,L,max_output)==target:
                    h=add(h,w,L)
                    if answer_render is not None and answer_render.apply(E,V.bank,L,max_output)==answer:k=add(k,w,L)
            return n,h,k
        with self._detached(V)as (z,W):
            n=self._prod((z for _ in W),L);h=k=0
            def count(E):
                A=[]
                for S,T in W:
                    x=0
                    for row,w in T:
                        L.charge(1+len(S))
                        if all(v not in E or E[v]==y for v,y in zip(S,row)):x=add(x,w,L)
                    A.append(x)
                return self._prod(A,L)
            if n:
                for E in self.render.inverse(target,L):
                    h=add(h,count(E),L)
                    if answer_render is not None:
                        for Q in answer_render.inverse(answer,L,E):k=add(k,count(Q),L)
            if not 0<=k<=h<=n:raise AssertionError("actual detached normalized witness count")
            return n,h,k

class _Direct(Exception):pass

def wire(K,R):
    """Standalone actual same-law graph key+recipe component. Strong
    outer raw query/answer generator/base reserve must be separately
    serialized and bound to this old G/SpanBank."""
    R.execute(K)
    return b"CKR1"+blob(K.wire())+blob(R.wire(K.schema.G))

def read(w,G,bank):
    R=Code(w)
    if R.raw(4)!=b"CKR1":raise ValueError("actual contextual join component")
    K=Keys.read(R.blob(),G,bank);b=R.blob();Q=Code(b);J=ContextRecipe.read(Q,G);finish(Q,J.wire(G));finish(R,wire(K,J));return K,J

