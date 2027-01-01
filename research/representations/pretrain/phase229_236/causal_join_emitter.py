"""Causal variable-arity join expert on complete earlier raw fields.

Every physical recipe is an anonymous natural join of selected actual
source-route role columns. Repeated variable IDs are equality joins;
private variables and arbitrary additional atoms are genuine latent
bindings. Render complete next raw field by actual shared template /
literal anchors or an existing pure SpanBank operation. Finite distinct
bindings define a proper stopped-string expert. Source target only
enters post-execution hit counts or exact inverse rendering.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict,OrderedDict
from itertools import product,combinations
from contextlib import contextmanager
from fractions import Fraction as F
from dynamic_clause_memory import (Model,Constructor,Ref,RawContext,Execution,refs,
                                    context_storage,canonical_db)
from latent_relation_memory import Pattern,join,Sort
from learned_span_operations import SpanBank,Operation,Expr
from latent_rule_provenance import Arena
from causal_native_package import u,blob,Reader as Code,finish,index
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


PAIR=(Sort(2,0),Sort(2,1))
RAW=Sort(1,0)


def integer(n):
    if type(n)is not int or n<0:raise ValueError('actual nonnegative recipe index')
    return n


def mul(a,b,L):
    L.charge()
    if L.bits is not None and a and b and a.bit_length()+b.bit_length()>L.bits+1:
        raise Refused('actual binding count product limb cap')
    z=a*b
    if L.bits is not None and z.bit_length()>L.bits:raise Refused('actual binding count limb cap')
    return z


def add(a,b,L):
    L.charge()
    if L.bits is not None and max(a.bit_length(),b.bit_length())+1>L.bits:
        raise Refused('actual binding count sum limb cap')
    return a+b


def refcode(r):
    if r.kind==3 and r.args==(Ref.completed(0,1),):return u(r.argument+1)
    return u(0)+r.wire()


def refread(R):
    n=R.uint();return Ref.call(n-1,Ref.completed(0,1))if n else Ref.read(R)


def ref_validate(r,j,bank):
    r.validate(PAIR,None,bank)
    for a in refs(r):
        if a.kind in(4,5)and a.argument!=0:raise ValueError('span needs actual BLOCK producer')
        if a.kind==6 and (a.argument,a.args[0].argument)!=(0,1):raise ValueError('actual paired BLOCK/DELIM ports')
        if a.kind==7 and a.argument>=j:raise ValueError('actual strictly prior field read')


@dataclass(frozen=True)
class Atom:
    field:int
    template:int
    columns:tuple # (actual pure Ref, anonymous variable)
    def __post_init__(self):
        integer(self.field);integer(self.template);C=tuple(self.columns)
        if not C or any(not isinstance(r,Ref)or type(v)is not int or v<0 for r,v in C):
            raise ValueError('actual nonempty source atom columns')
        if len(set(C))!=len(C):raise ValueError('actual distinct selected atom columns')
        object.__setattr__(self,'columns',C)
    @property
    def route(self):return self.field,self.template
    def wire(self):return u(self.field)+u(self.template)+u(len(self.columns))+b''.join(u(v)+refcode(r)for r,v in self.columns)
    @classmethod
    def read(cls,R):
        j,t=R.uint(),R.uint();C=[]
        for _ in range(R.uint()):
            v=R.uint();C.append((refread(R),v))
        return cls(j,t,tuple(C))


@dataclass(frozen=True)
class Render:
    variables:tuple
    anchors:tuple=()
    op:object=None
    def __post_init__(self):
        V=tuple(self.variables);A=tuple(self.anchors)
        if any(type(i)is not int or i<0 for i in V):raise ValueError('actual render variable')
        if self.op is None:
            if len(A)!=len(V)+1 or any(type(w)is not bytes for w in A):raise ValueError('actual arbitrary anchored raw renderer')
        elif type(self.op)is not int or self.op<0 or A:raise ValueError('actual shared pure render operation')
        object.__setattr__(self,'variables',V);object.__setattr__(self,'anchors',A)
    def remap(self,J):
        return Render(tuple(J[v]for v in self.variables),self.anchors,self.op)
    def apply(self,values,bank,L,max_output=None):
        A=tuple(values[v]for v in self.variables);L.charge(1+len(A))
        if self.op is not None:return bank.apply(self.op,A,L,max_output)
        n=sum(map(len,self.anchors))+sum(map(len,A))
        if max_output is not None and n>max_output:raise Refused('actual rendered raw field output cap')
        L.charge(n+1);L.take(n)
        try:return b''.join(a+v for a,v in zip(self.anchors,A))+self.anchors[-1]
        finally:L.release(n)
    def wire(self,G):
        V=b''.join(map(u,self.variables))
        if self.op is not None:return b'\2'+u(self.op)+u(len(self.variables))+V
        A=[b'\0'+u(len(self.variables))+b''.join(blob(w)for w in self.anchors)+V]
        A.extend(b'\1'+u(i)+V for i,t in enumerate(G.templates)if t.anchors==self.anchors)
        return min(A,key=lambda w:(len(w),w))
    @classmethod
    def read(cls,R,G):
        k=R.raw(1)[0]
        if k==0:
            n=R.uint();A=tuple(R.blob()for _ in range(n+1));return cls(tuple(R.uint()for _ in range(n)),A)
        if k==1:
            A=G.templates[index(R.uint(),len(G.templates))].anchors;return cls(tuple(R.uint()for _ in A[1:]),A)
        if k==2:
            o=R.uint();return cls(tuple(R.uint()for _ in range(R.uint())),(),o)
        raise ValueError('actual raw renderer layout')
    def inverse(self,target,L,initial=None):
        """All actual compatible anchored decompositions, including
        empty anchors and repeated variable identities. Distinct maps
        cannot yield the same cut sequence; a fixed map has exactly
        one sequence of cuts. General pure operation uses exact replay.
        """
        if self.op is not None:raise Refused('arbitrary operation requires actual binding replay')
        A=self.anchors;V=self.variables;N=len(target);D={}if initial is None else dict(initial)
        if not target.startswith(A[0]):return
        def go(i,p,E):
            L.charge()
            if i==len(V):
                if p==N:yield E
                return
            v=V[i];a=A[i+1]
            if v in E:
                w=E[v];q=p+len(w)
                if target.startswith(w,p)and target.startswith(a,q):yield from go(i+1,q+len(a),E)
                return
            if i+1==len(V):
                q=N-len(a)
                if q>=p and target.startswith(a,q):
                    E1=dict(E);E1[v]=target[p:q];yield from go(i+1,N,E1)
                return
            # All anchor occurrences, including overlapping / empty.
            q=p
            while q<=N-len(a):
                L.charge()
                z=target.find(a,q)
                if z<0:break
                E1=dict(E);E1[v]=target[p:z];yield from go(i+1,z+len(a),E1);q=z+1
        yield from go(0,len(A[0]),D)


class View:
    """Actual complete PRIOR raw source context. Canonical parsing is
    explicit generator semantics, not substituted for old latent JML
    input probability. Source observed before the predicted field.
    """
    def __init__(self,G,bank,fields,target_field,L,*,cache_cells=0):
        A=tuple(fields)
        if not isinstance(bank,SpanBank)or bank.G.wire()!=G.wire()or type(target_field)is not int or target_field<0 or any(j>=target_field for j,w in A)or tuple(j for j,w in A)!=tuple(sorted(set(j for j,w in A))):
            raise ValueError('actual complete strictly prior fields')
        if type(cache_cells)is not int or cache_cells<0:raise ValueError('actual optional projection cache cap')
        self.G=G;self.bank=bank;self.fields=A;self.target_field=target_field;self.L=L;self.A=Arena(L);self.cache_cap=cache_cells;self.cache={};self.used=0
        R=tuple((j,t)for j,w in A for t in range(len(G.templates)))
        P=context_storage(G,R,captures=False,block=True,delimiter=True)
        # Identity storage transformation: BLOCK/DELIM physical spans
        # never depend on a future raw query or candidate parameter.
        M=Model(G,P,tuple(Constructor()for _ in P.sigs),mode=1)
        try:
            DB=canonical_db(M,A,L);n=len(DB)+sum(1+len(row)+sum(map(len,row))for T in DB for row in T);self.A.add(n)
            self.raw={k:tuple(sorted(T))for k,T in zip(R,DB)}
            self.exec=Execution(bank,RawContext(G,A))
        except BaseException:self.close();raise
    def close(self):
        self.cache.clear();self.raw={};self.A.close();self.used=0
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def occurrence_rows(self,route,R):
        """Actual row identity only for source acquisition. Never encoded
        as a hidden argument or per-frame literal in the recipe."""
        R=tuple(R);j,t=route
        if j>=self.target_field:raise ValueError('actual prior route')
        index(t,len(self.G.templates))
        for r in R:ref_validate(r,j,self.bank)
        for i,row in enumerate(self.raw.get(route,())):
            self.L.charge(1+len(R))
            yield i,tuple(r.value(row,self.exec,self.L)for r in R)
    @contextmanager
    def projected(self,route,R):
        R=tuple(R);k=route,R
        if k in self.cache:yield self.cache[k];return
        A=Arena(self.L);T=set()
        try:
            for i,v in self.occurrence_rows(route,R):
                if v not in T:A.add(1+len(v)+sum(map(len,v)));T.add(v)
            S=frozenset(T);n=A.n
            if self.used+n<=self.cache_cap:
                # Transfer named actual projected rows to View lifetime.
                self.A.n+=n;A.n=0;self.used+=n;self.cache[k]=S
            yield S
        finally:A.close()


def factor_count(factors,L):
    """Exact count of a finite variable-arity natural join.

    Positive integer factors; eliminate an actual leaf hyperedge by
    summing private variables and multiplying its separator into a
    containing neighbor. Disconnected products never expand. General
    cyclic residual uses owner exact sparse join fallback. No general
    polynomial promise (#CSP). Named temporary factors conservatively
    retained until return; physical AS separate.
    """
    A=Arena(L);T=list(factors);z=1
    def put(D,k,v):
        if not v:return
        if k not in D:A.add(1+len(k)+sum(map(len,k))+(v.bit_length()+7)//8)
        else:
            old=D[k];A.add(max(0,(v.bit_length()+7)//8-(old.bit_length()+7)//8))
        D[k]=v
    try:
        if any(not D for S,D in T):return 0
        while T:
            if len(T)==1:
                s=0
                for v in T[0][1].values():s=add(s,v,L)
                return mul(z,s,L)
            # Actual separator containment, not a fixed arity pattern.
            I=[]
            for i,(S,D)in enumerate(T):
                C=set(S);others=set().union(*(set(V)for k,(V,E)in enumerate(T)if k!=i));sep=C&others;L.charge(1+len(C)+len(others))
                if not sep:I.append((len(D),i,-1,()))
                else:
                    for k,(V,E)in enumerate(T):
                        if k!=i and sep<=set(V):I.append((len(D)+len(E),i,k,tuple(sorted(sep))))
            if not I:break
            _,i,j,S=min(I);V,D=T[i];P=[V.index(x)for x in S];H={}
            for row,n in D.items():
                k=tuple(row[a]for a in P);put(H,k,add(H.get(k,0),n,L))
            if not S:z=mul(z,H.get((),0),L);T.pop(i)
            else:
                V,E=T[j];P=[V.index(x)for x in S];Q={}
                for row,n in E.items():
                    m=H.get(tuple(row[a]for a in P),0)
                    if m:put(Q,row,mul(n,m,L))
                if not Q:return 0
                T[j]=(V,Q);T.pop(i)
        if not T:return z
        # Relational owner sparse cyclic fallback, weighted factors.
        D=tuple(H for S,H in T);B=tuple(Pattern(i,S)for i,(S,H)in enumerate(T));s=0
        for E in join(D,B,L):
            n=1
            for S,H in T:n=mul(n,H[tuple(E[v]for v in S)],L)
            s=add(s,n,L)
        return mul(z,s,L)
    finally:A.close()


@dataclass(frozen=True)
class Recipe:
    atoms:tuple
    render:Render
    def __post_init__(self):
        A=tuple(self.atoms)
        if any(not isinstance(a,Atom)for a in A)or not isinstance(self.render,Render):
            raise ValueError('actual anonymous join recipe')
        # Alpha normalize local variable IDs in source atom/column order.
        J={}
        for a in A:
            for r,v in a.columns:J.setdefault(v,len(J))
        if any(v not in J for v in self.render.variables):raise ValueError('actual range-restricted renderer')
        object.__setattr__(self,'atoms',tuple(Atom(a.field,a.template,tuple((r,J[v])for r,v in a.columns))for a in A))
        object.__setattr__(self,'render',self.render.remap(J))
    @property
    def arity(self):return 1+max((v for a in self.atoms for r,v in a.columns),default=-1)
    def validate(self,G,bank,target_field):
        for a in self.atoms:
            if a.field>=target_field:raise ValueError('actual pre-emission source route')
            index(a.template,len(G.templates))
            for r,v in a.columns:ref_validate(r,a.field,bank)
        if self.render.op is not None and bank.ops[index(self.render.op,len(bank.ops))].arity!=len(self.render.variables):
            raise ValueError('actual renderer op argument arity')
    def wire(self,G):return u(len(self.atoms))+b''.join(a.wire()for a in self.atoms)+self.render.wire(G)
    @classmethod
    def read(cls,R,G):return cls(tuple(Atom.read(R)for _ in range(R.uint())),Render.read(R,G))
    def count(self,V,bound=None):
        """Distinct actual full variable assignments, including private
        bindings. Duplicate observed row values do not multiply unless
        an actual occurrence descriptor is itself a selected column."""
        bound={}if bound is None else dict(bound);L=V.L;A=Arena(L);T=[]
        if any(type(v)is not int or not 0<=v<self.arity or type(w)is not bytes for v,w in bound.items()):raise ValueError('actual bounded join variable values')
        try:
            for atom in self.atoms:
                R=tuple(r for r,v in atom.columns);vars=tuple(v for r,v in atom.columns);S=tuple(sorted(set(vars)-set(bound)));D={}
                with V.projected(atom.route,R)as Q:
                    for row in Q:
                        E=dict(bound);ok=True;L.charge(1+len(row))
                        for v,w in zip(vars,row):
                            if v in E and E[v]!=w:ok=False;break
                            E[v]=w
                        if ok:
                            z=tuple(E[v]for v in S)
                            if z not in D:A.add(1+len(z)+sum(map(len,z)));D[z]=1
                if not D:return 0
                T.append((S,D))
            return factor_count(T,L)
        finally:A.close()
    def assignments(self,V):
        """General exact iterator for arbitrary render operation or
        generation. Hold actual source tables until iterator closes."""
        from contextlib import ExitStack
        with ExitStack()as S:
            D=tuple(S.enter_context(V.projected(a.route,tuple(r for r,v in a.columns)))for a in self.atoms)
            B=tuple(Pattern(i,tuple(v for r,v in a.columns))for i,a in enumerate(self.atoms))
            for E in join(D,B,V.L):yield tuple(E[i]for i in range(self.arity))
    def counts(self,V,target,answer=None,answer_render=None,*,max_output=None):
        """Exact source n=all bindings, h=query field match, k=joint
        match of optional second actual renderer. Inverse anchored
        rendering avoids generating a Cartesian field inventory.
        """
        L=V.L;self.validate(V.G,V.bank,V.target_field)
        if answer_render is not None:
            if any(i>=self.arity for i in answer_render.variables):raise ValueError('actual same witness answer renderer')
            if answer_render.op is not None and V.bank.ops[index(answer_render.op,len(V.bank.ops))].arity!=len(answer_render.variables):raise ValueError('actual answer render operation arity')
        if self.render.op is None and (answer_render is None or answer_render.op is None):
            n=self.count(V);h=k=0
            if n:
                for E in self.render.inverse(target,L):
                    h=add(h,self.count(V,E),L)
                    if answer_render is not None:
                        for Z in answer_render.inverse(answer,L,E):k=add(k,self.count(V,Z),L)
            if not 0<=k<=h<=n:raise AssertionError('actual complete inverse-render binding count')
            return n,h,k
        n=h=k=0
        for E in self.assignments(V):
            n=add(n,1,L)
            if self.render.apply(E,V.bank,L,max_output)==target:
                h=add(h,1,L)
                if answer_render is not None and answer_render.apply(E,V.bank,L,max_output)==answer:k=add(k,1,L)
        return n,h,k
    def independent(self,*,untied_slots=False):
        """All matched independent output-slot donor recipes (strong
        no-join control), same actual renderer and source extractor
        options; select separately with complete physical pricing."""
        V=self.render.variables;J=tuple(tuple(dict.fromkeys((a.field,a.template,r)for a in self.atoms for r,u in a.columns if u==v))for v in V)
        # Preserve repeated render variable identity: one draw per
        # DISTINCT actual output variable, not accidental redraw.
        if untied_slots:
            for Z in product(*J):
                A=tuple(Atom(f,t,((r,i),))for i,(f,t,r)in enumerate(Z))
                yield Recipe(A,Render(tuple(range(len(V))),self.render.anchors,self.render.op))
            return
        U=tuple(dict.fromkeys(V));K=tuple(J[V.index(v)]for v in U)
        for Z in product(*K):
            m={v:i for i,v in enumerate(U)}
            A=tuple(Atom(f,t,((r,i),))for i,(f,t,r)in enumerate(Z))
            yield Recipe(A,self.render.remap(m))


def anchors_from_copies(target,spans):
    """Actual source-only earlier-source copy segmentation selects
    reusable render syntax, but ALL compatible matching donor ports /
    occurrences are used, never the wire-min source offset."""
    P=tuple(spans);p=0;A=[];C=[]
    for a,b in P:
        if type(a)is not int or type(b)is not int or not p<=a<b<=len(target):
            raise ValueError('actual chronological copied query spans')
        A.append(target[p:a]);C.append(target[a:b]);p=b
    A.append(target[p:]);return tuple(A),tuple(C)


class Catalog:
    """Finite source-born witness recipes, no answer labels. Arbitrary
    output arity and multiway equality joins; optional bridge expansion
    introduces latent rows not supplying an output slot. Complete
    source witness-link subsets only when explicitly admitted; otherwise
    listed reusable proposals and actual deferred remainder.
    """
    def __init__(self,G,bank,port_menu,W,records,byte_cap):
        self.G=G;self.bank=bank;self.ports={k:tuple(dict.fromkeys(v))for k,v in port_menu.items()};self.W=W;self.records=records;self.byte_cap=byte_cap
        self.defs={};self.rec=0;self.frames=0;self.stats=Counter();self.frame_seen_cells=0
    def put(self,R,seen):
        w=R.wire(self.G);self.W.charge(1+len(w),self.rec+self.frame_seen_cells,'actual anonymous join recipe')
        if len(w)>self.byte_cap or R in seen:return
        n=len(w)+2;new=n if R not in self.defs else 0
        if self.rec+self.frame_seen_cells+n+new>self.records:raise WorkRefused('actual source-born recipe records')
        self.frame_seen_cells+=n;seen.add(R)
        self.rec+=new
        self.defs[R]=self.defs.get(R,0)+1
    def observe(self,V,target,spans,*,all_equalities=False,bridges=False):
        if V.G.wire()!=self.G.wire()or V.bank.wire()!=self.bank.wire():raise ValueError('actual same source operation bank')
        A,C=anchors_from_copies(target,spans);W=self.W;seen=set();self.frame_seen_cells=0;rows=[];donors=defaultdict(list);byvalue=defaultdict(set);L=V.L;H=Arena(L)
        try:
            for route,R in sorted(self.ports.items()):
                for i,B in V.occurrence_rows(route,R):
                    k=len(rows);H.add(3+len(B)+sum(map(len,B)));rows.append((route,R,B))
                    for r,x in zip(R,B):
                        H.add(2);donors[x].append((k,r));byvalue[x].add(k)
            if not C:
                self.put(Recipe((),Render((),A)),seen);self.frames+=1;return
            D=tuple(tuple(donors.get(x,()))for x in C)
            if any(not a for a in D):self.stats['uncovered_frames']+=1;self.frames+=1;return
            def make(K,ports,edges):
                J={};P={}
                def root(z):
                    while P[z]!=z:z=P[z]
                    return z
                def get(x):
                    if x not in P:P[x]=x
                    return x
                for z in ports:get(z)
                for x,y in edges:
                    a,b=root(get(x)),root(get(y))
                    if a!=b:P[b]=a
                B=[]
                for i in K:
                    Z=sorted((r for k,r in P if k==i),key=lambda r:r.wire());Q=[]
                    for r in Z:
                        q=root((i,r));v=J.setdefault(q,len(J));Q.append((r,v))
                    route=rows[i][0];B.append(Atom(*route,tuple(Q)))
                return Recipe(tuple(B),Render(tuple(J[root(z)]for z in ports),A))
            def emit(K,ports,edges=()):
                R=make(K,ports,edges);self.put(R,seen);return R
            def links(K):
                Q=[]
                for i,j in combinations(K,2):
                    for r,x in zip(rows[i][1],rows[i][2]):
                        for s,y in zip(rows[j][1],rows[j][2]):
                            W.charge(1,kind='actual compatible extracted equality link')
                            if x==y:Q.append(((i,r),(j,s)))
                return tuple(dict.fromkeys(Q))
            def variants(K,ports,required=()):
                E=tuple(x for x in links(K)if x not in required);emit(K,ports,required)
                for e in E:emit(K,ports,required+(e,))
                if E:emit(K,ports,required+E)
                if all_equalities:
                    # Every observed equality subset (actual code lower
                    # can stop only when mandatory atom/ref fields exceed
                    # cap). Exact source witness menu, finite resource.
                    def go(i,Q):
                        if i==len(E):emit(K,ports,required+Q);return
                        W.charge(1,kind='actual offered join equality subset');go(i+1,Q);go(i+1,Q+(E[i],))
                    go(0,())
            for Z in product(*D):
                W.charge(1+len(C),kind='actual all-compatible donor assignment')
                K=tuple(dict.fromkeys(i for i,r in Z));R=emit(K,Z)
                # No joint evidence from mere copy: also price the actual
                # independent same-donor controls.
                for Q in R.independent():self.put(Q,seen)
                variants(K,Z)
                if bridges:
                    # Arbitrary number of latent witness rows connected
                    # by actual value equalities. Each atom encodes at
                    # least field/template/count + one port+variable.
                    visited=set()
                    def grow(K,E):
                        key=(K,E)
                        if key in visited:return
                        H.add(1+len(K)+len(E));visited.add(key)
                        if 5*(len(K)+1)>self.byte_cap:return
                        for i in K:
                            for r,x in zip(rows[i][1],rows[i][2]):
                                for j in sorted(byvalue[x]-set(K)):
                                    for s,y in zip(rows[j][1],rows[j][2]):
                                        if x!=y:continue
                                        W.charge(1,kind='actual latent join bridge')
                                        Q=E+(((i,r),(j,s)),);B=K+(j,);variants(B,Z,Q);grow(B,Q)
                    grow(K,())
            self.frames+=1;self.stats['witness_frames']+=1
        finally:H.close()
    def offers(self):
        return tuple(sorted(self.defs,key=lambda R:(-self.defs[R],len(R.wire(self.G)),R.wire(self.G))))

