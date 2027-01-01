"""Causal projected relation donors: exact source-only acquisition and proper law.

A source-born virtual relation joins a strictly earlier observed raw
event with the currently committed source event. Its projected output
may supply ANY subset of actual render variables of an existing causal
recipe. Query/answer never enter deployed birth. Chronological weighted
birth rows preserve every duplicate occurrence. A positive old stopped
law reserve and normalization by the actual total witness weight define
a proper next-field law, with a detached same-virtual-marginal control.

The target projection and source witness IDs are acquisition receipts,
not runtime syntax. Birth serializes only actual reusable typed routes,
key ports and output origins. Exact count/binding replay fallback for
arbitrary renderer. No all-program exclusion or throughput claim.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from contextlib import contextmanager
from itertools import product
from fractions import Fraction as F
from math import gcd
from causal_native_package import u,blob,Reader as Code,finish,index
from causal_join_emitter import Atom,Render,Recipe,View,add,mul,factor_count
from context_key_graph import Port as RawPort,Route,Schema
from recurrent_raw_context import events
from inverse_recurrent_operations import Witness,_typed
from projected_virtual_relations import Catalog,Offer
from virtual_terminal_counts import Plan,_increment
from latent_rule_provenance import Arena
from latent_relation_memory import Pattern,join
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused

def query_witnesses(T):
    """All actual earlier/current SOURCE links and every observed query
    event in that frame. Pure input TRAIN proposal, not selected answer."""
    if not T.sealed:raise ValueError("actual complete prior/query tape")
    S=T.S;L=T.L;W=T.W
    for f in T.frames:
        A=Arena(L);P=defaultdict(list);rows=f.events
        try:
            q=rows[f.prior_n:];A.add(len(q))
            for i in range(f.prior_n):
                x=rows[i];X=_typed(S,x);D=defaultdict(set)
                for j,k in enumerate(X):
                    for a,p in P[k]:
                        L.charge();W.charge(1,kind="actual source-query typed inverse link")
                        if (p,j) not in D[a]:A.add(1);D[a].add((p,j))
                for a,C in D.items():
                    C=tuple(sorted(C))
                    for z in q:
                        W.charge(1+len(C),kind="actual source-only query projection witness")
                        L.charge(1+len(C));yield Witness(rows[a],x,z,C)
                for j,k in enumerate(X):A.add(1);P[k].append((i,j))
        finally:A.close()

def acquire(T,records):
    return Catalog(T.S,T.L,records).consume(query_witnesses(T))

def _source_offer(S,o):
    if not isinstance(o,Offer):raise ValueError("actual source projected offer")
    k=o.key
    if S.routes[k.old].field!=0 or S.routes[k.trigger].field!=0 or S.routes[k.target].field!=1:raise ValueError("actual completed-source birth and query target")
    o.construct(S);return k

@contextmanager
def histograms(P,source,L,W=None):
    """Shared exact positive birth tuple bags. No target event argument.
    Same Plan guard groups and origin trie as terminal count adapter."""
    S=P.S;A=Arena(L);H=[{}for _ in P.offers];posts={};R=Counter()
    try:
        A.add(len(H))
        for e in source:
            r=S.routes[index(e.route,len(S.routes))]
            if r.field!=0 or len(e.values)!=len(r.ports)or any(type(w)is not bytes for w in e.values):raise ValueError("actual prior-source event")
            X=e.values;R["prior_events"]+=1
            for g in P.groups.get(e.route,()):
                D=posts.get((g.old,g.old_port,X[g.trigger_port]))
                if not D:continue
                for Y,c in D.items():
                    if W is not None:W.charge(1,kind="actual virtual source donor linked pair")
                    R["linked_distinct_old_rows"]+=1;R["linked_occurrences"]+=c
                    T=g.trie;Q=[(0,())]
                    while Q:
                        n,z=Q.pop();L.charge();R["trie_visits"]+=1
                        for i,_ in T.ends[n]:
                            _increment(H[i],z,c,L,A,1+len(z));R["birth_rows"]+=1
                        for p,j in T.children[n].items():
                            L.charge();Q.append((j,z+((Y if p.kind==0 else X)[p.index],)))
            for j in P.old_ports.get(e.route,()):
                k=e.route,j,X[j];D=posts.get(k)
                if D is None:A.add(3);D={};posts[k]=D
                _increment(D,X,1,L,A,1+len(X));R["old_postings"]+=1
        yield H,dict(R)
    finally:A.close()

@dataclass(frozen=True)
class Geometry:
    source_token:object
    offers:tuple
    rows:tuple # (total occurrences,distinct tuples,hit mass,distinct hits,pair count)
    complete:bool
    receipt:dict
    reason:object

def geometry(T,offers):
    """Target-projection geometry only, NOT whole query field likelihood."""
    if not T.sealed:raise ValueError("actual complete source tape")
    O=tuple(offers);S=T.S;L=T.L;W=T.W;A=Arena(L);rows=[];R=Counter();reason=None
    try:
        for o in O:_source_offer(S,o)
        P=Plan(S,O);A.add(len(O)+P.trie_nodes+len(P.targets))
        for f in T.frames:
            B=Arena(L);Q=[{}for _ in P.targets]
            try:
                with histograms(P,f.events[:f.prior_n],L,W)as (H,r):
                    for e in f.events[f.prior_n:]:
                        if S.routes[e.route].field!=1:raise ValueError("actual query-only target geometry")
                        for t,J in P.target_routes.get(e.route,()):
                            z=tuple(e.values[j]for j in J);_increment(Q[t],z,1,L,B,1+len(z))
                    Z=[]
                    # Map candidates to actual common target projection.
                    ts={x:i for i,x in enumerate(P.targets)}
                    for o,D in zip(O,H):
                        h=n=k=p=0;target=Q[ts[o.key.target,o.key.projection]]
                        for z,c in D.items():
                            n=add(n,c,L);v=target.get(z,0)
                            if v:h=add(h,c,L);k+=1;p=add(p,mul(c,v,L),L)
                        Z.append((n,len(D),h,k,p))
                    A.add(1+sum(1+sum((c.bit_length()+7)//8+1 for c in z)for z in Z));rows.append(tuple(Z));R.update(r)
            finally:B.close()
    except(Refused,WorkRefused,MemoryError)as e:reason=str(e)or type(e).__name__
    finally:A.close()
    return Geometry(T.source_token,O,tuple(rows),len(rows)==len(T.frames),dict(R,frames=len(rows),candidates=len(O)),reason)

@dataclass(frozen=True)
class Birth:
    old:tuple # actual (field,template)
    trigger:tuple
    old_key:RawPort
    trigger_key:RawPort
    origins:tuple # (0 old/1 current,actual typed pure port)
    def __post_init__(self):
        if self.old_key.namespace!=self.trigger_key.namespace or not self.origins or any(k not in(0,1)or not isinstance(p,RawPort)for k,p in self.origins):raise ValueError("actual typed linked projected birth")
        if any(type(r)is not tuple or len(r)!=2 or r[0]!=0 or type(r[1])is not int or r[1]<0 for r in(self.old,self.trigger)):raise ValueError("actual complete prior source routes")
    @classmethod
    def from_offer(cls,S,o):
        k=_source_offer(S,o);a=S.routes[k.old];b=S.routes[k.trigger]
        return cls(a.key,b.key,a.ports[k.old_port],b.ports[k.trigger_port],tuple((p.kind,(a,b)[p.kind].ports[p.index])for p in k.origins))
    def wire(self):
        return u(self.old[1])+u(self.trigger[1])+self.old_key.wire()+self.trigger_key.wire()+u(len(self.origins))+b"".join(u(k)+p.wire()for k,p in self.origins)
    @classmethod
    def read(cls,R):
        a,b=(0,R.uint()),(0,R.uint());p,q=RawPort.read(R),RawPort.read(R)
        return cls(a,b,p,q,tuple((R.uint(),RawPort.read(R))for _ in range(R.uint())))
    def schema(self,G,bank):
        # Only actual consumed source refs; no query-target route/projection
        # or irrelevant raw grammar schema is re-encoded.
        D={self.old:[self.old_key],self.trigger:[self.trigger_key]} if self.old!=self.trigger else {self.old:[self.old_key,self.trigger_key]}
        for k,p in self.origins:D[(self.old,self.trigger)[k]].append(p)
        return Schema(G,bank,1,tuple(Route(*r,tuple(dict.fromkeys(P)))for r,P in D.items()))
    @contextmanager
    def rows(self,V):
        if V.target_field!=1 or tuple(j for j,_ in V.fields)!=(0,):raise ValueError("actual complete strictly prior source View")
        S=self.schema(V.G,V.bank);L=V.L;R={r.key:(i,r)for i,r in enumerate(S.routes)}
        a,A=R[self.old];b,B=R[self.trigger];p=A.ports.index(self.old_key);q=B.ports.index(self.trigger_key)
        J=tuple((k,(A,B)[k].ports.index(v))for k,v in self.origins)
        H=Arena(L);D={};Q={}
        try:
            for e in events(S,V.fields,L):
                X=e.values
                if e.route==b:
                    for Y,c in D.get(X[q],{}).items():
                        L.charge(1+len(J));z=tuple((Y,X)[k][j]for k,j in J)
                        _increment(Q,z,c,L,H,1+len(z)+sum(map(len,z)))
                if e.route==a:
                    Z=D.get(X[p])
                    if Z is None:H.add(1);Z={};D[X[p]]=Z
                    _increment(Z,X,1,L,H,1+len(X)+sum(map(len,X)))
            yield Q
        finally:H.close()

@dataclass(frozen=True)
class Donor:
    birth:Birth
    columns:tuple # (virtual output port,anonymous variable)
    atoms:tuple
    render:Render
    detached:bool=False
    def __post_init__(self):
        C=tuple(self.columns);A=tuple(self.atoms)
        if not C or tuple(sorted(C))!=C or len(C)!=len(set(C))or any(type(i)is not int or not 0<=i<len(self.birth.origins)or type(v)is not int or v<0 for i,v in C):raise ValueError("actual nonempty virtual donor columns")
        J={}
        for _,v in C:J.setdefault(v,len(J))
        virtual=set(J)
        for a in A:
            if not isinstance(a,Atom)or a.field!=0 or any(v in virtual for _,v in a.columns):raise ValueError("actual disjoint residual source atoms")
            for _,v in a.columns:J.setdefault(v,len(J))
        if any(v not in J for v in self.render.variables)or type(self.detached)is not bool:raise ValueError("actual range-restricted renderer")
        object.__setattr__(self,"columns",tuple(sorted((i,J[v])for i,v in C)))
        object.__setattr__(self,"atoms",tuple(Atom(a.field,a.template,tuple((r,J[v])for r,v in a.columns))for a in A))
        object.__setattr__(self,"render",self.render.remap(J))
    @classmethod
    def substitute(cls,birth,recipe,columns,detached=False):
        V={v for _,v in columns};A=[]
        for a in recipe.atoms:
            C=tuple((r,v)for r,v in a.columns if v not in V)
            if C:A.append(Atom(a.field,a.template,C))
        return cls(birth,tuple(sorted(columns)),tuple(A),recipe.render,detached)
    @property
    def arity(self):return 1+max(v for _,v in self.columns) if not self.atoms else 1+max(max(v for _,v in self.columns),max(v for a in self.atoms for _,v in a.columns))
    def validate(self,G,bank):
        self.birth.schema(G,bank)
        # Recipe.validate's renderer range is supplied by both kinds of
        # atoms; check pure raw atom routes and actual operation arity.
        from causal_join_emitter import ref_validate
        for a in self.atoms:
            index(a.template,len(G.templates))
            for r,v in a.columns:ref_validate(r,a.field,bank)
        if self.render.op is not None and bank.ops[index(self.render.op,len(bank.ops))].arity!=len(self.render.variables):raise ValueError("actual declared output operation arity")
    def wire(self,G):
        return self.birth.wire()+u(len(self.columns))+b"".join(u(i)+u(v)for i,v in self.columns)+u(len(self.atoms))+b"".join(a.wire()for a in self.atoms)+self.render.wire(G)+bytes((int(self.detached),))
    @classmethod
    def read(cls,R,G):
        b=Birth.read(R);C=tuple((R.uint(),R.uint())for _ in range(R.uint()));A=tuple(Atom.read(R)for _ in range(R.uint()));r=Render.read(R,G);x=R.raw(1)[0]
        if x>1:raise ValueError("actual detached donor flag")
        return cls(b,C,A,r,bool(x))
    @contextmanager
    def factors(self,V,H=None):
        """Joint birth distribution or independent SAME binding-variable
        marginals; residual raw factors identical. Common integer
        denominator of detached marginal probabilities cancels.
        Raw atom set semantics preserved, positive virtual bag weights."""
        self.validate(V.G,V.bank);L=V.L;A=Arena(L)
        def virtual(H):
            S=tuple(sorted({v for i,v in self.columns}));D={}
            for row,c in H.items():
                E={};ok=True
                for i,v in self.columns:
                    w=row[i]
                    if v in E and E[v]!=w:ok=False;break
                    E[v]=w
                if ok:
                    z=tuple(E[v]for v in S);_increment(D,z,c,L,A,1+len(S)+sum(map(len,z)))
            if not self.detached:return [(S,D)]
            Q=[]
            for i,v in enumerate(S):
                Z={}
                for row,c in D.items():_increment(Z,(row[i],),c,L,A,2+len(row[i]))
                Q.append(((v,),Z))
            return Q
        try:
            if H is None:
                with self.birth.rows(V)as B:T=virtual(B)
            else:T=virtual(H) # owner must bind same actual source birth
            for atom in self.atoms:
                R=tuple(r for r,v in atom.columns);vars=tuple(v for r,v in atom.columns);S=tuple(sorted(set(vars)));D={}
                with V.projected(atom.route,R)as X:
                    for row in X:
                        E={};ok=True
                        for v,w in zip(vars,row):
                            if v in E and E[v]!=w:ok=False;break
                            E[v]=w
                        if ok:
                            z=tuple(E[v]for v in S)
                            if z not in D:A.add(1+len(z)+sum(map(len,z)));D[z]=1
                T.append((S,D))
            yield tuple(T)
        finally:A.close()
    def counts(self,V,target,*,H=None,max_output=None):
        L=V.L
        with self.factors(V,H)as T:
            n=factor_count(T,L);h=0
            if not n:return 0,0
            if self.render.op is None:
                for E in self.render.inverse(target,L):
                    h=add(h,restricted(T,E,None,L),L)
            else:
                for E,c in assignments(T,self.arity,L):
                    if self.render.apply(E,V.bank,L,max_output)==target:h=add(h,c,L)
            if not 0<=h<=n:raise ArithmeticError("actual complete positive virtual query count")
            return n,h
    @contextmanager
    def expert(self,V,*,H=None):
        with self.factors(V,H)as T:
            yield Expert(self,T,V)

def restricted(T,E,partial,L):
    A=Arena(L);Q=[]
    try:
        for S,D in T:
            Z={}
            for row,c in D.items():
                L.charge(1+len(S))
                if all((v not in E or E[v]==w)and(partial is None or v!=partial[0]or w.startswith(partial[1]))for v,w in zip(S,row)):
                    A.add(1);Z[row]=c
            Q.append((S,Z))
        return factor_count(Q,L)
    finally:A.close()

def assignments(T,arity,L):
    D=tuple(H for S,H in T);P=tuple(Pattern(i,S)for i,(S,H)in enumerate(T))
    for E in join(D,P,L):
        c=1
        for S,H in T:c=mul(c,H[tuple(E[v]for v in S)],L)
        yield tuple(E[i]for i in range(arity)),c

class Expert:
    """Exact weighted whole stopped-string law from the same factors.
    Ordinary prefix observer uses exact weighted assignment replay;
    optional trie/restricted inverse is execution only."""
    def __init__(self,D,T,V):self.D=D;self.T=T;self.V=V;self.n=factor_count(T,V.L)
    def prefix(self,p,stop=False):
        L=self.V.L;n=0
        if not self.n:return 0
        if self.D.render.op is None:
            if stop:
                Z=((E,None)for E in self.D.render.inverse(p,L))
            else:
                from query_prefix_count import pref_inverse
                Z=pref_inverse(self.D.render,p,L)
            for E,U in Z:n=add(n,restricted(self.T,E,U,L),L)
            if n>self.n:raise ArithmeticError("actual complete weighted prefix mass")
            return n
        for E,c in assignments(self.T,self.D.arity,L):
            w=self.D.render.apply(E,self.V.bank,L)
            if (w==p if stop else w.startswith(p)):n=add(n,c,L)
        return n
    def next(self,p,y):return self.prefix(p,True)if y==256 else self.prefix(p+bytes((y,)))

@dataclass(frozen=True)
class Model:
    old:bytes # actual accepted whole JQG2 CP
    donor:Donor
    old_weight:int
    new_weight:int
    def __post_init__(self):
        if type(self.old)is not bytes or type(self.old_weight)is not int or type(self.new_weight)is not int or min(self.old_weight,self.new_weight)<1 or gcd(self.old_weight,self.new_weight)!=1:raise ValueError("actual positive primitive stopped-law weights")
    def wire(self,G):return b"JVQ1"+blob(self.old)+blob(self.donor.wire(G))+u(self.old_weight)+u(self.new_weight)
    @classmethod
    def read(cls,w):
        from phase234_query_library import decode
        R=Code(w)
        if R.raw(4)!=b"JVQ1":raise ValueError("actual virtual query model")
        old=R.blob();_,bank,G,_,_=decode(old);z=R.blob();Q=Code(z);d=Donor.read(Q,G);finish(Q,d.wire(G));d.validate(G,bank)
        M=cls(old,d,R.uint(),R.uint());finish(R,M.wire(G));return M
    def target(self,V,q,bx,*,H=None):
        """Actual old complete query mass interval bx owner-bound; empty
        donor transparent old. Target only used in this score call."""
        a,b=bx
        if not 0<a<=b<=1:raise ValueError("actual positive directed old whole-query mass")
        # The owner supplies complete same-source old JQG2 mass; direct
        # whole law uses actual boundary Reader independently.
        n,h=self.donor.counts(V,q,H=H)
        if not n:return a,b
        p=F(h,n);z=self.old_weight+self.new_weight
        return (self.old_weight*a+self.new_weight*p)/z,(self.old_weight*b+self.new_weight*p)/z

def source_substitutions(T,offers,recipes,targets,*,records,full_price=None,physical_cap=None):
    """All source witnessed nonempty subsets of renderer variables with
    virtual-port origin choices, for actual anchored recipes. Every
    compatible inverse split/row, no future data at deployment. Arbitrary
    pure output operation not inverse-solved here: deferred, not excluded.
    targets iterator of (actual frame token,observed raw query bytes),
    owner binds to same complete input tape. No answer."""
    if not T.sealed or type(records)is not int or records<1 or(physical_cap is not None and full_price is None):raise ValueError("actual complete source/physical offer")
    S=T.S;L=T.L;W=T.W;O=tuple(offers);D=tuple(recipes);P=Plan(S,O);A=Arena(L);R={};reason=None;done=0;N=0;arb=sum(x.render.op is not None for x in D)
    targets=iter(targets)
    try:
        B=tuple(Birth.from_offer(S,o)for o in O);A.add(len(B)+P.trie_nodes+len(P.targets))
        for f in T.frames:
            token,q=next(targets)
            if token!=f.token or type(q)is not bytes:raise ValueError("actual same query target")
            C=Arena(L);seen=set()
            try:
                with histograms(P,f.events[:f.prior_n],L,W)as (H,_):
                    for r in D:
                        if r.render.op is not None:continue
                        for E in r.render.inverse(q,L):
                            for b,X in zip(B,H):
                                for row in X:
                                    V=tuple(sorted((v,tuple(i for i,w in enumerate(row)if w==x))for v,x in E.items()))
                                    V=tuple((v,I)for v,I in V if I)
                                    # Each actual variable either remains in
                                    # existing raw recipe or takes ANY
                                    # compatible physical virtual origin.
                                    for choice in product(*(tuple([None])+I for _,I in V)):
                                        W.charge(1+len(V),kind="actual virtual donor substitution witness");L.charge(1+len(V))
                                        cols=tuple((i,v)for (v,_),i in zip(V,choice)if i is not None)
                                        if not cols:continue
                                        x=Donor.substitute(b,r,cols);N+=1
                                        if x in seen:continue
                                        if full_price is not None and physical_cap is not None and full_price(x)>physical_cap:continue
                                        C.add(1+len(x.wire(S.G)));seen.add(x)
                                        if x not in R:
                                            if len(R)>=records:raise Refused("actual virtual donor offer records")
                                            A.add(1+len(x.wire(S.G)));R[x]=0
                                        R[x]+=1
                done+=1
            finally:C.close()
        try:next(targets);raise ValueError("extra target frame")
        except StopIteration:pass
    except StopIteration:raise ValueError("incomplete actual target frame")
    except(Refused,WorkRefused,MemoryError)as e:reason=str(e)or type(e).__name__
    finally:A.close()
    return dict(offers=tuple(sorted(R.items(),key=lambda a:(-a[1],a[0].wire(S.G)))),complete=done==len(T.frames)and not arb,source_complete=done==len(T.frames),arbitrary_renderer_deferred=arb,frames=done,witnesses=N,reason=reason)

class Reader:
    """Portable proper next byte/STOP observer wrapping the actual
    decoded strongest old JQG2 reader. Old state progresses EVERY byte.
    No query input at birth; one exact provider boundary after source
    STOP. Fixed matching old law reserve, empty birth transparent."""
    def __init__(self,cp,L,*,provider_cells=4000000):
        from causal_query_library_online import QueryLibraryReader
        self.cp=bytes(cp);self.M=Model.read(self.cp);self.L=L
        self.old=QueryLibraryReader(self.M.old,L,provider_cells=provider_cells)
        self.old.external+=len(self.cp);self.old.old.R.external=self.old.external
        self.E=None;self.context=None;self.mass=F(0);self.poison=False
    @property
    def phase(self):return self.old.phase
    def _ready(self):
        if self.poison:raise Refused("actual virtual query reader fail-stop")
    def _open(self):
        if self.old.V is None:raise ArithmeticError("actual same completed-source provider boundary")
        self.context=self.M.donor.expert(self.old.V)
        def enter():
            self.E=self.context.__enter__()
            return self.E
        try:self.old.provider(enter)
        except BaseException:
            if self.E is not None:self._close()
            else:self.context=None
            raise
        self.mass=F(self.M.old_weight+(0 if self.E.n else self.M.new_weight))
    def _close(self):
        C=self.context;self.context=None;self.E=None;self.mass=F(0)
        if C is not None:C.__exit__(None,None,None)
    def close(self):
        try:self._close()
        finally:self.old.close();self.poison=True
    def _prefix(self,stop=False,y=None):
        e=self.E
        if e is None or not e.n:return F(0)
        p=bytes(self.old.qprefix)
        h=self.old.provider(lambda:e.prefix(p,stop)if y is None else e.next(p,y))
        return F(self.M.new_weight*h,e.n)
    def probability(self,y):
        self._ready()
        if type(y)is not int or not 0<=y<=256:raise ValueError("actual byte or STOP")
        if self.phase==0:return self.old.probability(y)
        z=self.mass+self._prefix()
        if not z:raise ArithmeticError("positive old whole-query reserve")
        return self.L.q((self.mass*self.old.probability(y)+self._prefix(y=y))/z)
    def law(self):
        self._ready()
        if self.phase==0:return self.old.law()
        z=self.mass+self._prefix();A=self.old.law()
        Q=tuple(self.L.q((self.mass*p+self._prefix(y=y))/z)for y,p in enumerate(A))
        if sum(Q)!=1:raise ArithmeticError("actual proper normalized virtual query row")
        return Q
    def observe(self,y):
        self._ready()
        if type(y)is not int or not 0<=y<=256:raise ValueError("actual byte or STOP")
        try:
            if self.phase==0:
                p=self.old.observe(y)
                if y==256:self._open()
                return p
            b=self.old.probability(y);p=self.probability(y)
            m=self.L.mul(self.mass,b)
            if y==256:self._close()
            if self.old.observe(y)!=b:raise ArithmeticError("actual unchanged old next-symbol observer")
            if y!=256:self.mass=m
            return p
        except BaseException:self.poison=True;raise

@dataclass(frozen=True)
class CountPanel:
    source_token:object
    donors:tuple
    rows:tuple # frame-major (n,h) exact, actual candidate order
    old:tuple # actual owner-supplied directed interval, same row
    complete:bool
    receipt:dict
    reason:object

def count_panel(T,offers,donors,contexts):
    """One shared source birth replay per actual frame; exact full query
    hits and weights for all actual donor recipes (coupled/detached).
    contexts yields (T.frame.token, actual strictly prior View,
    observed query bytes, same actual JQG2 query mass interval);
    caller binds complete View/query/old probability to the actual
    immutable tape and keeps the View alive through yield. On selected
    final CP independently replay Model.target WITHOUT borrowed H.
    No query beyond already observed TRAIN target is used in birth."""
    if not T.sealed:raise ValueError("actual complete source tape")
    O=tuple(offers);D=tuple(donors);S=T.S;L=T.L;P=Plan(S,O);I={Birth.from_offer(S,o):i for i,o in enumerate(O)}
    J=tuple(I[d.birth]for d in D);A=Arena(L);rows=[];old=[];reason=None;R=Counter();contexts=iter(contexts)
    try:
        A.add(len(O)+len(D)+P.trie_nodes+len(P.targets))
        for f in T.frames:
            token,V,q,bx=next(contexts)
            if token!=f.token or V.G.wire()!=S.G.wire()or V.bank.wire()!=S.bank.wire()or V.target_field!=1 or type(q)is not bytes or not 0<bx[0]<=bx[1]<=1:raise ValueError("actual same prior/input/old query frame")
            with histograms(P,f.events[:f.prior_n],L,T.W)as(H,r):
                Z=tuple(d.counts(V,q,H=H[i])for d,i in zip(D,J))
                A.add(1+sum(1+sum(1+(x.bit_length()+7)//8 for x in c)for c in Z));rows.append(Z);old.append(tuple(bx));R.update(r)
        try:next(contexts);raise ValueError("extra context frame")
        except StopIteration:pass
    except StopIteration:raise ValueError("incomplete actual context source")
    except(Refused,WorkRefused,MemoryError)as e:reason=str(e)or type(e).__name__
    finally:
        if hasattr(contexts,"close"):contexts.close()
        A.close()
    return CountPanel(T.source_token,D,tuple(rows),tuple(old),len(rows)==len(T.frames),dict(R,frames=len(rows),candidates=len(D)),reason)

