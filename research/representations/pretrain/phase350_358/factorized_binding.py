"""Exact weighted relational binding on the owner's immutable PGM world.

Arbitrary finite typed Pattern, repeated links/roots, fixed live anchors,
live-only selected outputs. Shared sparse edge projections, positive
variable elimination and ordered streaming fallback. COUNT weights are
actual edge-occurrence multiplicities. DISTINCT is support over projected
bindings, not full witness count. No token/raw IO, no execution.

A prepared Plan can enumerate or deterministically unrank one caller
ticket. No entropy or graph mutation here. A refusal after a ticket was
chosen is not a licence to switch ticket ordering/redraw. Owner decides
all-world stochastic branch normalization and transaction commit.
"""
from dataclasses import dataclass
from contextlib import contextmanager
from time import monotonic
from rooted_pattern_contract import Pattern,Ring,_factor,_insert,_alias
from persistent_incidence_memory import Graph
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

def _nat(x):
    if type(x)is not int or x<0:raise ValueError("actual nonnegative ID/weight")
    return x

def _limbs(L,x):
    if L.bits is not None and x.bit_length()>L.bits:raise Refused("binding integer limbs")
    return x

def _mul(R,a,b):return R.mul(a,b)
def _add(R,a,b):return R.add(a,b)

def _lb(A,x,p,l,h,L,right=False):
    while l<h:
        m=(l+h)//2;L.charge()
        z=A[m][p]
        if z<x or right and z==x:l=m+1
        else:h=m
    return l

def _range_route(G,j,L):
    def find(x):
        l=0;h=len(G.edges)
        while l<h:
            m=(l+h)//2;L.charge()
            if G.edges[m][0][0]<x:l=m+1
            else:h=m
        return l
    return find(j),find(j+1)

@dataclass
class Handle:
    scope:tuple
    rows:dict
    release:object
    def close(self):
        f=self.release
        if f is not None:self.release=None;f()

@dataclass
class CacheEntry:
    factor:object
    pin:int=0

class Index:
    """One immutable actual Graph (not a fingerprint). Cache is optional
    auxiliary evidence; never shares across an unverified state version.
    Owner may use one Index for many actually selected patterns/choices.
    Caller retains Graph/input and owns physical RSS/allocator watchdog."""
    def __init__(self,G,L,*,cache_cells=0,owner_certified=False):
        if not isinstance(G,Graph)or not owner_certified:raise ValueError("actual immutable graph")
        _nat(cache_cells);self.G=G;self.L=L;self.cap=cache_cells
        self.A=Arena(L);self.cache={};self.live=0;self.leases=0;self.closed=False
        self.builds=self.hits=self.scanned=0
        try:
            self.A.add(2*len(G.vertices)+4*len(G.live))
            self.V=dict(G.vertices);self.B=dict(G.live);self.I={v:h for h,v in G.live}
            if len(self.I)!=len(self.B)or any(v not in self.V for v in self.I):
                raise ValueError("actual injective live handle map")
            self.types={}
            # Type counts are exact cardinalities for planning, not dense domains.
            for _,t in G.vertices:L.charge();self.types[t]=self.types.get(t,0)+1
            self.A.add(2*len(self.types))
            self.ltypes={}
            for v in self.I:L.charge();t=self.V[v];self.ltypes[t]=self.ltypes.get(t,0)+1
            self.A.add(2*len(self.ltypes))
        except BaseException:self.A.close();raise
    def close(self):
        if self.closed:return
        if self.leases:raise ValueError("close binding plans first")
        self.shed();self.V.clear();self.B.clear();self.I.clear();self.types.clear();self.ltypes.clear();self.A.close();self.closed=True
    def shed(self):
        for k,e in tuple(self.cache.items()):
            if not e.pin:
                del self.cache[k];self.live-=e.factor.arena.n+1+len(k);e.factor.close();self.A.drop(1+len(k))
    def _release(self,e):
        e.pin-=1
        if e.pin<0:raise AssertionError("binding cache pin")
    def _borrow(self,scope,e):
        e.pin+=1
        try:return Handle(scope,e.factor.rows,lambda:self._release(e))
        except BaseException:e.pin-=1;raise
    def factor(self,key,scope,build):
        """Only identical local typed projection & pretarget bindings share.
        One physical row tuple per key; pattern occurrence factors retain
        their own multiplicative role even when row storage is borrowed."""
        if self.closed:raise ValueError("closed binding index")
        self.L.charge(1+len(key));e=self.cache.get(key)
        if e is not None:self.hits+=1;return self._borrow(scope,e)
        f=build();self.builds+=1
        try:
            # No estimated hit probabilities. Caller supplies a cache offer;
            # each actual allocation, including metadata, is admitted.
            n=f.arena.n;meta=1+len(key)
            if n+meta<=self.cap-self.live and meta<=self.L.cells-self.L.live:
                self.A.add(meta);e=CacheEntry(f)
                try:
                    R=self._borrow(scope,e)
                    try:self.cache[key]=e
                    except BaseException:R.close();raise
                except BaseException:self.A.drop(meta);raise
                self.live+=n+meta
                return R
            return Handle(scope,f.rows,f.close)
        except BaseException:f.close();raise
    def count_domain(self,t,live):
        return len(self.I)if live and t is None else len(self.V)if t is None else (self.ltypes if live else self.types).get(t,0)
    def plan(self,P,bindings=(),roots=None,*,identity_roots=None,distinct=False,weights=(),mode="auto",consumer="draw"):
        if self.closed:raise ValueError("closed binding index")
        return Plan(self,P,bindings,roots,identity_roots=identity_roots,distinct=distinct,weights=weights,mode=mode,consumer=consumer)

def _bound_specs(I,P,D,R,distinct):
    """Local alpha-normalized projection recipes. Bound vars removed only
    after actual equality/type checks; owner internal sealed vertices can
    witness nuisance variables, never returned as selected handles."""
    L=I.L;G=I.G;incident=set();out=[]
    def edge(e):
        V=tuple(sorted(set(v for _,v in e.links)));incident.update(V);local={v:i for i,v in enumerate(V)}
        links=tuple((j,local[v])for j,v in e.links)
        attrs=tuple((P.types[v],v in R,D.get(v))for v in V)
        S=tuple(v for v in V if v not in D)
        key=("edge",e.route,e.alias,links,attrs,distinct)
        def build():
            F=_factor(tuple(range(len(S))),L);ring=Ring(L)
            try:
                a,b=_range_route(G,e.route,L)
                for t in range(a,b):
                    (_,p),c=G.edges[t];I.scanned+=1;L.charge(1+len(links)+(len(p)if e.alias is not None else 0))
                    if e.alias is not None and _alias(p)!=e.alias:continue
                    A=[None]*len(V);ok=True
                    for j,v in links:
                        z=p[j];typ,live,fix=attrs[v]
                        if (fix is not None and z!=fix)or(typ is not None and I.V[z]!=typ)or(live and z not in I.I)or(A[v]is not None and A[v]!=z):
                            ok=False;break
                        A[v]=z
                    if not ok:continue
                    k=tuple(A[i]for i,v in enumerate(V)if v not in D)
                    if distinct:
                        if k not in F.rows:_insert(F,k,1,ring)
                    else:_insert(F,k,c,ring)
                return F
            except BaseException:F.close();raise
        return I.factor(key,S,build)
    def domain(v):
        typ,live,fix=P.types[v],v in R,D.get(v);S=()if v in D else(v,)
        key=("domain",typ,live,fix,distinct)
        def build():
            F=_factor(tuple(range(len(S))),L);ring=Ring(L)
            try:
                vals=(fix,)if fix is not None else (I.I if live else I.V)
                for z in vals:
                    L.charge()
                    if (typ is None or I.V[z]==typ)and(not live or z in I.I):
                        _insert(F,()if fix is not None else(z,),1,ring)
                return F
            except BaseException:F.close();raise
        return I.factor(key,S,build)
    def keep(f):
        try:out.append(f)
        except BaseException:f.close();raise
    try:
        for e in P.edges:keep(edge(e))
        for v in range(len(P.types)):
            if v not in incident:keep(domain(v))
        return out
    except BaseException:
        for f in out:f.close()
        raise

@dataclass(frozen=True)
class Weight:
    """Actual finite positive renderer/selector factor on identity
    variables. Rows use ACTUAL live handles in scope order. Missing
    rows have weight0. Caller-owned immutable source; not independent
    latent choices. Common rational scale belongs outside this factor."""
    scope:tuple
    rows:object

def _weight(I,P,D,identity,W):
    if not isinstance(W,Weight)or type(W.scope)is not tuple or tuple(sorted(set(W.scope)))!=W.scope or not set(W.scope)<=set(identity):
        raise ValueError("actual positive identity factor scope")
    S=tuple(v for v in W.scope if v not in D);F=_factor(S,I.L);R=Ring(I.L)
    try:
        for k,n in W.rows.items():
            if type(k)is not tuple or len(k)!=len(W.scope)or type(n)is not int or n<=0:
                raise ValueError("actual positive identity factor row")
            I.L.charge(1+len(k))
            if any(type(h)is not int or h not in I.B for h in k):raise ValueError("actual live identity factor row")
            a=tuple(I.B[h]for h in k)
            if any(v in D and D[v]!=x or P.types[v] is not None and I.V[x]!=P.types[v]for v,x in zip(W.scope,a)):continue
            z=tuple(x for v,x in zip(W.scope,a)if v not in D)
            if z in F.rows:raise ValueError("actual unique bound identity row")
            _insert(F,z,n,R)
        return _handle(F)
    except BaseException:F.close();raise

def _support(f,L):
    B=_factor(f.scope,L);R=Ring(L)
    try:
        for k in f.rows:L.charge();_insert(B,k,1,R)
        return _handle(B)
    except BaseException:B.close();raise

@dataclass
class View:
    positions:tuple
    keys:tuple
    weights:tuple

class Join:
    """Ordered exact sparse trie-range intersection. Copies only actual
    projected rows; every source factor occurrence included once, even
    if storage equal. No all-domain Cartesian allocation. Existence can
    skip remaining hidden branches after first witness for each root."""
    def __init__(self,F,order,L):
        self.L=L;self.F=tuple(F);self.order=tuple(order);self.A=Arena(L);self.closed=False
        if len(set(order))!=len(order)or set(order)!={x for f in F for x in f.scope}:
            raise ValueError("actual complete join order")
        self.R=Ring(L);self.views=[];self.inc=[[]for _ in order];storage={};self.scalar=1;self.empty=False
        pos={v:i for i,v in enumerate(order)}
        try:
            self.A.add(4*len(order)+4*len(F))
            for f in F:
                if not f.rows:self.empty=True;continue
                if not f.scope:self.scalar=_mul(self.R,self.scalar,f.rows[()]);continue
                seq=tuple(sorted(range(len(f.scope)),key=lambda j:pos[f.scope[j]]))
                P=tuple(pos[f.scope[j]]for j in seq);n=len(f.rows);d=len(seq)
                sk=(id(f.rows),seq);keys=storage.get(sk);self.A.add(3*d)
                if keys is None:
                    # Sorted tuple, values and source-to-sorted scratch may coexist.
                    self.A.add(n*(d+5)+2+d)
                    L.charge(n*(1+d+max(1,n.bit_length())))
                    rows=sorted((tuple(k[j]for j in seq),w)for k,w in f.rows.items())
                    keys=tuple(k for k,w in rows),tuple(w for k,w in rows);storage[sk]=keys
                    del rows
                V=View(P,*keys);r=len(self.views);self.views.append(V)
                for j,p in enumerate(P):self.inc[p].append((r,j))
            self.A.add(sum(2*len(x)for x in self.inc)+2*len(self.views))
        except BaseException:self.close();raise
    def close(self):
        if self.closed:return
        self.closed=True;self.views.clear();self.inc.clear();self.A.close()
    def assignments(self,*,boolean=False,exists_after=None):
        if self.closed:raise ValueError("closed sparse join")
        if exists_after is not None and(not boolean or type(exists_after)is not int or not 0<=exists_after<=len(self.order)):
            raise ValueError("actual root-first existence cut")
        if self.empty:return
        L=self.L;R=self.R;D=len(self.order);V=self.views
        if not D:yield (),1 if boolean else self.scalar;return
        lo=[0]*len(V);hi=[len(f.keys)for f in V];x=[0]*D;stack=[]
        def restore(frame):
            for r,a,b,j in frame[0]:lo[r]=a;hi[r]=b
        def frame(p):
            A=tuple((r,lo[r],hi[r],j)for r,j in self.inc[p])
            if not A:raise AssertionError("actual factor domain")
            L.charge(len(A))
            h=min(A,key=lambda z:z[2]-z[1]);return[A,h,h[1]]
        def choose(f):
            restore(f);A,h,k=f;r,a,b,j=h;K=V[r].keys
            while k<b:
                y=K[k][j];k=_lb(K,y,j,k,b,L,True);f[2]=k;ok=True;nexts=[]
                for s,c,d,i in A:
                    W=V[s].keys
                    u=_lb(W,y,i,c,d,L);v=_lb(W,y,i,u,d,L,True)
                    if u==v:ok=False;break
                    nexts.append((s,u,v))
                if ok:
                    for s,u,v in nexts:lo[s]=u;hi[s]=v
                    return y
            return None
        # Frame scratch is bounded by total incidences plus one assignment.
        self.A.add(4*sum(len(z)for z in self.inc)+D)
        try:
            stack.append(frame(0))
            while stack:
                p=len(stack)-1;v=choose(stack[-1])
                if v is None:
                    restore(stack.pop());continue
                x[p]=v;L.charge()
                if p+1<D:stack.append(frame(p+1));continue
                w=1 if boolean else self.scalar
                if not boolean:
                    for i,f in enumerate(V):
                        if hi[i]!=lo[i]+1:raise AssertionError("actual full factor key")
                        w=_mul(R,w,f.weights[lo[i]])
                yield tuple(x),w
                if exists_after is not None:
                    while len(stack)>exists_after:restore(stack.pop())
        finally:self.A.drop(4*sum(len(z)for z in self.inc)+D)

def _project(F,S,L,boolean):
    B=_factor(S,L);R=Ring(L)
    try:
        if len(F)==1:
            f=F[0];positions=tuple(f.scope.index(v)for v in S)
            for a,w in f.rows.items():
                L.charge(1+len(positions));k=tuple(a[j]for j in positions)
                if not boolean or k not in B.rows:_insert(B,k,1 if boolean else w,R)
            return B
        scope={v for f in F for v in f.scope};order=tuple(S)+tuple(sorted(scope-set(S)))
        J=Join(F,order,L)
        try:
            for a,w in J.assignments(boolean=boolean,exists_after=len(S)if boolean else None):
                _insert(B,a[:len(S)],w,R)
        finally:J.close()
        return B
    except BaseException:B.close();raise

def _handle(F):return Handle(F.scope,F.rows,F.close)

def _satprod(X,cap):
    n=1
    for x in X:
        if not x:return 0
        if n>cap//x:return cap+1
        n*=x
    return n

def _offer(F,V,cap,L):
    """Actual support product and per-column projection cardinality
    overbound. No assumed independence/average selectivity. Admission
    may be conservative; general ordered stream remains available."""
    a=[]
    for v in V:
        I=tuple(i for i,f in enumerate(F)if v in f.scope)
        if not I:raise AssertionError("actual variable domain")
        S=tuple(sorted({x for i in I for x in F[i].scope}-{v}))
        # factor row counts bound its distinct projection per variable
        n=min(_satprod((len(F[i].rows)for i in I),cap),
              _satprod((min(len(F[i].rows)for i in I if x in F[i].scope)for x in S),cap))
        # One output row costs scope+metadata+at least one count cell;
        # counts may grow, dynamic Arena admission still applies.
        q=min(cap+1,n*(len(S)+2))
        L.charge(1+len(I)+len(S));a.append((q,len(S),v,I,S))
    return min(a)if a else None

@dataclass
class Step:
    var:int
    factors:tuple
    result:Handle

class Plan:
    """Immutable actual binding question. Hidden Boolean elimination
    for DISTINCT precedes numeric root counting, so nuisance witnesses
    never bias a distinct binding. Partial successful eliminations are
    safe same-law fallback; failed scratch never published."""
    def __init__(self,I,P,bindings,roots,*,identity_roots,distinct,weights,mode,consumer):
        if not isinstance(P,Pattern)or type(distinct)is not bool or mode not in("auto","stream","factor")or consumer not in("draw","project","enumerate"):
            raise ValueError("actual binding request")
        I.G.spec.check_pattern(P);self.I=I;self.L=I.L;self.R=Ring(self.L);self.A=Arena(self.L)
        self.P=P;self.distinct=distinct;self.mode=mode;self.consumer=consumer;self.roots=P.roots if roots is None else tuple(roots)
        self.identity=self.roots if identity_roots is None else tuple(identity_roots)
        if any(type(v)is not int or not 0<=v<len(P.types)for v in self.roots+self.identity)or not set(self.roots)<=set(self.identity):raise ValueError("actual selected/identity variables")
        D={};self.conflict=False
        for v,h in bindings.items()if isinstance(bindings,dict)else bindings:
            if type(v)is not int or not 0<=v<len(P.types)or type(h)is not int or h not in I.B:raise ValueError("actual fixed live handle")
            z=I.B[h]
            if v in D and D[v]!=z:self.conflict=True
            D[v]=z
        self.D=D;self.O=tuple(sorted(set(self.roots)-set(D)));self.F=[];self.numeric=[];self.steps=[];self.added=[];self.closed=False
        self.boolean=distinct
        self.omitted=tuple(sorted(set(self.identity)-set(D)-set(self.O)))if distinct else ()
        self.hidden=set(range(len(P.types)))-set(D)-set(self.identity if distinct else self.O)
        self.total=None;self.route="stream";self.eliminated=[]
        I.leases+=1
        try:
            self.A.add(len(P.types)+len(self.roots)+len(self.identity)+2*len(D))
            if self.conflict:self.total=0;return
            self.F=_bound_specs(I,P,D,set(self.identity),distinct)
            for W in weights:
                f=_weight(I,P,D,self.identity,W)
                try:
                    if distinct:
                        # Only its support participates in existential
                        # nuisance elimination; numerical path weights
                        # apply ONCE per distinct full identity later.
                        self.numeric.append(f)
                        b=_support(f,self.L)
                        try:self.F.append(b)
                        except BaseException:b.close();raise
                    else:self.F.append(f)
                except BaseException:
                    if not any(x is f for x in self.numeric+self.F):f.close()
                    raise
            if mode!="stream":self._hidden()
            if consumer!="enumerate":
                if not self.hidden and not self.omitted and mode!="stream":self._root_plan()
                if self.total is None:self.total=self._stream_total()
        except BaseException:self.close();raise
    def close(self):
        if self.closed:return
        self.closed=True
        for f in self.added:f.close()
        for f in self.F:f.close()
        for f in self.numeric:f.close()
        self.added.clear();self.F.clear();self.numeric.clear();self.steps.clear();self.A.close();self.I.leases-=1
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def _hidden(self):
        L=self.L
        while True:
            if not self.hidden:
                if not self.boolean:break
                F=self.F+self.numeric;self.F=F;self.numeric=[]
                self.boolean=False;self.hidden=set(self.omitted);self.omitted=()
                if not self.hidden:break
            cap=max(0,L.cells-L.live);q,_,v,I,S=_offer(self.F,self.hidden,cap,L)
            if q>cap and self.mode=="auto":break
            try:B=_handle(_project(tuple(self.F[i]for i in I),S,L,self.boolean))
            except Refused:
                self.I.shed();break
            # Complete factor replaces precisely its bucket.
            try:F=[f for j,f in enumerate(self.F)if j not in I]+[B]
            except BaseException:B.close();raise
            old=self.F;self.F=F
            for j in I:old[j].close()
            self.hidden.remove(v);self.eliminated.append(v)
    def _root_plan(self):
        L=self.L;F=list(self.F);V=set(self.O);new=[];steps=[]
        try:
            while V:
                cap=max(0,L.cells-L.live);q,_,v,I,S=_offer(F,V,cap,L)
                if q>cap and self.mode=="auto":raise Refused("optional root conditional width")
                bucket=tuple(F[i]for i in I);B=_handle(_project(bucket,S,L,False))
                try:new.append(B)
                except BaseException:B.close();raise
                if self.consumer=="draw":steps.append(Step(v,bucket,B))
                else:
                    for f in bucket:
                        for k,z0 in enumerate(new):
                            if z0 is f:new.pop(k).close();break
                F=[f for j,f in enumerate(F)if j not in I]+[B];V.remove(v)
            z=1
            for f in F:
                if f.scope:raise AssertionError("actual scalar root residual")
                z=_mul(self.R,z,f.rows.get((),0))
            self.total=z
            if self.consumer=="draw":self.added=new;self.steps=steps;self.route="conditional"
            else:
                for f in new:f.close()
                self.route="factor-total-stream"
        except Refused:
            for f in new:f.close()
            self.I.shed()
        except BaseException:
            for f in new:f.close()
            raise
    def _check(self):
        if self.closed:raise ValueError("closed binding question")
    def _groups(self):
        self._check()
        if self.conflict:return
        order=self.O+self.omitted+tuple(sorted(self.hidden));J=Join(self.F,order,self.L);R=self.R;k=len(self.O)
        pos={v:i for i,v in enumerate(order)}
        try:
            old=None;c=0
            for a,w in J.assignments(boolean=self.boolean,exists_after=k+len(self.omitted)if self.boolean else None):
                if self.boolean:
                    for f in self.numeric:
                        self.L.charge(1+len(f.scope));w=_mul(R,w,f.rows.get(tuple(a[pos[v]]for v in f.scope),0))
                    if not w:raise AssertionError("actual retained identity support")
                v=a[:k]
                if old is not None and v!=old:yield old,c;c=0
                old=v;c=_add(R,c,w)
            if old is not None:yield old,c
        finally:J.close()
    def _stream_total(self):
        z=0
        for a,w in self._groups():z=_add(self.R,z,w)
        return z
    def _handles(self,a):
        D=dict(self.D);D.update(zip(self.O,a))
        return tuple(self.I.I[D[v]]for v in self.roots)
    def rows(self):
        """Complete on exhaustion only. No stochastic branch commit until
        all rows needed by owner have been consumed, normalized by total."""
        self._check()
        if self.total==0:return
        for a,w in self._groups():yield self._handles(a),w
    def _conditional(self,S,D):
        # Every input factor contains v; all other slots are fixed.
        v=S.var;L=self.L;R=self.R
        m=min(S.factors,key=lambda f:len(f.rows));p=m.scope.index(v)
        other=tuple((j,D[x])for j,x in enumerate(m.scope)if x!=v)
        try:
            for k in m.rows: # unique v at fixed other slots
                L.charge(1+len(other))
                if any(k[j]!=x for j,x in other):continue
                x=k[p];D[v]=x;w=1
                for f in S.factors:
                    L.charge(1+len(f.scope));w=_mul(R,w,f.rows.get(tuple(D[j]for j in f.scope),0))
                    if not w:break
                if w:yield x,w
        finally:D.pop(v,None)
    def unrank(self,ticket):
        """One caller ticket 0<=t<total. Conditional route has fixed
        reverse-elimination ordering (not necessarily stream lex order).
        Exact integer mass factorization, no randomness inside."""
        self._check()
        if self.total is None or type(ticket)is not int or not 0<=ticket<self.total:raise ValueError("actual binding ticket")
        if self.route!="conditional":
            for a,w in self._groups():
                if ticket<w:return self._handles(a)
                ticket-=w
            raise AssertionError("complete binding total")
        D={};mass=self.total
        for S in reversed(self.steps):
            self.L.charge(1+len(S.result.scope));z=S.result.rows.get(tuple(D[j]for j in S.result.scope),0)
            if not z or mass%z:raise AssertionError("actual bucket scalar factor")
            common=mass//z;found=None
            it=self._conditional(S,D)
            try:
                for v,w in it:
                    n=_mul(self.R,common,w)
                    if ticket<n:found=(v,n);break
                    ticket-=n
            finally:it.close()
            if found is None:raise AssertionError("actual conditional ticket")
            D[S.var],mass=found
        return self._handles(tuple(D[v]for v in self.O))
    def receipt(self):
        return {"route":self.route,"complete_total":self.total is not None,"total_bits":0 if self.total is None else self.total.bit_length(),
                "root_variables":len(self.O),"identity_variables":len(set(self.identity)),"hidden_eliminated":len(self.eliminated),"hidden_streamed":len(self.hidden),"identity_streamed":len(self.omitted),
                "root_steps":len(self.steps),"root_factors":len(self.F),"root_rows":sum(len(f.rows)for f in self.F),
                "projection_builds":self.I.builds,"projection_hits":self.I.hits,"edge_rows_scanned":self.I.scanned}

