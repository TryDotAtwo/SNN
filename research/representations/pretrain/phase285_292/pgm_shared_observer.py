"""Exact all-pattern graph observer with Boolean causal query factors.

Given actual terminal graph and transported live key map, integrate
query binding relations into the SAME weighted incidence contraction.
No enumeration of full query-binding Cartesian products. Distinct
query assignment support is Boolean, physical graph multiplicities are
positive numeric; a missing complete binding is distinct from count0.
Immutable shared factor projections and alpha-renamed contraction nodes
are derived state, never new model parameters or CP.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from time import monotonic
from math import prod
from recurrent_answer_trace import Chart as OwnerChart
from recurrent_answer_model import bound_value
from latent_relation_memory import Pattern as JoinPattern,join
from rooted_pattern_contract import Ring,_factor,_insert,_join,_alias
from persistent_incidence_memory import Graph,_residue
from latent_rule_provenance import Arena
from joint_latent_parse import Refused


@dataclass(frozen=True)
class Use:
    id:int
    scope:tuple
@dataclass(frozen=True)
class View:
    scope:tuple
    rows:dict

@dataclass(frozen=True)
class Projection:
    route:int
    alias:object
    groups:tuple # (ordered physical port tuple, actual namespace or None, allowed vertices or None, keep)
    valid:bool=True

def variable_groups(links):
    D=defaultdict(list)
    for v,j in links:D[v].append(j)
    return tuple(sorted(((tuple(sorted(J)),v)for v,J in D.items()),key=lambda q:(q[0],q[1])))

def cap_product(A,cap):
    z=1
    for n in A:
        if not n:return 0
        if z>cap//n:return cap+1
        z*=n
    return z

def canonical(U,S):
    # Sufficient alpha-renaming. Exact ordered factors, incl repeated
    # occurrences, retained. Mere current numerical equality not a memo key.
    V=tuple(sorted(U,key=lambda a:(a.id,a.scope)));D={}
    A=tuple((a.id,tuple(D.setdefault(x,len(D))for x in a.scope))for a in V)
    return ("contract",A,tuple(D[x]for x in S)),V

class Bank:
    def __init__(self,P,G,keys,events,schema,L):
        if not isinstance(G,Graph)or G.spec!=P.spec:raise ValueError("actual same complete direct graph")
        self.P=P;self.G=G;self.L=L;self.R=Ring(L,P.modulus);self.A=Arena(L);self.F=[];self.width=[];self.index={};self.stats=Counter()
        self.vertices={};self.live={};self.keys={};self.rows=defaultdict(list);self.events=defaultdict(list);self.typed=Counter()
        try:
            self.A.add(2*len(G.vertices)+2*len(G.live)+2*len(keys)+len(G.edges)+len(events))
            self.vertices=dict(G.vertices);self.live=dict(G.live);self.keys=dict(keys)
            if any(self.live.get(h)not in self.vertices for h in self.keys.values()):raise ValueError("actual transported addresses")
            for v,t in G.vertices:self.typed[t]+=1
            for (r,p),c in G.edges:L.charge(1+len(p));self.rows[r].append((p,c))
            for e in events:L.charge();self.events[e.route].append(e)
            self.schema=schema
        except BaseException:self.close();raise
    def own(self,key,f,cells):
        if key in self.index:raise AssertionError("actual immutable factor key")
        try:
            self.A.add(cells+1);i=len(self.F)
            self.F.append(f);self.width.append(max((v.bit_length()for v in f.rows.values()),default=0));self.index[key]=i
            self.stats["factors"]+=1;self.stats["factor_rows"]+=len(f.rows);return i
        except BaseException:
            if f not in self.F:f.close()
            raise
    def use(self,i,S):return Use(i,tuple(S))
    def view(self,a):return View(a.scope,self.F[a.id].rows)
    def bind(self,B):
        # Bind.links=(pattern_var,actual query port). Canonicalize
        # only variable names, not actual typed port equality.
        groups=variable_groups(B.links);S=tuple(v for J,v in groups);J=tuple(p for p,v in groups)
        key=("bind",B.route,J);i=self.index.get(key)
        if i is not None:self.stats["binding_factor_hits"]+=1;return self.use(i,S)
        f=_factor(range(len(J)),self.L)
        try:
            Q=self.schema.routes[B.route]
            for e in self.events[B.route]:
                H=[];ok=True
                for p in J:
                    a=[]
                    for j in p:
                        self.L.charge();ns=Q.ports[j].namespace;h=self.keys.get((ns,e.values[j]));v=self.live[h]if h is not None else None;a.append(v)
                    if a[0] is None or any(x!=a[0]for x in a):ok=False;break
                    H.append(a[0])
                if ok:
                    k=tuple(H)
                    if k not in f.rows:f.arena.add(2+len(k));f.rows[k]=1 # Boolean support, not event occurrence weights
            self.stats["binding_factor_builds"]+=1
            i=self.own(key,f,3+sum(1+len(p)for p in J));return self.use(i,S)
        except BaseException:
            if f not in self.F:f.close()
            raise
    def unary(self,vals,v):
        vals=frozenset(vals);key=("unary",vals);i=self.index.get(key)
        if i is None:
            f=_factor((0,),self.L)
            try:
                for x in vals:self.L.charge();_insert(f,(x,),1,self.R)
                i=self.own(key,f,2+len(vals))
            except BaseException:
                if f not in self.F:f.close()
                raise
        return self.use(i,(v,))
    def plan(self,r):
        P=self.P.patterns[r.pattern];B=tuple(self.bind(x)for x in r.bindings)
        if any(not self.F[a.id].rows for a in B):return Plan(r,B,(),(),0,True)
        L=self.L;A=Arena(L);allowed={};degree=Counter();incident=set();U=list(B);c=1
        try:
            # Actual marginal support intersection is a necessary
            # condition, not independence or a completed binding join.
            for a in B:
                degree.update(a.scope)
                for j,v in enumerate(a.scope):
                    Q=set()
                    for row in self.F[a.id].rows:L.charge();Q.add(row[j])
                    if v in allowed:Q.intersection_update(allowed[v])
                    if not Q:return Plan(r,B,(),(),0,True)
                    A.add(len(Q)+1);allowed[v]=frozenset(Q)
            for e in P.edges:
                S={v for j,v in e.links};degree.update(S);incident.update(S)
            for v,t in enumerate(P.types):
                if v in incident:continue
                if v not in allowed:
                    n=len(self.vertices)if t is None else self.typed[t];c=self.R.mul(c,_residue(self.R,n))
                elif t is not None:
                    vals=tuple(x for x in allowed[v]if self.vertices[x]==t)
                    if len(vals)!=len(allowed[v]):U.append(self.unary(vals,v));degree[v]+=1
            G=[]
            for e in P.edges:
                J=variable_groups(tuple((v,j)for j,v in e.links));T=self.G.spec.ports[e.route];valid=True;groups=[];S=[]
                for ports,v in J:
                    typ=P.types[v];t=T[ports[0]]
                    if any(T[j]!=t for j in ports)or typ is not None and typ!=t:valid=False
                    keep=degree[v]>1
                    groups.append((ports,typ,allowed.get(v),keep))
                    if keep:S.append(v)
                G.append((Projection(e.route,e.alias,tuple(groups),valid),tuple(S)))
            return Plan(r,B,tuple(U),tuple(G),c,False)
        finally:A.close()
    def _feed_projection(self,p,f,row,alias=None):
        x,c=row;L=self.L;L.charge(1+sum(len(J)for J,t,V,k in p.groups))
        if not p.valid:return
        if p.alias is not None and (alias if alias is not None else _alias(x))!=p.alias:return
        Q=[]
        for J,t,V,keep in p.groups:
            a=x[J[0]]
            if any(x[j]!=a for j in J)or V is not None and a not in V:return
            if keep:Q.append(a)
        _insert(f,tuple(Q),_residue(self.R,c),self.R)
    def prepare_projections(self,plans):
        D=defaultdict(dict)
        for z in plans:
            for p,s in z.projections:
                if p not in self.index:D[p.route].setdefault(p,None)
        L=self.L
        for r,Q0 in D.items():
            Q=tuple(Q0);rows=self.rows[r];N=len(rows);A=Arena(L);F={}
            try:
                for p in Q:F[p]=_factor(range(sum(k for J,t,V,k in p.groups)),L)
                # Complete route projection batch. Actual allowed values
                # give one necessary anchor per restricted projection.
                # First account for the exact quote prep; avoid doing
                # it when even the optimistic visit savings cannot pay.
                options={p:tuple((j,V)for J,t,V,k in p.groups if V is not None for j in J)for p in Q if p.valid}
                restrict=tuple(p for p,O in options.items()if O)
                columns=tuple(sorted({j for p in restrict for j,V in options[p]}))
                direct=N*sum(p.valid for p in Q);grouped=False;anchors={};free=[]
                # Hist prep + at least one full route pass vs direct
                # actual edge/descriptor test count. Named visit metric,
                # not an asserted Python wall-time inequality.
                if restrict and N*(len(columns)+1)<direct:
                    freq={j:Counter()for j in columns}
                    for x,c in rows:
                        for j in columns:
                            L.charge();v=x[j]
                            if v not in freq[j]:A.add(3)
                            freq[j][v]+=1
                    cand=0;entry=0
                    for p,O in options.items():
                        if not O:free.append(p);continue
                        q=[]
                        for j,V in O:
                            L.charge(len(V));q.append((sum(freq[j][v]for v in V),len(V),j,V))
                        n,_,j,V=min(q,key=lambda z:z[:3]);anchors[p]=(j,V);cand+=n;entry+=len(V)
                    J={j for j,V in anchors.values()}
                    full=N*len(columns)+entry+N*(len(J)+len(free))+cand
                    grouped=full<direct
                    self.stats["anchor_quote_visits"]+=N*len(columns)
                if grouped:
                    post=defaultdict(lambda:defaultdict(list))
                    for p,(j,V)in anchors.items():
                        for v in V:A.add(2);post[j][v].append(p)
                    for row in rows:
                        x,c=row;alias=_alias(x)if any(p.alias is not None for p in Q)else None
                        for p in free:self._feed_projection(p,F[p],row,alias);self.stats["projection_row_visits"]+=1
                        for j,D0 in post.items():
                            L.charge()
                            for p in D0.get(x[j],()):self._feed_projection(p,F[p],row,alias);self.stats["projection_row_visits"]+=1
                    self.stats["grouped_routes"]+=1
                else:
                    # Single route scan shared across full projections.
                    # No per-pattern graph rebuild or repeated raw parse.
                    V=tuple(p for p in Q if p.valid);has_alias=any(p.alias is not None for p in V)
                    for row in rows:
                        alias=_alias(row[0])if has_alias else None
                        for p in V:self._feed_projection(p,F[p],row,alias);self.stats["projection_row_visits"]+=1
                    self.stats["direct_routes"]+=1
                self.stats["route_rows"]+=N
                for p in Q:
                    f=F[p];n=5+(len(p.alias)if p.alias is not None else 0)+sum(3+len(J)+(len(V)if V is not None else 0)for J,t,V,k in p.groups)
                    self.own(p,f,n)
            finally:
                for f in F.values():
                    if f not in self.F:f.close()
                A.close()
    def contract(self,U,S):
        key,V=canonical(U,S);i=self.index.get(key)
        if i is not None:self.stats["contraction_hits"]+=1;return self.use(i,S)
        f=_join(tuple(self.view(a)for a in V),tuple(S),self.R)
        try:
            self.stats["contractions"]+=1;i=self.own(key,f,3+sum(2+len(a.scope)for a in V)+len(S));return self.use(i,S)
        except BaseException:
            if f not in self.F:f.close()
            raise
    def exists(self,B):
        if not B:return True
        key,V=canonical(B,());k=("exists",key)
        if k in self.index:return bool(self.F[self.index[k]].rows)
        D=tuple(self.F[a.id].rows for a in V);Q=tuple(JoinPattern(i,a.scope)for i,a in enumerate(V));w=join(D,Q,self.L)
        try:z=next(w,None)is not None
        finally:w.close()
        # Nonempty support can be decided independently of modulus.
        f=_factor((),self.L)
        try:
            if z:f.arena.add(2);f.rows[()]=1
            self.own(k,f,3+sum(2+len(a.scope)for a in V));return z
        except BaseException:
            if f not in self.F:f.close()
            raise
    def _scalar(self,U):
        U=list(U);L=self.L
        # Exact sparse elimination; private output tables reused by
        # alpha-equivalent subcontracts. Bound from ACTUAL row supports.
        while True:
            vars=tuple(sorted({v for a in U for v in a.scope}))
            if not vars:break
            offers=[];cap=max(0,L.cells-L.live)
            for v in vars:
                I=tuple(i for i,a in enumerate(U)if v in a.scope);Q=tuple(U[i]for i in I);S=tuple(sorted({x for a in Q for x in a.scope}-{v}));key,_=canonical(Q,S)
                # Upper row count product (possibly much larger than
                # actual natural join); weight limb term from actual
                # resource cap, otherwise do not promise a bound.
                n=cap_product((len(self.F[a.id].rows)for a in Q),cap)
                # Actual arithmetic count width upper: each possible
                # joined assignment contributes a product of at most
                # these factor maxima, and there are <=product(rows).
                if n<=cap:
                    bit=n.bit_length()+sum(self.width[a.id]for a in Q)
                    if self.P.modulus is not None:bit=min(bit,(self.P.modulus-1).bit_length())
                    if L.bits is not None:bit=min(bit,L.bits)
                    b=cap_product((n,1+len(S)+(bit+7)//8),cap)
                else:b=cap+1
                reused=key in self.index
                offers.append((not reused,b,len(S),v,I,S,Q));L.charge(1+len(I)+len(S))
            a=min(offers,key=lambda q:q[:4]);reused=not a[0];b=a[1];I,S,Q=a[4:]
            if not reused and b>cap:break
            # Single scalar full component also valid; avoid pointless
            # VE on the whole final bucket, use same cached contract.
            w=self.contract(Q,S)
            for i in reversed(I):U.pop(i)
            U.append(w)
            if not self.F[w.id].rows:return 0
        q=self.contract(tuple(U),());return self.F[q.id].rows.get((),0)
    def evaluate(self,z):
        if z.no_binding:return None
        U=list(z.uses)+[self.use(self.index[p],S)for p,S in z.projections]
        if not z.scalar or any(not self.F[a.id].rows for a in U):
            return 0 if self.exists(z.bindings)else None
        # Disconnected variable incidence components factor as exact
        # scalar products. This is algebraic, not probabilistic
        # independence of observed events or graph occurrences.
        post=defaultdict(list)
        for i,a in enumerate(U):
            for v in a.scope:post[v].append(i)
        unseen=set(range(len(U)));n=z.scalar
        while unseen:
            i=unseen.pop();Q=[i];seen_vars=set()
            for j in Q:
                for v in U[j].scope:
                    self.L.charge()
                    if v in seen_vars:continue
                    seen_vars.add(v)
                    for k in post[v]:
                        self.L.charge()
                        if k in unseen:unseen.remove(k);Q.append(k)
            self.stats["components"]+=1
            n=self.R.mul(n,self._scalar(tuple(U[j]for j in Q)))
            if not n:break
        return n if n or self.exists(z.bindings)else None
    def close(self):
        for f in self.F:f.close()
        self.F.clear();self.width.clear();self.index.clear();self.rows.clear();self.events.clear();self.vertices.clear();self.live.clear();self.keys.clear();self.A.close()

@dataclass(frozen=True)
class Plan:
    read:object
    bindings:tuple
    uses:tuple
    projections:tuple
    scalar:int
    no_binding:bool
    @property
    def cells(self):
        return 6+sum(2+len(a.scope)for a in self.bindings+self.uses)+sum(5+len(S)+sum(3+len(J)+(len(V)if V is not None else 0)for J,t,V,k in p.groups)for p,S in self.projections)

def raw_counts(P,G,reads,L,*,events,keys,schema,route="auto"):
    """Same actual complete source, same typed graph and live aliases.
    On optional named refusal release all derived factors and finish
    exact owner observer; no causal source replay or partial result.
    """
    if route not in ("auto","owner","shared"):raise ValueError("actual observer route")
    R=tuple(reads);E=tuple(events);K=dict(keys);out=[];stats=Counter();B=None;A=Arena(L);t=monotonic()
    try:
        if route!="owner":
            try:
                B=Bank(P,G,K,E,schema,L);Q=[]
                for r in R:
                    z=B.plan(r);A.add(z.cells);Q.append(z)
                B.prepare_projections(Q)
                for z in Q:
                    out.append(B.evaluate(z));stats["completed_shared"]+=1
                stats.update(B.stats)
            except Refused:
                if route=="shared":raise
                if B is not None:stats.update(B.stats)
                stats["shared_refusals"]+=1
            finally:
                A.close()
                if B is not None:B.close()
        for r in R[len(out):]:
            n=bound_value(P,G,r,L,E,K,schema)if r.bindings else P.observe(G,r.pattern,L)
            out.append(n);stats["owner_readouts"]+=1
        return tuple(out),dict(stats,seconds=monotonic()-t)
    finally:A.close()

class SharedChart(OwnerChart):
    """Actual Chart-compatible same-source observer adapter. Owner
    chronological event/snapshot/dirty replay retained unchanged.
    """
    def run(self,K,reads,*,observer=None):
        if observer is not None:return super().run(K,reads,observer=observer)
        S=Counter()
        def read(K,snap,f,A,L):
            if snap.token!=f.token or not 0<=snap.n<=len(f.events):raise ValueError("actual complete terminal source")
            z,t=raw_counts(K.program,snap.state,A,L,events=f.events[:snap.n],keys=snap.keys,schema=K.schema)
            S.update({k:v for k,v in t.items()if type(v)is int});S["observer_seconds"]+=t["seconds"]
            return tuple(r.apply(n)for r,n in zip(A,z))
        # Structural virtual-route spec change invalidates old direct
        # snapshot contract even if physical template IDs unchanged.
        if K.program.spec!=self.K.program.spec:
            with OwnerChart(self.T,K,prior_only=self.prior_only,checkpoints=False)as C:R=C.run(K,reads,observer=read)
            return type(R)(self,K,R.reads,R.rows,R.prior_only,dict(R.stats,shared_observer=dict(S)))
        R=super().run(K,reads,observer=read)
        return type(R)(R.owner,R.K,R.reads,R.rows,R.prior_only,dict(R.stats,shared_observer=dict(S)))

