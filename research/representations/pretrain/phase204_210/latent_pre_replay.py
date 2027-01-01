"""Actual pre-replay observable residual carrier for declared rule menu.

No full DB posterior/measure expansion. Complete input-only necessary
ground fact inventory -> existing Lineage Boolean roots (all physical
optional rule bits) -> actual causal insert transitions cofactor roots.
Same actual lazy raw event trace, shared choices/positions retained.
Original physical Compiler/RulePool/CP remains scoring authority.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from fractions import Fraction as F
from latent_relation_memory import Program,State,Carrier,Mass,Choice,Write,Port,Pattern,Rule,Query,LITERAL,KEY,CLASS,POSITION,Label,classifier,pattern_types
from latent_relation_observation import Preparation,ObservationPlan,TOP,EMPTY,body_domain,local_domains
from latent_rule_forest import Lineage,logical_view,arithmetic,normalize,ResponsePacket,REFUSALS
from latent_event_trace import RawResolver,LazyCarrier
from latent_fact_forest import fact_cells,pair_cells,insert_only
from joint_latent_parse import Refused,Trie
from exact_span_key_index import Rank,geometry as rank_geometry

@dataclass(frozen=True)
class Geometry:
    """Pure observed-input extent, NOT a generated probability provider."""
    delimiters:tuple

def finite_adapter(original,P,finite):
    if finite is None:return None
    def f(j,t,s):
        a=original.demand.get((j,t));b=P.demand.get((j,t))
        x=frozenset()if a is None else a[0][s];y=frozenset()if b is None else b[0][s]
        # Original actual dispatch direct KEY+CLASS may not equal an
        # arbitrary alternate finite classifier. Preserve actual law.
        return None if KEY in x and KEY not in y and CLASS in y else finite(j,t,s)
    return f

def geometry_fields(T,P):
    A=[]
    for j,w in zip(T.field_ids,T.raw_fields):
        ids=P.G.source_delims if j==0 else P.G.query_delims
        A.append({"j":j,"w":w,"M":Geometry(tuple(P.G.tok.words[k]for k in ids))})
    return tuple(A)

class DomainRefused(Refused):
    def __init__(self,receipt):
        super().__init__("actual relevant base fact domain remains TOP");self.receipt=receipt

def potential_inventory(T,P,B,*,transform=None,lexical=None,finite=None,literal_quotient=True,rank=None):
    """Complete superset of every input ground fact which can be a
    leaf of any proof under ALL declared menu rules and observers.
    Unknown finite domain refuses (never turns TOP into empty).
    Not union-support co-occurrence evidence.
    """
    D=classifier(P,transform,lexical,finite)
    span=None if rank is None else lambda f,j,t,s,i,q:Label(rank.span(f,i,q))
    Q=ObservationPlan(P,geometry_fields(T,P),B,D,transform,lexical,
                      build_dfas=False,share_support=False,retain_literals=literal_quotient,
                      lazy_ground=True,span_labels=span)
    if not Q.ground_ready:
        unknown_atoms=unknown_vars=0;unknown_preds=set();bodies=tuple(q.body for q in P.queries)+tuple(P.rules[i].body for i in Q.rids);diagnostic=True
        try:
            for body in bodies:
                V=body_domain(body,Q.domains,Q.possible,B)
                if V is None:continue
                for a in body:
                    if not Q.writable[a.pred]:continue
                    X=local_domains(a,V,Q.input_domains[a.pred],B)
                    if X is None:continue
                    n=sum(z is TOP for z in X.values())
                    if n:unknown_atoms+=1;unknown_vars+=n;unknown_preds.add(a.pred)
        except Refused:diagnostic=False
        raise DomainRefused(dict(unknown_base_occurrences=unknown_atoms,unknown_local_variables=unknown_vars,
              unknown_base_predicates=len(unknown_preds),diagnostic_complete=diagnostic,ground_passes=Q.ground_passes,
              unacquired_support_ports=sum(k not in Q.support.cache for k in Q.tasks),
              support_status=dict(Q.support.status),**B.receipt()))
    U=[set()for s in P.sigs];quote=0;rows=0
    bodies=tuple(q.body for q in P.queries)+tuple(P.rules[i].body for i in Q.rids)
    for body in bodies:
        V=body_domain(body,Q.domains,Q.possible,B)
        if V is None:continue
        for a in body:
            p=a.pred
            if not Q.writable[p]:continue
            # Local ground atom, not Cartesian assignment of unrelated
            # variables in the rest of the body. Input column support
            # tightens derived closure domain when available.
            X=local_domains(a,V,Q.input_domains[p],B)
            if X is None:continue
            if any(z is TOP for z in X.values()):raise AssertionError("actual ground readiness changed")
            K=tuple(sorted(X));A=tuple(X[v]for v in K);n=1
            for z in A:n*=len(z)
            q=n*(1+len(K)+len(a.args));B.admit(q,sum(map(len,A)));quote+=n
            hold=sum(map(len,A));B.take(hold)
            try:
                for x in product(*(tuple(sorted(z))for z in A)):
                    B.charge(1+len(K)+len(a.args));E=dict(zip(K,x));r=tuple(E[v]if type(v)is int else v for v in a.args)
                    if r in U[p]:continue
                    B.take(1+len(r)+sum(map(len,r)));U[p].add(r);rows+=1
            finally:B.release(hold)
    # Stronger exact runtime raw whitelist from this certified relevant
    # finite leaf universe. Same projection proof as observation plan:
    # an omitted raw value cannot inhabit any relevant retained fact.
    U=tuple(frozenset(z)for z in U);B.take(len(U))
    if literal_quotient:
        Q.keep_columns=tuple(tuple(frozenset(r[i]for r in U[p])for i in range(len(s)))for p,s in enumerate(P.sigs))
        B.take(sum(len(z)for a in Q.keep_columns for z in a))
        if rank is None:Q._make_dfas()
        else:packed_literal_plans(P,Q,B,rank)
    return U,Q,dict(potential_ground_leaf_row_visits=quote,potential_ground_input_facts=rows,
                    finite_support_ports=Q.support.status.get("finite_ports",0),unknown_ports=Q.support.status.get("unknown_ports",0),
                    literal_quotient_slots=len(Q.literal_plans),ground_passes=Q.ground_passes,
                    unacquired_support_ports=sum(k not in Q.support.cache for k in Q.tasks),support_status=dict(Q.support.status))

def packed_view(LC,T,B,transform,packed):
    """Exact shared identity codec across all actual raw fields.
    Same typed literals everywhere; physical operation/rule identities
    unchanged. Arbitrary transform or CLASS uses direct fallback.
    """
    P=LC.P;K={x for D,b in P.demand.values()for d in D for x in d}
    if packed is not True and packed is not False and packed!="auto":raise ValueError("actual packed domain policy")
    if packed is False or KEY not in K or transform is not None or CLASS in K:return LC,None,{"packed_route":"direct or unsupported exact identity"}
    G=rank_geometry(T.raw_fields);calls=chars=0
    for j,w in zip(T.field_ids,T.raw_fields):
        n=len(w);m=sum(KEY in d for (f,t),(D,b)in P.demand.items()if f==j for d in D)
        calls+=m*(n+1)*(n+2)//2;chars+=m*n*(n+1)*(n+2)//6
    # Conservative geometry priority, not actual sparse-support speed.
    def width(x):return max(1,(max(0,x).bit_length()+6)//7)
    token=1+width(max(map(len,T.raw_fields),default=0))+2*width(max(255,G["raw_bytes"]))
    direct=calls+chars;ranked=G["preparation_named_work"]+calls*(1+token)
    if packed=="auto"and ranked>=direct:return LC,None,{"packed_route":"direct named geometry","direct_span_quote":direct,"rank_span_quote":ranked}
    initial=B.live
    try:
        B.admit(G["preparation_named_work"],G["retained_cells"]+G["construction_extra_cells"]);R=Rank(T.raw_fields,B)
    except (Refused,MemoryError):return LC,None,{"packed_route":"rank resource deferred","direct_span_quote":direct,"rank_span_quote":ranked}
    try:
        cache={}
        def value(x):
            if x not in cache:
                z=R.value(x);B.take(2+len(x)+len(z));cache[x]=z
            return cache[x]
        def atom(a):return Pattern(a.pred,tuple(value(v)if type(v)is bytes and s.kind==0 else v for v,s in zip(a.args,P.sigs[a.pred])))
        C=[]
        for c in P.choices:
            E=tuple(tuple(Write(w.pred,tuple(Port(LITERAL,value(p.argument))if p.kind==LITERAL and s.kind==0 else p for s,p in zip(P.sigs[w.pred],w.ports)),w.mode)for w in a)for a in c.effects)
            C.append(Choice(E,c.tickets,c.share))
        rules=tuple(Rule(atom(r.head),tuple(map(atom,r.body)))for r in LC.R)
        queries=tuple(Query(tuple(map(atom,q.body)),q.project,q.mode)for q in LC.queries)
        X=Program(P.G,P.sigs,C,P.routes,rules,queries)
        from types import SimpleNamespace
        Z=SimpleNamespace(P=X,R=rules,queries=queries,rule_masks=LC.rule_masks,B=LC.B,L=LC.L)
        return Z,R,{"packed_route":"exact shared span rank","direct_span_quote":direct,"rank_span_quote":ranked,
                    "rank_items":G["rank_items"],"rank_literal_cells":len(cache)}
    except (Refused,MemoryError,RecursionError):
        R.close();B.rollback(initial)
        return LC,None,{"packed_route":"rank literal rebind resource deferred","direct_span_quote":direct,"rank_span_quote":ranked}
    except BaseException:R.close();raise

def packed_literal_plans(P,Q,B,rank):
    """Optional exact raw preimages of finite accepted rank keys.
    Only decode actual small whitelist if its entire geometry admits;
    otherwise no raw-copy packed resolver remains exact."""
    for (j,t),(D,block)in P.demand.items():
        c=P.choices[P.B[j,t]]
        for s,V in enumerate(D):
            if KEY not in V or CLASS in V or V&POSITION or any(p.kind==KEY and p.argument==s for p in(c.share or())):continue
            W=set()
            for a,k in zip(c.effects,c.tickets):
                if not k:continue
                for w in a:
                    for i,p in enumerate(w.ports):
                        if p.kind==KEY and p.argument==s:W.update(Q.keep_columns[w.pred][i])
            quote=len(W)*(sum(len(w)+1 for w in rank.fields)+max(map(len,rank.fields),default=0)+1)
            snap=B.live
            try:
                B.admit(quote,0);O={}
                for k in sorted(W):
                    raw=rank.decode(k);B.take(2+len(raw)+len(k));O[raw]=Label(k)
                Q.literal_plans[j,t,s]=(Label(b"\xff"),O)
            except Refused:B.rollback(snap)

def identity_literal_plans(P,Q,B):
    """Direct identity raw-key whitelist without any span scan."""
    from causal_native_package import u
    for (j,t),(D,block)in P.demand.items():
        c=P.choices[P.B[j,t]]
        for s,V in enumerate(D):
            if KEY not in V or CLASS in V or V&POSITION or any(p.kind==KEY and p.argument==s for p in(c.share or())):continue
            W=set();snap=B.live
            try:
                for E,k in zip(c.effects,c.tickets):
                    if not k:continue
                    for w in E:
                        for i,p in enumerate(w.ports):
                            if p.kind==KEY and p.argument==s:W.update(Q.keep_columns[w.pred][i])
                B.take(sum(2+len(w)for w in W));O={w:Label(w)for w in W};i=0
                while True:
                    z=b"\xff"+u(i);B.charge(1+len(z))
                    if z not in W:break
                    i+=1
                Q.literal_plans[j,t,s]=(Label(z),O)
            except Refused:B.rollback(snap)

def correlated_inventory(T,P,B,*,transform,lexical,finite,rank,literal_quotient,filter_support=True):
    from latent_trace_support import inventory
    from types import SimpleNamespace
    U,info=inventory(T,P,B,transform=transform,lexical=lexical,finite=finite,rank=rank,filter_support=filter_support)
    Q=SimpleNamespace(literal_plans={})
    if literal_quotient:
        Q.keep_columns=tuple(tuple(frozenset(r[i]for r in U[p])for i in range(len(s)))for p,s in enumerate(P.sigs))
        B.take(sum(len(z)for a in Q.keep_columns for z in a))
        if rank is not None:packed_literal_plans(P,Q,B,rank)
        elif transform is None:identity_literal_plans(P,Q,B)
    info["literal_quotient_slots"]=len(Q.literal_plans)
    return U,Q,info

def decode_projected_outputs(G,P,rank,B):
    """Rule response signature is original raw bytes, never rank
    coordinate artifacts. Counts need no inversion; sorted actual raw
    tuple output must reorder associated membership roots together."""
    keys=[];roots=[];i=0
    for q,K in zip(G.queries,G.keys):
        X=G.roots[i:i+len(K)];i+=len(K)
        if q.mode==2:
            types=pattern_types(P.sigs,q.body);A=[]
            for k,r in zip(K,X):
                z=tuple(rank.decode(x)if types[v].kind==0 else x for v,x in zip(q.project,k));B.take(2+len(z)+sum(map(len,z)));A.append((z,r))
            A.sort();keys.append(tuple(z for z,r in A));roots.extend(r for z,r in A)
        else:keys.append(K);roots.extend(X)
    if i!=len(G.roots):raise AssertionError("actual packed query response order")
    G.keys=tuple(keys);G.roots=tuple(roots)

class QuotientResolver(RawResolver):
    """Exact actual raw start coarsening for finite literal-preimage
    slots. Only starts which can yield a retained literal need identity;
    every other start has the SAME default label for EVERY possible end.
    No shared key/position slot is offered by ObservationPlan.
    Arbitrary unknown preimage uses original exact lazy resolver.
    """
    def __init__(self,T,P,Q,B,transform=None,lexical=None,finite=None,rank=None):
        super().__init__(T,P,transform,lexical,finite);self.plans=Q.literal_plans;self.starts={};self.lengths={};self.dead=0;self.kept=0;self.rank=rank
        for (j,t,s),(default,O)in self.plans.items():
            self.lengths[j,t,s]=frozenset(map(len,O));B.take(len(self.lengths[j,t,s]))
            for f,w in enumerate(T.raw_fields):
                if T.field_ids[f]!=j:continue
                snap=B.live
                try:
                    # Empty literal occurs at every start, so no start
                    # retirement possible; still map completion labels.
                    if not O:self.starts[f,j,t,s]=False;continue
                    if b""in O:self.starts[f,j,t,s]=None;continue
                    maxlen=max(map(len,O));m=len(w)+1;tmp=sum(len(x)+1 for x in O)
                    W=m*(1+maxlen)+tmp
                    B.admit(W,2*m+tmp);B.take(2*m+tmp)
                    z=bytearray(m);H=Trie(tuple((x,1)for x in O),B)
                    for i in range(m):
                        B.charge();z[i]=next(H.matches(w,i,B),None)is not None
                    self.starts[f,j,t,s]=bytes(z)
                    del z,H;B.release(m+tmp)
                except Refused:
                    B.rollback(snap);self.starts[f,j,t,s]=None
    def event(self,f,e,k,L):
        tag,j=e[:2]
        if tag not in("raw","atom","capture"):return super().event(f,e,k,L)
        t,s=e[2:4];p=(j,t,s);plan=self.plans.get(p)
        if plan is None:
            if self.rank is not None and tag=="capture"and KEY in self.demand(j,t,s):
                i,q=e[-1]
                if k is None or k[:4]!=(f,j,t,s)or type(q)is not int:raise ValueError("actual packed capture association")
                x=k[4]
                if i is not None and i!=x:raise ValueError("actual packed complete span")
                z=Label(self.rank.span(f,x,q));a=e[:4]+(z,(x,q))
                return None,a if self.P.positions else a[:-1]
            return super().event(f,e,k,L)
        default,O=plan;P=self.P;span=e[-1];i,q=span;w=self.T.raw_fields[f]
        if tag in("raw","atom"):
            if k is not None:raise ValueError("actual ordered raw binding")
            if type(i)is not int or not 0<=i<=len(w):raise ValueError("actual capture begin")
            M=self.starts.get((f,j,t,s));dead=M is False or M is not None and not M[i]
            k=(f,j,t,s,-1 if dead else i)
            if dead:self.dead+=1
            else:self.kept+=1
            if tag=="atom":e=e[:4]+(b"",)+e[5:] # installed Program origin only
        else:
            if k is None or k[:4]!=(f,j,t,s)or type(q)is not int or not 0<=q<=len(w):raise ValueError("actual capture end")
            x=k[4]
            if x<0:v=default
            else:
                if not x<=q or i is not None and i!=x:raise ValueError("actual capture span association")
                if q-x not in self.lengths[p]:v=default
                else:L.charge(q-x+1);v=O.get(w[x:q],default)
            # Slots offered by actual Q have no positional or shared
            # KEY/CLASS dependency. All excluded names map outside
            # every possible relevant ground write tuple.
            e=e[:4]+(v,(None,q));k=None
        return k,e if P.positions else e[:-1]

@dataclass(frozen=True)
class ResidualState:
    base:State # facts always empty, actual pending/shared/ordinal
    root:int
    @property
    def cells(self):return self.base.cells+1

@dataclass(frozen=True)
class Absorbed:
    root:int
    @property
    def cells(self):return 1

class Roots:
    """Intern only actually reached canonical Boolean root vectors.
    No full residual-state closure or guessed finite-width code."""
    def __init__(self,G,B):
        self.G=G;self.B=B;self.V=[];self.ids={};self.cache={};self.hits=0
        self.initial=self.put(tuple(G.roots))
    def put(self,R):
        a=self.ids.get(R)
        if a is not None:return a
        self.B.take(3+len(R));a=len(self.V);self.V.append(R);self.ids[R]=a;return a
    def append(self,r,delta):
        A=self.G.ids_for_delta(delta,strict=False)
        if not A:return r
        k=(r,A);q=self.cache.get(k)
        if q is not None:self.hits+=1;return q
        q=self.put(self.G.restrict(self.V[r],present=A))
        # Optional exact memo only if available, never route exclusion.
        if 3+len(A)<=self.B.cells-self.B.live:
            try:self.B.take(3+len(A));self.cache[k]=q
            except Refused:pass
        return q

class ResidualCarrier(Carrier):
    """Actual operation transitions on empty fact sets produce exact
    insert delta. Apply it to every offered rule/query root immediately;
    no full DB distribution or intermediate fact measure DAG."""
    def __init__(self,A,P,G,B,field_ids,total_kernel=False):
        super().__init__(A,P);self.G=G;self.R=Roots(G,B);self.empty=tuple(frozenset()for s in P.sigs);self.total_kernel=total_kernel
        self.absorbed_uses=0;self.absorbed_roots=0
        self.future=[]
        for i in range(len(field_ids)):
            J=set(field_ids[i+1:]);self.future.append(frozenset(k for j,t,k in P.routes if j in J))
        self.transitions=0;self.root_changes=0;self.max_controls=0
    def state(self,base,r):
        if self.total_kernel and self.G.rule_only(self.R.V[r]):
            self.absorbed_roots+=1;return Absorbed(r)
        return ResidualState(base,r)
    def initial(self):
        s=self.state(State(self.empty,(),0),self.R.initial)
        return self._collect(((s,self.A.one),))
    def _collect(self,rows,inputs=0):
        V=super()._collect(rows,inputs);self.max_controls=max(self.max_controls,len(V.rows));return V
    def step(self,V,e):
        def rows():
            for s,x in V.rows:
                if isinstance(s,Absorbed):self.absorbed_uses+=1;yield s,x;continue
                T=self.P.transitions(s.base,e,self.L);total=F(0)
                try:
                    for q,p in T:
                        if p<=0:raise ValueError("actual proper positive effect row")
                        total+=p;self.transitions+=1;r=self.R.append(s.root,q.facts)
                        if r!=s.root:self.root_changes+=1
                        z=self.state(State(self.empty,q.choices,0,q.ordinal,q.pending),r)
                        yield z,self.A.mul(x,self.A.number(p))
                    if total!=1:raise ValueError("actual normalized effect row")
                finally:
                    if callable(getattr(T,"close",None)):T.close()
        return self._collect(rows(),V.cells)
    def boundary(self,V,i):
        K=self.future[i]
        def rows():
            for s,x in V.rows:
                if isinstance(s,Absorbed):yield s,x;continue
                q=s.base
                if q.pending is not None:raise ValueError("actual complete field")
                z=ResidualState(State(self.empty,tuple((k,v)for k,v in q.choices if k[0]in K),0,q.ordinal),s.root)
                yield z,x
        return self._collect(rows(),V.cells)
    def response(self,V,pool,B):
        M={};ids={};n=0;A=self.A;L=self.L;L.take(V.cells)
        try:
            for s,x in V.rows:
                if not isinstance(s,Absorbed)and s.base.pending is not None:raise ValueError("actual complete terminal control")
                q=ids.get(s.root)
                if q is None:
                    R=self.G.restrict(self.R.V[s.root],possible=0)
                    q=self.G.response(R,pool);B.take(2);n+=2;ids[s.root]=q
                old=M.get(q);v=x if old is None else A.add(old,x);m=2+pair_cells(v)if old is None else pair_cells(v)-pair_cells(old)
                if m>0:B.take(m);n+=m
                M[q]=v
                if m<0:B.release(-m);n+=m
            z=A.sum(M.values())
            if not z[0]<=1<=z[1]:raise ArithmeticError("actual normalized semantic residual")
            return normalize(A,A.one,M.items(),B)
        finally:B.release(n);L.release(V.cells)
    def receipt(self):
        return dict(actual_effect_transitions=self.transitions,residual_root_changes=self.root_changes,
                    reached_residual_classes=len(self.R.V),residual_transition_memo=len(self.R.cache),
                    residual_transition_hits=self.R.hits,max_controls_per_vector=self.max_controls,
                    rule_only_absorbed_births=self.absorbed_roots,rule_only_absorbed_uses=self.absorbed_uses,
                    certified_total_effect_kernel=self.total_kernel)

class ResidualLazyCarrier(LazyCarrier):
    """Rule-only residual has no future fact dependence. For the
    certified total proper kernel, absorb all its future operation
    outcomes and raw bindings exactly (sum of proper rows = 1)."""
    def step(self,V,event):
        f,e=event
        def rows():
            for k,x in V.rows:
                if self.C.total_kernel:
                    a=tuple((s,p)for s,p in x.rows if isinstance(s,Absorbed))
                    if a:
                        self.C.absorbed_uses+=len(a)
                        yield None,Mass(a,sum(s.cells+2 for s,p in a))
                        b=tuple((s,p)for s,p in x.rows if not isinstance(s,Absorbed))
                        if not b:continue
                        x=Mass(b,sum(s.cells+2 for s,p in b))
                j,z=self.R.event(f,e,k,self.L);yield j,self.C.step(x,z)
        return self._collect(rows(),V.cells)

def total_kernel_certificate(P,transform):
    """Installed identity KEY + no externally supplied CLASS port:
    all demanded raw inputs on actual completed trace are available,
    every operation row validated proper. External transform/classifier
    totality is NOT inferred. This is an exact sufficient certificate."""
    K={x for D,b in P.demand.values()for d in D for x in d}
    return CLASS not in K and (KEY not in K or transform is None)

@dataclass
class Prepared:
    """One actual finite declared menu/trace execution chart, charged
    until close. Used by numeric, marked or Bayesian positive carriers.
    No answer, no semantic response pool mutation in preparation."""
    C:object
    T:object
    pool:object
    A:object
    P:object
    G:object
    B:object
    resolver:object
    rank:object
    projection:dict
    info:dict
    total_kernel:bool
    source_token:object
    response_token:object
    closed:bool=False
    def close(self):
        if not self.closed:
            self.closed=True
            if self.rank is not None:self.rank.close()
            self.B.close();self.G=None;self.P=None;self.resolver=None;self.rank=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

class PreparationRefused(Refused):
    def __init__(self,reason,receipt):super().__init__(reason);self.receipt=receipt

def prepare_trace(C,T,pool,*,source_token,response_token,prep_work,prep_cells,transform=None,lexical=None,finite=None,
                  literal_quotient=True,project=True,certified_total_kernel=False,packed="auto",paid_support=False,support_route="domains",filter_support=True):
    """Actual complete sufficient input-only ground universe, original
    physical rule numbering. No semantic replay or target access."""
    if pool.C is not C or response_token is None or type(certified_total_kernel)is not bool:raise ValueError("actual original physical response pool and fact/transform source binding")
    if support_route not in("domains","trace")or type(filter_support)is not bool:raise ValueError("actual support acquisition policy")
    T.bind(C.P.G,source_token);A=arithmetic(T,C.L);B=Preparation(C.L,prep_work,prep_cells);borrow=0;rank=None
    stage="logical projection";pr={};rankinfo={}
    try:
        if A.L is not T.A.L:A.L.take(T.cells);borrow=T.cells
        from types import SimpleNamespace
        # Actual monotone physical lower tariff: individually impossible
        # optional rules cannot occur in any feasible physical mask.
        # Retain original bit positions for all others. Stronger support
        # reductions by the owner Compiler allowed before this adapter.
        ii=tuple(i for i,m in enumerate(C.rule_masks)if C.B.possible(m))
        Menu=SimpleNamespace(P=C.P,R=tuple(C.R[i]for i in ii),rule_masks=tuple(C.rule_masks[i]for i in ii),queries=C.queries,B=C.B,L=C.L)
        if project:LC,pr=logical_view(Menu)
        else:LC=Menu;pr={"route":"unprojected declared menu"}
        P=Program(LC.P.G,LC.P.sigs,LC.P.choices,LC.P.routes,LC.R,LC.queries)
        LC=SimpleNamespace(P=P,R=LC.R,queries=LC.queries,rule_masks=LC.rule_masks,B=LC.B,L=LC.L)
        pr=dict(pr,individual_paid_rules_omitted=len(C.R)-len(ii))
        stage="packed raw identity"
        LC,rank,rankinfo=packed_view(LC,T,B,transform,packed);P=LC.P
        if not insert_only(P):raise Refused("actual nonmonotone effects need direct semantic replay")
        finite0=finite_adapter(C.P,P,finite)
        stage="potential base fact support" if support_route=="domains"else "actual correlated write support"
        if support_route=="domains":U,Q,info=potential_inventory(T,P,B,transform=transform,lexical=lexical,finite=finite0,literal_quotient=literal_quotient,rank=rank)
        else:U,Q,info=correlated_inventory(T,P,B,transform=transform,lexical=lexical,finite=finite0,rank=rank,literal_quotient=literal_quotient,filter_support=filter_support)
        stage="joint Boolean lineage"
        G=Lineage.from_inventory(LC,U,B,paid_support=paid_support)
        if rank is not None:decode_projected_outputs(G,P,rank,B)
        stage="literal start quotient"
        total=certified_total_kernel or total_kernel_certificate(C.P,transform)
        R=QuotientResolver(T,P,Q,B,transform,lexical,finite0,rank)
        if borrow:A.L.release(borrow);borrow=0
        return Prepared(C,T,pool,A,P,G,B,R,rank,pr,{**rankinfo,**info},total,source_token,response_token)
    except BaseException as e:
        if borrow:A.L.release(borrow)
        if rank is not None:rank.close()
        info=dict(stage=stage,projection=pr,**rankinfo,**B.receipt())
        B.close()
        if isinstance(e,DomainRefused):e.receipt.update(stage=stage,projection=pr,**rankinfo);raise
        if isinstance(e,REFUSALS):raise PreparationRefused(str(e),{**getattr(e,"receipt",{}),**info})from e
        raise

def contract_trace(C,T,pool,*,source_token,response_token,prep_work,prep_cells,transform=None,lexical=None,finite=None,
                   literal_quotient=True,project=True,certified_total_kernel=False,packed="auto",paid_support=False,support_route="domains",filter_support=True):
    """ Complete normalized actual response posterior, no full fact
    DAG. Original physical C and RulePool are learning authority. """
    snap=pool.snapshot();X=None;K=None;D=None;R=None
    try:
        with prepare_trace(C,T,pool,source_token=source_token,response_token=response_token,
                           prep_work=prep_work,prep_cells=prep_cells,transform=transform,lexical=lexical,finite=finite,
                           literal_quotient=literal_quotient,project=project,certified_total_kernel=certified_total_kernel,
                           packed=packed,paid_support=paid_support,support_route=support_route,filter_support=filter_support)as X:
            A,P,G,B,R=X.A,X.P,X.G,X.B,X.resolver
            K=ResidualCarrier(A,P,G,B,T.field_ids,X.total_kernel);D=ResidualLazyCarrier(A,K,R)
            V,stats=T.replay(A,D,D.wrap(K.initial()),lambda f,e,L:(f,e),normalize_fields=True,
                             boundary=lambda v,i:D.boundary(v,i,K.boundary))
            weights=K.response(D.done(V),pool,B)
            packet=ResponsePacket(C,pool,response_token,weights,True)
            receipt=dict(projection=X.projection,**X.info,**stats,**D.receipt(),**K.receipt(),**B.receipt(),
                         dead_start_uses=R.dead,kept_start_uses=R.kept,complete=True)
            return packet,receipt
    except BaseException as e:
        pool.rollback(snap)
        if isinstance(e,(DomainRefused,PreparationRefused)):raise
        if X is not None and isinstance(e,REFUSALS):
            info=dict(stage="semantic residual replay",projection=X.projection,**X.info,**X.B.receipt())
            if K is not None:info.update(K.receipt())
            if D is not None:info.update(D.receipt())
            if R is not None:info.update(dead_start_uses=R.dead,kept_start_uses=R.kept)
            raise PreparationRefused(str(e),info)from e
        raise

