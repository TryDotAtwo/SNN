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
from latent_relation_memory import Program,State,Carrier,Mass,KEY,CLASS,POSITION,Label,classifier
from latent_relation_observation import Preparation,ObservationPlan,TOP,EMPTY,meet,allowed,body_domain
from latent_rule_forest import Lineage,logical_view,arithmetic,normalize,ResponsePacket
from latent_event_trace import RawResolver,LazyCarrier
from latent_fact_forest import fact_cells,pair_cells,insert_only
from joint_latent_parse import Refused,Trie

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

def potential_inventory(T,P,B,*,transform=None,lexical=None,finite=None,literal_quotient=True):
    """Complete superset of every input ground fact which can be a
    leaf of any proof under ALL declared menu rules and observers.
    Unknown finite domain refuses (never turns TOP into empty).
    Not union-support co-occurrence evidence.
    """
    D=classifier(P,transform,lexical,finite)
    Q=ObservationPlan(P,geometry_fields(T,P),B,D,transform,lexical,
                      build_dfas=False,share_support=False,retain_literals=literal_quotient)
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
            X={};ok=True
            for v,S in zip(a.args,Q.input_domains[p]):
                if type(v)is bytes:
                    if not allowed(S,v):ok=False;break
                else:
                    z=meet(X.get(v,V[v]),S,B)
                    if z is not TOP and not z:ok=False;break
                    X[v]=z
            if not ok:continue
            if any(z is TOP for z in X.values()):raise Refused("actual relevant base fact domain remains TOP")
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
        Q._make_dfas()
    return U,Q,dict(potential_ground_leaf_row_visits=quote,potential_ground_input_facts=rows,
                    finite_support_ports=Q.support.status.get("finite_ports",0),unknown_ports=Q.support.status.get("unknown_ports",0),
                    literal_quotient_slots=len(Q.literal_plans))

class QuotientResolver(RawResolver):
    """Exact actual raw start coarsening for finite literal-preimage
    slots. Only starts which can yield a retained literal need identity;
    every other start has the SAME default label for EVERY possible end.
    No shared key/position slot is offered by ObservationPlan.
    Arbitrary unknown preimage uses original exact lazy resolver.
    """
    def __init__(self,T,P,Q,B,transform=None,lexical=None,finite=None):
        super().__init__(T,P,transform,lexical,finite);self.plans=Q.literal_plans;self.starts={};self.lengths={};self.dead=0;self.kept=0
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
        if plan is None:return super().event(f,e,k,L)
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
    def __init__(self,A,P,G,B,field_ids):
        super().__init__(A,P);self.G=G;self.R=Roots(G,B);self.empty=tuple(frozenset()for s in P.sigs)
        self.future=[]
        for i in range(len(field_ids)):
            J=set(field_ids[i+1:]);self.future.append(frozenset(k for j,t,k in P.routes if j in J))
        self.transitions=0;self.root_changes=0;self.max_controls=0
    def initial(self):
        s=ResidualState(State(self.empty,(),0),self.R.initial)
        return self._collect(((s,self.A.one),))
    def _collect(self,rows,inputs=0):
        V=super()._collect(rows,inputs);self.max_controls=max(self.max_controls,len(V.rows));return V
    def step(self,V,e):
        def rows():
            for s,x in V.rows:
                T=self.P.transitions(s.base,e,self.L);total=F(0)
                try:
                    for q,p in T:
                        if p<=0:raise ValueError("actual proper positive effect row")
                        total+=p;self.transitions+=1;r=self.R.append(s.root,q.facts)
                        if r!=s.root:self.root_changes+=1
                        z=ResidualState(State(self.empty,q.choices,0,q.ordinal,q.pending),r)
                        yield z,self.A.mul(x,self.A.number(p))
                    if total!=1:raise ValueError("actual normalized effect row")
                finally:
                    if callable(getattr(T,"close",None)):T.close()
        return self._collect(rows(),V.cells)
    def boundary(self,V,i):
        K=self.future[i]
        def rows():
            for s,x in V.rows:
                q=s.base
                if q.pending is not None:raise ValueError("actual complete field")
                z=ResidualState(State(self.empty,tuple((k,v)for k,v in q.choices if k[0]in K),0,q.ordinal),s.root)
                yield z,x
        return self._collect(rows(),V.cells)
    def response(self,V,pool,B):
        M={};ids={};n=0;A=self.A;L=self.L;L.take(V.cells)
        try:
            for s,x in V.rows:
                if s.base.pending is not None:raise ValueError("actual complete terminal control")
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
                    residual_transition_hits=self.R.hits,max_controls_per_vector=self.max_controls)

def contract_trace(C,T,pool,*,source_token,response_token,prep_work,prep_cells,transform=None,lexical=None,finite=None,literal_quotient=True,project=True):
    """Complete normalized actual rule-response function posterior.
    C original physical Compiler, pool original global RulePool.
    The finite declared rule/query menu is exactly retained; unknown
    other grammar/rules not excluded. No actual answer passed to build.
    """
    if pool.C is not C or response_token is None:raise ValueError("actual original physical response pool and fact/transform source binding")
    T.bind(C.P.G,source_token);A=arithmetic(T,C.L);B=Preparation(C.L,prep_work,prep_cells);snap=pool.snapshot();borrow=0
    try:
        # Actual source trace retained while planning, even if new
        # Limits; Trace.replay later borrows it separately.
        if A.L is not T.A.L:A.L.take(T.cells);borrow=T.cells
        if project:LC,pr=logical_view(C)
        else:
            # Still analyze ALL optional rules, not just old mandatory
            # rule set; physical IDs unchanged.
            from types import SimpleNamespace
            P=Program(C.P.G,C.P.sigs,C.P.choices,C.P.routes,C.R,C.queries)
            LC=SimpleNamespace(P=P,R=C.R,rule_masks=C.rule_masks,queries=C.queries,B=C.B,L=C.L);pr={"route":"unprojected declared menu"}
        # A logical view may return original C when write schema
        # unchanged; still analyze ALL declared optional rules/queries.
        P=Program(LC.P.G,LC.P.sigs,LC.P.choices,LC.P.routes,LC.R,LC.queries)
        if not insert_only(P):raise Refused("actual nonmonotone effects need direct semantic replay")
        finite0=finite_adapter(C.P,P,finite)
        U,Q,info=potential_inventory(T,P,B,transform=transform,lexical=lexical,finite=finite0,literal_quotient=literal_quotient)
        G=Lineage.from_inventory(LC,U,B)
        K=ResidualCarrier(A,P,G,B,T.field_ids);R=QuotientResolver(T,P,Q,B,transform,lexical,finite0);D=LazyCarrier(A,K,R)
        if borrow:A.L.release(borrow);borrow=0
        V,stats=T.replay(A,D,D.wrap(K.initial()),lambda f,e,L:(f,e),normalize_fields=True,
                         boundary=lambda v,i:D.boundary(v,i,K.boundary))
        weights=K.response(D.done(V),pool,B)
        # Only original actual Compiler/physical masks govern training
        # and CP. Projected program is execution-only, no fee shortcut.
        packet=ResponsePacket(C,pool,response_token,weights,True)
        receipt=dict(projection=pr,**info,**stats,**D.receipt(),**K.receipt(),**B.receipt(),
                     dead_start_uses=R.dead,kept_start_uses=R.kept,complete=True)
        return packet,receipt
    except BaseException:
        pool.rollback(snap);raise
    finally:
        if borrow:A.L.release(borrow)
        B.close()

