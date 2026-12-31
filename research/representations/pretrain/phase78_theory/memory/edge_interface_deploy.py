"""Neutral exact compile of numeric child-root relation to reusable
positive type messages. Source-only adapter of actual SYN2/SYG1.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from time import perf_counter
from phase75_sync_inside import Inside,WeightedModel
from phase75_sync_grammar import field,readfield,captures,ends,ns_wire,ResourceLimit
from phase75_root_type_guard import GuardedModel,Typed
from latent_capture_factor import uv,Refused,cap
from latent_symbolic_factor import Decode
from typed_interface_forest import TypedInside
from edge_interface_kernel import qrow,readqrow,matrixwire,readmatrix,check_relation,relation_from_guard,Factorization,EdgeBank,direct_factor,column_factor,row_factor,hull_factor
@dataclass(frozen=True)
class EdgeModel:
    M:WeightedModel
    net:Factorization
    @property
    def arity(self):return tuple(r.arity for r in self.M.grammar.decoded)
    @property
    def base(self):return self.M.base
    @property
    def gate(self):return self.M.gate
    def wire(self):
        n=len(self.arity);m=sum(self.arity)
        if len(self.net.A)!=m or len(self.net.B)!=n:raise ValueError("factor grammar shape")
        return b'SEF1'+field(self.M.wire())+self.net.price()
    @classmethod
    def read(cls,w):
        if w[:4]!=b'SEF1':raise ValueError("factor model")
        z,p=readfield(w,4);M=WeightedModel.read(z);arity=tuple(r.arity for r in M.grammar.decoded);D=Decode(w,p);k=D.u()
        A=readmatrix(D,sum(arity),k);B=readmatrix(D,len(arity),k);R=cls(M,Factorization(A,B,k,"decoded"))
        if D.i!=len(w)or R.wire()!=w:raise ValueError("canonical factor model")
        return R
    def inside(self,memory,seconds,**caps):
        P=Inside(self.M.grammar.decoded,self.M.weights,memory,seconds)
        return TypedInside(P,EdgeBank(self.arity,self.net.k,self.net.A,self.net.B,self.M.weights,known_messages=True),**caps)
    def table(self,raw,memory,seconds,**caps):
        I=self.inside(memory,seconds,**caps);A=[];positive=unresolved=0;mass=F(0)
        for i,c in captures(raw,ends(raw,self.M.grammar.marker),1,0,1):
            if i>=len(raw)or not c[0]:continue
            x=c[0]
            try:
                Z=I.partition(x)
                if not Z:continue
                j=raw.find(b'\n',i)
                if j<0:v=I.joint(x,raw[i:],True);k=(len(raw)-i,1)
                elif j+1==len(raw):v=I.joint(x,raw[i:j]);k=(len(raw)-i,1)
                elif raw[j+1]==10:v=I.joint(x,raw[i:j]);k=(j+2-i,0)
                else:v=0;k=None
                if not 0<=v<=Z:raise RuntimeError("edge event")
                T=Counter()
                if v:T[k]=F(v,Z);positive+=1;mass+=F(v,Z)
                A.append((i,T))
            except (ResourceLimit,Refused,RecursionError):unresolved+=1
        return ns_wire(A),dict(active=len(A),matched=positive,matched_mass=float(mass),unresolved=unresolved,**I.report(),**I.P.stats())
@dataclass(frozen=True)
class DirectModel:
    M:WeightedModel
    relation:tuple
    def __post_init__(self):
        R=check_relation(self.relation,len(self.arity))
        if len(R)!=sum(self.arity):raise ValueError('direct relation shape')
        object.__setattr__(self,'relation',R)
    @property
    def arity(self):return tuple(r.arity for r in self.M.grammar.decoded)
    def wire(self):
        R=check_relation(self.relation,len(self.arity))
        if len(R)!=sum(self.arity):raise ValueError("slot shape")
        return b'SEG1'+field(self.M.wire())+matrixwire(R)
    @classmethod
    def read(cls,w):
        if w[:4]!=b'SEG1':raise ValueError("numeric relation model")
        z,p=readfield(w,4);M=WeightedModel.read(z);arity=tuple(r.arity for r in M.grammar.decoded);D=Decode(w,p);R=cls(M,readmatrix(D,sum(arity),len(arity)))
        if D.i!=len(w)or R.wire()!=w:raise ValueError("canonical relation model")
        return R
    def factor(self):return EdgeModel(self.M,direct_factor(self.relation,len(self.arity)))
    def inside(self,memory,seconds,**caps):
        P=Inside(self.M.grammar.decoded,self.M.weights,memory,seconds)
        return TypedInside(P,EdgeBank(self.arity,len(self.arity),self.relation,(),self.M.weights,known_messages=True,identity=True),**caps)
    table=EdgeModel.table
def compile_relation(M,relation,*,legacy=None,max_entries=None,max_factor_entries=None,lp_records=0,lp_pivots=0,requests=None,max_wire_bytes=None,max_message_lanes=None,max_query_muls=None,retain_offers=False,include_shared=True):
    """Exact offered representation Pareto. Ordinary call compiles
    inexpensive exact row/column rays and actual direct code. Optional
    LP is a caller-admitted bounded preparation, not a cheap guarantee.
    With declared per-rule fold counts choose actual code and named
    query-work admissible route; otherwise no assumed workload.
    """
    t=perf_counter();cap(max_entries);cap(max_factor_entries);cap(lp_records);cap(lp_pivots);cap(max_wire_bytes);cap(max_message_lanes);cap(max_query_muls)
    arity=tuple(r.arity for r in M.grammar.decoded);n=len(arity);m=sum(arity)
    if max_entries is not None and m*n>max_entries:raise Refused("numeric relation entry preparation cap")
    G=check_relation(relation,n)
    if len(G)!=m:raise ValueError("relation slot count")
    Q=tuple(requests)if requests is not None else None
    if Q is not None and (len(Q)!=n or any(type(v)!=int or v<0 for v in Q)):raise ValueError("declared per-rule fold requests")
    offer=[];seen=set();prices=[];proof_cells=0;refusals=[];prepared_factor_entries=0;proof_products=prepared_wire_bytes=0
    def add(name,model,net,wire,legacy_route=False,verified=False,charge_factor=True):
        nonlocal proof_cells,prepared_factor_entries,proof_products,prepared_wire_bytes
        # Complete numeric equivalence verification precedes admission.
        prepared_wire_bytes+=len(wire)
        if net is not None:
            if not verified:net.check(G)
            if charge_factor:proof_cells+=m*n;proof_products+=m*n*net.k;prepared_factor_entries+=(m+n)*net.k
        if wire in seen:return
        seen.add(wire)
        if net is not None:W=net.work(arity)
        else:
            c=[];d0=[];j=0
            for a in arity:
                c.append(sum(sum(x!=0 and x!=1 for x in v)+1 for v in G[j:j+a]));d0.append(sum(max(0,sum(bool(x)for x in v)-1)for v in G[j:j+a]));j+=a
            W=dict(message_lanes=n+1,factor_entries=sum(sum(bool(x)for x in v)for v in G),rule_mul_upper=tuple(c),rule_add_upper=tuple(d0))
        if legacy_route:
            c=[];j=0
            for m0 in arity:c.append(sum(max(0,sum(bool(x)for x in v)-1)for v in G[j:j+m0]));j+=m0
            W=dict(message_lanes=n+1,factor_entries=sum(len(v)for v in model.forbidden.values()),rule_mul_upper=arity,rule_add_upper=tuple(c))
        cost=None if Q is None else sum(a*b for a,b in zip(Q,W['rule_mul_upper']));adds=None if Q is None else sum(a*b for a,b in zip(Q,W['rule_add_upper']))
        v=dict(name=name,wire_bytes=len(wire),**W,query_mul_upper=cost,query_add_upper=adds)
        feasible=(max_wire_bytes is None or len(wire)<=max_wire_bytes)and(max_message_lanes is None or W['message_lanes']<=max_message_lanes)and(max_query_muls is None or cost is not None and cost<=max_query_muls)
        v['admitted']=feasible;prices.append(v)
        if feasible:offer.append((v,wire,model))
    def emit(N,verified=False):
        R=EdgeModel(M,N);add(N.name,R,N,R.wire(),verified=verified)
        # Share one actual row pool across parent reads and child
        # emissions; SEF1 separate matrix pools may miss this code.
        if include_shared:
            from edge_interface_train import SharedEdgeModel
            Z=SharedEdgeModel.from_model(R);add(N.name+'_shared',Z,N,Z.wire(),verified=True,charge_factor=False)
    direct=DirectModel(M,G);add("numeric_direct",direct,None,direct.wire())
    if legacy is not None:
        if legacy.M.wire()!=M.wire()or relation_from_guard(legacy)!=G:raise ValueError("legacy guard law")
        # Legacy actual wire with conservative named root-rule route.
        # Execute via actual GuardedModel if selected. Named dense
        # rule-lane proxy not proof its sparse runtime cost.
        add("legacy_SYG1",legacy,None,legacy.wire(),True)
    for f in (column_factor,row_factor):
        for primitive in (False,True):
            try:N=f(G,n,primitive,max_factor_entries);emit(N)
            except Refused as e:refusals.append((f.__name__,primitive,str(e)))
    lp=None
    # LP preparation explicit. Zero tableau or pivot budget means no
    # probe; existing direct/ray alternatives guaranteed available.
    if lp_records!=0 and lp_pivots!=0 and m and n:
        N,lp=hull_factor(G,n,lp_records,lp_pivots,max_factor_entries=max_factor_entries)
        if N is None:refusals.append(('hull',lp['reason']))
        else:emit(N,verified=True)
    def vector(v):
        base=(v['wire_bytes'],v['message_lanes'],v['factor_entries'])
        return base+((v['query_mul_upper'],v['query_add_upper'])if Q is not None else tuple(v['rule_mul_upper'])+tuple(v['rule_add_upper']))
    def dom(a,b):
        x,y=vector(a),vector(b);return all(i<=j for i,j in zip(x,y))and any(i<j for i,j in zip(x,y))
    pareto=[a for a in offer if not any(dom(b[0],a[0])for b in offer)]
    # No fabricated tradeoff weights: choose least actual code among
    # explicit admissible resources, tie by modeled work then wire.
    chosen=min(pareto,key=lambda a:(a[0]['wire_bytes'],a[0]['message_lanes'],a[0]['factor_entries'],a[1]))if pareto else None
    stats=dict(selected=None if chosen is None else chosen[0]['name'],offers=prices,pareto=tuple(v['name']for v,w,M0 in pareto),verification_cells=proof_cells,verification_product_upper=proof_products,prepared_wire_bytes=prepared_wire_bytes,relation_entries=m*n,prepared_factor_entries=prepared_factor_entries,refused_preparation=refusals,lp=lp,seconds=perf_counter()-t)
    if retain_offers:stats['models']=tuple((v['name'],M0,w)for v,w,M0 in offer)
    return (None,None,stats)if chosen is None else(chosen[2],chosen[1],stats)
def compile_guard(G,**caps):
    m=sum(r.arity for r in G.M.grammar.decoded);n=len(G.M.weights);K=caps.get('max_entries');cap(K)
    if K is not None and m*n>K:
        # Legacy remains executable only if requested resource contract
        # permits it; no claim a compressed alternative is impossible.
        w=G.wire();free=(caps.get('max_wire_bytes')is None or len(w)<=caps['max_wire_bytes']) and(caps.get('max_message_lanes')is None or n+1<=caps['max_message_lanes'])and caps.get('max_query_muls')is None
        return (G,w,dict(selected='legacy_SYG1',reason='dense relation preparation cap',relation_entries=m*n))if free else(None,None,dict(selected=None,reason='dense relation preparation cap',relation_entries=m*n))
    return compile_relation(G.M,relation_from_guard(G),legacy=G,**caps)

def sample(I,x,randbelow,max_plan_nodes=None):
    """Proper conditional free output via latent edge type. All
    compatible source plan records precomputed before first entropy.
    Selected recipe is retained when its raw output is too long."""
    from typed_interface_deploy import Plan,choose
    from typed_interface_bank import Nat
    from math import lcm
    cap(max_plan_nodes);P=I.P;B=I.B
    if B.S is not Nat or not x:raise ValueError("numeric source plan")
    Z=I.partition(x)
    if not Z:return None,dict(unavailable=True)
    H=2*len(x)-1
    if max_plan_nodes is not None and H>max_plan_nodes:raise Refused("source plan forecast before entropy")
    def draw(V):
        V=tuple((v,F(p))for v,p in V if p>0);d=lcm(*(p.denominator for v,p in V))
        return choose(((v,p.numerator*(d//p.denominator))for v,p in V),randbelow)
    K={};seen=set();todo=[x];rows=0
    while todo:
        q=todo.pop()
        if q in seen:continue
        seen.add(q);V=[]
        for r,C in P.node(q).derivations:
            U=tuple(I.total(c)for c in C);z=B.scalar(r,U);V.append((r,C,U,z));rows+=1;todo.extend(C)
        K[q]=tuple(V)
    nodes=[];todo=[(x,None,-1,0)];draws=0
    while todo:
        q,t,parent,slot=todo.pop()
        r,C,U,z=draw(((v,v[-1]if t is None else B.type_weight(v[0],t)*v[-1])for v in K[q]));draws+=1
        n=len(nodes);nodes.append((r,[-1]*len(C)))
        if parent>=0:nodes[parent][1][slot]=n
        children=tuple((c,draw(((j,p*v[j])for j,p in B.sparse[B.off[r]+i])))for i,(c,v)in enumerate(zip(C,U)));draws+=len(children)
        todo.extend((c,u,n,i)for i,(c,u)in reversed(tuple(enumerate(children))))
    if len(nodes)>H:raise RuntimeError("finite typed source tree")
    R=Plan(tuple(P.rules),tuple((r,tuple(C))for r,C in nodes))
    return R,dict(unavailable=False,invocation_upper=H,sampled_nodes=len(nodes),prepared_derivation_rows=rows,prepared_input_keys=len(K),integer_draws=draws,plan_wire_bytes=len(R.wire()),output_bytes=R.length())

def named_state(I):
    """Actual named scalar message/cache payload, not a host allocator
    measurement. Count logical coefficient encodings per retained
    cache vector; child vectors in memo keys may be shared references."""
    from latent_capture_factor import pq
    V=tuple(I.T.values())+tuple(I.E.values());K=tuple(I.B.memo.values());J=tuple(v for (r,C) in I.B.memo for v in C)
    def price(W):return sum(len(pq(F(p)))for v in W for p in v)
    return dict(span_vectors=len(V),span_message_lanes=sum(map(len,V)),span_scalar_wire_payload=price(V),
       fold_value_vectors=len(K),fold_value_scalar_payload=price(K),fold_key_child_vectors=len(J),fold_key_scalar_payload_upper=price(J),
       raw_span_key_bytes=sum(len(x)for x in I.T)+sum(len(x)+len(y)for x,y,p in I.E),syntax_chart_named_bytes=I.P.bytes)
