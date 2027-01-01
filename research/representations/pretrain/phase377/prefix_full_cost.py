"""Full-cost adaptive choice for exact prefix execution.

Actual same-law alternatives, remaining request horizon, already paid
state, setup/rebuild/replay, all adverse paths, resource caps and
verification. No automatic raw scan, probe, benchmark, rental or
invented rates/priors. Observed elapsed samples are NOT certified
future cost bounds. Geometry adapters are separate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from time import perf_counter_ns
from joint_ticket_selector import Bound,total,hull

def exact(x):return Bound(x,x)
UNKNOWN=Bound(0,None)
ZERO=exact(0)

def times(a,b):
    # Nonnegative independent interval product.
    if a.hi==0 or b.hi==0:return ZERO
    return Bound(a.lo*b.lo,None if a.hi is None or b.hi is None else a.hi*b.hi)

def integer_bound(a):
    if not isinstance(a,Bound)or a.lo.denominator!=1 or a.hi is not None and a.hi.denominator!=1:
        raise ValueError("actual nonnegative integer count bounds")
    return None if a.hi is None else int(a.hi)

@dataclass(frozen=True)
class Calls:
    """Remaining actual FINITE branch requests in one frozen field.
    Public calls may be more (e.g. dead finite branch until next cut).
    Unknown horizon upper stays unknown. No target length enters law.
    Span resets can reduce future prefix length but never increase
    beyond current prefix plus future actual advances.
    """
    prefix:int
    advances:Bound
    target_reads:Bound=ZERO
    full_reads:Bound=ZERO
    starts:Bound=ZERO
    def __post_init__(self):
        if type(self.prefix)is not int or self.prefix<0:raise ValueError("actual pretarget prefix length")
        for v in(self.advances,self.target_reads,self.full_reads,self.starts):integer_bound(v)
    @property
    def max_prefix(self):
        h=integer_bound(self.advances);return None if h is None else self.prefix+h
    @property
    def requested_children(self):return self.advances+self.target_reads+times(self.full_reads,exact(257))

def _minsum(n,h,d):
    # Sum_{i<h} min(n+i+1,d); no loop over numerical horizon.
    a=n+1;m=min(h,max(0,d-a))
    return m*a+m*(m-1)//2+(h-m)*d

def forward_horizon(S,C):
    """One immutable field. Worst no-reset prefix growth; exact
    trajectory not assumed. Start/reset counts supplied by owner.
    Any future STOP field/model adaptation needs a NEW shape/offer.
    """
    from prefix_execution_geometry import forward
    H=integer_bound(C.advances);n=C.prefix;mx=C.max_prefix
    counts=(C.advances,C.target_reads,C.full_reads,C.starts)
    G=Bound(0,None if (C.advances+C.starts).hi is None else (C.advances+C.starts).hi*S.gate_upper)
    ready_hi=None
    if H is not None:
        a=sum(sum(_minsum(n,H,T.depth)for T in P.trees)if P.trees else _minsum(n,H,P.length)
              for Q in S.offers for P in Q.parts)
        r=C.target_reads+C.full_reads
        if r.hi is not None:ready_hi=a+r.hi*S.ready_upper(mx)
    fields={"ready_visits":Bound(0,ready_hi),"epsilon_gates":G}
    for k in("candidate_arc_upper","atom_potential_query_upper","shared_old_direct_subtree_visit_upper"):
        z=ZERO
        for kind,c in zip(("advance","target-read","full-read","start"),counts):
            if c.hi==0:continue
            if mx is None and kind!="start":z=z+UNKNOWN
            else:z=z+times(Bound(0,forward(S,0 if kind=="start"else mx,kind)[k]),c)
        fields[k]=z
    return fields

def backward_horizon(S,C,route,*,complete_miss_lower=0):
    """Only specified finite branch calls. Cache misses lower from
    actual guaranteed misses, never assume 257 misses on legacy full
    row. Generic dense route visits all requested positive positions.
    """
    from prefix_execution_geometry import backward
    if type(complete_miss_lower)is not int or not 0<=complete_miss_lower<=C.requested_children.lo:
        raise ValueError("actual guaranteed historical miss count")
    mx=C.max_prefix;k=C.requested_children
    if route=="backward-dfa":
        l=2*sum(len(Q.parts)for Q in S.offers)*k.lo if S.exact_positive else 0
    elif route=="legacy-prefix":l=0
    else:raise ValueError("actual prefix route")
    if route=="legacy-prefix"and S.rendered_words is not None:
        return {"rendered_word_visits":Bound(complete_miss_lower*S.rendered_words,
                  None if k.hi is None else k.hi*S.rendered_words)}
    if mx is None or k.hi is None:return {"dp_control_positions":Bound(l,None)}
    v=backward(S,mx,"target-read",route=route);out={"dp_control_positions":Bound(l,k.hi*v["dp_control_positions_upper"])}
    for f in("exact_atom_candidate_map_lookups_upper","trie_match_steps_upper","raw_map_entries_upper","raw_compare_or_suffix_char_operands_upper"):
        out[f]=Bound(0,k.hi*v.get(f,0))
    return out

def features_cost(features,tariffs,*,owner_certified_additive=False):
    """Conditional same-stage nonnegative additive tariff model.
    A missing applicable cost/feature is UNKNOWN, not free. No fit
    of seconds from heterogeneous L.work, one receipt, or FLOPS.
    """
    if not owner_certified_additive:return UNKNOWN
    z=ZERO
    for k,x in features.items():
        if not isinstance(x,Bound):raise ValueError("actual feature count enclosure")
        y=tariffs.get(k,UNKNOWN)
        if not isinstance(y,Bound):raise ValueError("actual applicable tariff enclosure")
        z=z+times(x,y)
    return z

@dataclass(frozen=True)
class ConeReceipt:
    extent:object # exact same stage/carrier/hardware/applicable scope
    counts:tuple # (feature name, actual exact nonnegative count)
    cost:Bound   # supplied true compatible stage cost interval
    def __post_init__(self):
        if len({k for k,n in self.counts})!=len(self.counts)or any(type(n)is not int or n<0 for k,n in self.counts):
            raise ValueError("actual additive feature stage receipt")

def cone_cost(extent,Y,receipts,*,owner_certified_additive=False):
    """All common nonnegative stage tariffs satisfying supplied
    receipts. For each receipt t=x·c, target y·c lies between
    t min(y/x) and t max(y/x) on measured coordinates; unseen positive
    feature has unknown upper. Intersect safe intervals. This is
    conditional algebra, NOT a physical model validated by one timing.
    """
    if not owner_certified_additive:return UNKNOWN
    lo=F(0);hi=None
    for r in receipts:
        if r.extent is not extent:continue
        X=dict(r.counts);A=tuple((k,n)for k,n in X.items()if n)
        if not A:
            if r.cost.lo>0:raise ValueError("actual additive model missing fixed cost feature")
            continue
        d=min(Y.get(k,ZERO).lo/n for k,n in A);a=d*r.cost.lo;lo=max(lo,a)
        known=(r.cost.hi is not None and all(Y.get(k,ZERO).hi is not None for k,n in A)
               and all(x.hi==0 or X.get(k,0)>0 for k,x in Y.items()))
        if known:
            b=r.cost.hi*max(Y.get(k,ZERO).hi/n for k,n in A)
            hi=b if hi is None else min(hi,b)
    if hi is not None and hi<lo:raise ValueError("inconsistent supplied common tariff enclosures")
    return Bound(lo,hi)

def homogeneous_break_even(setup,reference_per_call,alternative_per_call,*,switch=ZERO):
    """Fixed full incremental setup/switch cost including adverse
    outcome price, homogeneous declared per-call bounds only.
    Returns derived strict lower/upper break-even counts, no arbitrary
    thresholds. Unknown horizon or changing field geometry stays open.
    """
    P=setup+switch;R=reference_per_call;A=alternative_per_call
    proof=None;possible=None;excluded=False
    if P.hi is not None and A.hi is not None and R.lo>A.hi:
        proof=int(P.hi//(R.lo-A.hi))+1
    if R.hi is not None:
        if R.hi<=A.lo:excluded=True
        else:possible=int(P.lo//(R.hi-A.lo))+1
    return dict(certified_from_calls=proof,earliest_possible_calls=possible,
                no_strict_pay_any_horizon=excluded,scope="homogeneous supplied full costs")

@dataclass(frozen=True)
class Request:
    identity:object # exact shared source/CP/current state/request binding
    result:object   # same exact law/trajectory/snapshot, same horizon
    extent:object   # actual cost scope and hardware/resources
@dataclass(frozen=True)
class Path:
    name:str
    stages:tuple # complete additional stage Bound costs in chosen unit
    peaks:tuple  # (physical/named/work/limb/etc resource, Bound)
    complete:bool=True
    def __post_init__(self):
        if not self.stages or any(not isinstance(x,Bound)for x in self.stages)or len({k for k,x in self.peaks})!=len(self.peaks)or any(not isinstance(x,Bound)for k,x in self.peaks):
            raise ValueError("actual complete outcome geometry")
    def cost(self):return total(self.stages)
@dataclass(frozen=True)
class Offer:
    name:str
    request:Request
    paths:tuple # successful path FIRST, then every admitted adverse outcome
    implemented:bool
    complete_outcomes:bool
    def cost(self):return hull(tuple(p.cost()for p in self.paths))

def admission(r,caps):
    if not r.implemented or not r.complete_outcomes or not r.paths or any(not p.complete for p in r.paths):
        return "deferred","no implemented same-complete-result all-outcome contract"
    sure=True;fail=[]
    for j,p in enumerate(r.paths):
        D=dict(p.peaks)
        for k,c in caps.items():
            x=D.get(k,UNKNOWN)
            if x.lo>F(c):
                if j==0:return "excluded","successful specified route lower exceeds "+k
                fail.append(p.name+":"+k);sure=False
            elif x.hi is None or x.hi>F(c):sure=False
    if fail:return "unresolved","adverse completion cap unresolved: "+",".join(fail)
    return ("admitted","all declared outcome resource uppers fit")if sure else("unresolved","remaining resource upper unknown")

def choose(request,offers,caps,*,incumbent,regret=False):
    """Resource first, identical requested outcome, all future costs
    marginal (no sunk work charged again). With no certified advantage,
    keep the already applicable exact reference; unresolved resource
    upper stays explicitly provisional under owner's hard refusal guard.
    """
    offers=tuple(offers)
    if len({r.name for r in offers})!=len(offers)or any(type(k)is not str or not k or F(x)<0 for k,x in caps.items()):raise ValueError("actual distinct routes/resource caps")
    O=[];why={}
    for r in offers:
        if r.request is not request:why[r.name]=("deferred","different actual result/source/horizon binding");continue
        a,s=admission(r,caps);why[r.name]=(a,s)
        if a in("admitted","unresolved"):O.append((r,r.cost(),a))
    if not O:return dict(route=None,reason="no same-law resource-possible route",admission=why)
    good=[(r,c)for r,c,a in O if a=="admitted"]
    for r,c in good:
        if c.hi is not None and all(t is r or c.hi<d.lo for t,d,a in O):
            return dict(route=r.name,reason="robust all-outcome full-cost dominance",cost=c.as_dict(),admission=why)
    if regret and good:
        Q=[]
        for r,c in good:
            if c.hi is None:continue
            d=[b.lo for t,b,a in O if t is not r]
            Q.append((max(F(0),c.hi-min(d))if d else F(0),r.name,c))
        if Q:
            a,n,c=min(Q,key=lambda z:z[:2]);return dict(route=n,reason="rectangular robust regret upper",regret_upper=str(a),cost=c.as_dict(),admission=why)
    # Prefer known resource-feasible current route without a paid
    # probe, or a certified feasible alternative over a provisional
    # incumbent only when completion/resource contract requires it.
    for r,c in good:
        if r.name==incumbent:return dict(route=r.name,reason="unresolved cost order; preserve exact incumbent",cost=c.as_dict(),admission=why)
    if len(good)==1:
        r,c=good[0];return dict(route=r.name,reason="sole resource-certified complete route",cost=c.as_dict(),admission=why)
    if good:
        # Resource-certified alternatives exist but the incumbent is
        # provisional/absent. Finite worst-case cost is an explicit
        # minimax criterion, not invented expected timing.
        V=[(c.hi,r.name,c)for r,c in good if c.hi is not None]
        if V:
            _,n,c=min(V,key=lambda z:z[:2]);return dict(route=n,reason="resource-certified minimax complete cost",cost=c.as_dict(),admission=why)
        return dict(route=None,reason="resource-certified alternatives, unresolved full-cost order",alternatives=tuple(r.name for r,c in good),admission=why)
    for r,c,a in O:
        if r.name==incumbent:return dict(route=r.name,reason="provisional exact incumbent under hard resource guard",cost=c.as_dict(),admission=why)
    return dict(route=None,reason="unresolved routes/no admitted incumbent",admission=why)

def probe_value(incumbent,post_route_lowers,probe):
    """No-prior optimistic upper saving for complete probe (all
    preparation, transfer, failed/switch/recovery/verification).
    A positive value is unresolved opportunity, NOT expected benefit.
    """
    Q=tuple(F(x)for x in post_route_lowers)
    if not Q or min(Q)<0:raise ValueError("actual possible post-probe route cost lowers")
    if incumbent.hi is None:return dict(ruled_out=False,saving_upper=None,expected_value=None)
    s=max(F(0),incumbent.hi-min(Q))
    return dict(ruled_out=s<=probe.lo,saving_upper=str(s),expected_value=None)

@dataclass(frozen=True)
class ProbeOutcome:
    name:str
    probe:Bound # complete probe outcome price (incl useful prep if any)
    post:tuple # (same-result resource-admitted route name, full remaining Bound)
    def __post_init__(self):
        if len({k for k,x in self.post})!=len(self.post)or any(not isinstance(x,Bound)for k,x in self.post):
            raise ValueError("actual complete post-probe options")

def robust_probe(no_probe,outcomes,*,incumbent,owner_certified_complete=False,pure=True):
    """Compare no-probe action with a strategy for ALL possible
    observations including failed/inconclusive probe. No probabilities.
    post costs are marginal after each outcome (reuse priced there).
    Incomplete outcome => no certified adopt. A pure probe that
    preserves decision in every possible certified outcome is rejected.
    """
    if not owner_certified_complete or not outcomes:
        return dict(decision="no certified probe",reason="unresolved outcome extent")
    O=tuple(outcomes);C={};changed=False;known=True
    for o in O:
        if o.name in C:raise ValueError("actual distinct observation outcomes")
        if not o.post:C[o.name]=(None,UNKNOWN);known=False;continue
        V=[(x.hi,k,x)for k,x in o.post if x.hi is not None]
        if not V:
            C[o.name]=(None,o.probe+Bound(min(x.lo for k,x in o.post),None));known=False;continue
        _,k,x=min(V,key=lambda z:z[:2]);changed|=k!=incumbent
        # This specific feasible post-choice upper; use its own lower
        # for reported realized-strategy box, not optimistic other route.
        C[o.name]=(k,o.probe+x)
    boxes=[x for k,x in C.values()]
    result=dict(outcomes={n:dict(route=k,cost=x.as_dict())for n,(k,x)in C.items()},expected_value=None)
    if pure and known and not changed:
        return dict(result,decision="no probe",reason="pure observation leaves all selected post-decisions unchanged")
    if known and all(x.hi is not None and x.hi<no_probe.lo for x in boxes):
        return dict(result,decision="robust adopt",reason="all outcomes strictly improve full cost")
    # Without probabilities or tighter joint outcome bounds, unknown
    # remains unknown; keep exact no-probe action by default.
    return dict(result,decision="no certified probe",reason="full outcome improvement unresolved")

class Meter:
    """Optional aggregate measurement around one already authorized
    complete operation/path. No new computation or replay. Exact
    elapsed sample and counter deltas; NOT a future timing bound.
    Caller chooses disjoint setup/run/verification scopes and charges
    instrumentation itself. Existing stable readers unchanged.
    """
    def __init__(self,L,route,stage,extent):
        from jmr_online import Limits as Bytes
        from joint_latent_parse import Limits as Cells
        if isinstance(L,Bytes):self.unit="named_bytes"
        elif isinstance(L,Cells):self.unit="named_vector_cells"
        else:raise ValueError("actual supported owner resource carrier")
        self.L=L;self.route=route;self.stage=stage;self.extent=extent;self.result=None
    def _now(self):
        L=self.L
        return (L.n,L.resident,L.peak,dict(L.stats))if self.unit=="named_bytes"else(L.used,L.live,L.peak,{})
    def __enter__(self):
        self.start=perf_counter_ns();self.before=self._now();return self
    def __exit__(self,typ,val,tb):
        # Include initial/final telemetry in sampled interval. Actual
        # cumulative peak is NOT a stage-local peak, and bytes/cells
        # are different units. Never turn measurement into a bound.
        try:
            n,b,p,D=self.before;m,a,q,E=self._now()
            delta={k:v-D.get(k,0)for k,v in E.items()if v!=D.get(k,0)}
            after=perf_counter_ns()
            self.result=dict(route=self.route,stage=self.stage,elapsed_ns=after-self.start,
                work=m-n,work_stages=delta,success=typ is None,observed_exception=None if typ is None else typ.__name__,
                resource_unit=self.unit,named_before=b,named_after=a,cumulative_peak_before=p,
                cumulative_peak_after=q,future_cost_bound=None)
        except MemoryError:
            # Telemetry failure cannot change already committed owner
            # output, and is not a valid measurement.
            self.result=None
        return False

