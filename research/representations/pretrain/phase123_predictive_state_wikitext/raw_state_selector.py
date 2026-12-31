"""Actual raw architecture/state edit admission and computation choice.
Empirical MDL, population confidence, semantic target guarantees and
resource units remain separate. No generated state maps/weight fit.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import prod
from raw_predictive_certify import interval,endpoints

@dataclass(frozen=True)
class Bounds:
    lo:F;hi:F
    def __post_init__(self):
        a,b=F(self.lo),F(self.hi)
        if a>b:raise ValueError("ordered actual enclosure")
        object.__setattr__(self,'lo',a);object.__setattr__(self,'hi',b)
    def minus(self,x):
        x=x if isinstance(x,Bounds)else Bounds(x,x)
        return Bounds(self.lo-x.hi,self.hi-x.lo)
    def plus(self,x):
        x=x if isinstance(x,Bounds)else Bounds(x,x)
        return Bounds(self.lo+x.lo,self.hi+x.hi)

class Counts:
    """Observed raw sequence counts on actual causal signature cells.
    Valid unrestricted row-likelihood upper iff each descendant's
    complete proper predictive row constant inside every signature
    cell (include frozen base predictive row/leaf and ALL other
    candidate varying state interfaces). Current state labels alone
    not sufficient if edit changes later causal trajectories.
    """
    def __init__(self):self.A=defaultdict(Counter);self.n=0
    def add(self,signature,base_leaf,y,count=1):
        if type(count)!=int or count<1:raise ValueError("actual nonnegative occurrence multiplicity")
        self.A[signature,base_leaf][y]+=count;self.n+=count
    def log_upper(self,log,bits,*,certified_signature):
        if not certified_signature:raise ValueError("no valid all-descendant row signature proof")
        lo=hi=F(0);D=1<<bits
        for C in self.A.values():
            n=sum(C.values())
            for y,k in C.items():
                a,b=log(F(k,n),bits);lo+=F(k*a,D);hi+=F(k*b,D)
        # This is an *interval for exact unrestricted MLE value*,
        # not lower witness for actual coded candidate. Only hi upper.
        return Bounds(lo,min(F(0),hi))
    def merge(self,map_state):
        """Actual fixed occurrence partition diagnostic, not dynamic
        state-edit score unless causal routes really unchanged."""
        R=Counts()
        for (s,b),C in self.A.items():
            for y,n in C.items():R.add(map_state(s),b,y,n)
        return R
    def report(self):return dict(raw_events=self.n,cells=len(self.A),singleton_cells=sum(sum(c.values())==1 for c in self.A.values()),outcome_records=sum(map(len,self.A.values())))

def pst_gain(old,new,raw_lo,raw_hi,bits):
    """Actual full all-use PST1 Tape.score raw directed gain ticks.
    Fee computed from actual complete portable checkpoint wires,
    never duplicate add branch already-paid score."""
    a=bytes(old)if isinstance(old,(bytes,bytearray))else old.wire();b=bytes(new)if isinstance(new,(bytes,bytearray))else new.wire();r=Bounds(F(raw_lo,1<<bits),F(raw_hi,1<<bits));fee=8*(len(b)-len(a))
    return r.minus(fee),dict(old_bytes=len(a),new_bytes=len(b),fee_bits=fee,raw_gain=r)
def branch_paid_upper(logmass_upper,code_lower_bytes,old_logmass,old_cp_bytes):
    """All descendant raw upper on same actual source, actual full
    code lower. old_logmass is directed actual incumbent log2 mass.
    Trivial logmass_upper=0 valid if no semantic row relaxation."""
    if type(code_lower_bytes)!=int or code_lower_bytes<0 or type(old_cp_bytes)!=int or old_cp_bytes<0:raise ValueError("actual physical code bound")
    if F(logmass_upper)>0 or old_logmass.hi>0:raise ValueError("raw logmass convention")
    return F(logmass_upper)-old_logmass.lo-8*(code_lower_bytes-old_cp_bytes)

@dataclass(frozen=True)
class Edit:
    ident:object
    paid:Bounds # actual realized relative source MDL gain
    complete:bool # actual full all-use candidate score & CP
    proper:bool # actual semantic/model proof
    semantic_same:bool=False
    population_lower:F|None=None # actual predictable expected raw gain minus declared fee if required
    target_certified:bool=False # external semantic/independent quality premise
    resources:tuple=() # actual full costs [(unit,Bounds)], no hidden additive assumption
    def __post_init__(self):
        A=tuple(self.resources)
        if len({k for k,v in A})!=len(A)or any(v.lo<0 for k,v in A):raise ValueError("actual resource intervals")
        if self.semantic_same and (not self.proper or not self.complete):raise ValueError("certified same-law actual edit")
        if self.population_lower is not None:object.__setattr__(self,'population_lower',F(self.population_lower))
        object.__setattr__(self,'resources',A)

def same_law_edit(ident,old_wire,new_wire,resources,*,target_care=False):
    """Caller supplies actual independent semantic equality proof,
    not equality of empirical counts. Raw log gain zero exactly;
    whole observed score derived without repeated source replay."""
    fee=8*(len(new_wire)-len(old_wire));v=F(-fee)
    return Edit(ident,Bounds(v,v),True,True,True,v,bool(target_care),tuple(resources))
def actual_pst_edit(ident,old,new,raw_lo,raw_hi,bits,resources,*,proper,complete,population_lower=None,target_certified=False):
    paid,receipt=pst_gain(old,new,raw_lo,raw_hi,bits)
    E=Edit(ident,paid,bool(complete),bool(proper),False,population_lower,target_certified,tuple(resources))
    return E,receipt
def expected_paid_from_ledger(ledger,i,actual_fee_bits,*,same_workload):
    # Ledger lower concerns cumulative predictable raw gain of its
    # issued events, not arbitrary future workload. Caller certifies
    # relation to actual MDL comparison workload and code fee.
    if not same_workload:return None
    return ledger.confidence(i)['predictable_expected_gain_lower']-F(actual_fee_bits)

def feasibility(resources,caps):
    C=dict(caps);R=dict(resources)
    if any(F(v)<0 for v in C.values()):raise ValueError("actual remaining resource limits")
    impossible=tuple(k for k,v in C.items()if k in R and R[k].lo>F(v))
    uncertain=tuple(k for k,v in C.items()if k not in R or R[k].hi>F(v))
    return ('infeasible'if impossible else'unresolved'if uncertain else'feasible'),impossible,uncertain

def admit(edit,caps,*,mode='mdl',incumbent_resources=(),resource_objectives=()):
    """Empirical paid acceptance only for complete proper actual CP.
    Population/target criteria require separate evidence; no conversion
    of NLL gain into correct-answer claim."""
    if mode not in ('mdl','population','target'):raise ValueError("declared decision scope")
    f,dead,unknown=feasibility(edit.resources,caps)
    if f=='infeasible':return dict(status='resource excluded',violations=dead)
    # Exact same-law representation can win at equal MDL score via
    # actual Pareto resource saving, no source replay. Target scope
    # still requires its full semantic care certificate.
    if f=='feasible' and edit.semantic_same and edit.paid.lo>=0 and resource_objectives:
        A=dict(edit.resources);B=dict(incumbent_resources)
        if all(k in A and k in B and A[k].hi<=B[k].lo for k in resource_objectives)and any(A[k].hi<B[k].lo for k in resource_objectives):
            if mode!='target' or edit.target_certified:return dict(status='accept',scope='exact same-law Pareto representation',paid=edit.paid)
    if edit.paid.hi<=0:return dict(status='no strict source MDL gain',paid=edit.paid)
    if f!='feasible'or not edit.complete or not edit.proper or edit.paid.lo<=0:return dict(status='source unresolved',uncertain_resources=unknown,paid=edit.paid)
    if mode=='population'and (edit.population_lower is None or edit.population_lower<=0):return dict(status='empirical paid only; expected advantage unresolved')
    if mode=='target'and not edit.target_certified:return dict(status='empirical paid only; target guarantee unresolved')
    return dict(status='accept',scope=mode,paid=edit.paid,population_lower=edit.population_lower,target_certified=edit.target_certified)
def dominates(a,b,resource_objectives):
    """Robust Pareto dominance when no scalar exchange rate given."""
    A=dict(a.resources);B=dict(b.resources)
    if a.paid.lo<b.paid.hi or any(k not in A or k not in B or A[k].hi>B[k].lo for k in resource_objectives):return False
    return a.paid.lo>b.paid.hi or any(A[k].hi<B[k].lo for k in resource_objectives)

def binary_information(gain,compute_fee=None,*,available_without_probe=False):
    """Prior-free perfect-information upper for ONE uncertain action
    vs incumbent (utility difference interval). If either action can
    already be executed, maximal EVPI over all priors is harmonic
    crossing-zero bound. If evaluation is REQUIRED to unlock action,
    only constructive upside max(0,U) is safe. Additional shared
    downstream effects require general scenario calculation."""
    l,u=gain.lo,gain.hi
    if available_without_probe:
        U=(-l)*u/(u-l)if l<0<u else F(0)
        deterministic_regret=min(max(F(0),-l),max(F(0),u))
        randomized_regret=U
        R=dict(perfect_information_upper=U,deterministic_minimax_regret=deterministic_regret,randomized_minimax_regret=randomized_regret,
            min_possible_evpi=F(0),scope='both actions already admissible')
    else:
        U=max(F(0),u);R=dict(perfect_information_upper=U,guaranteed_unlock_value=max(F(0),l),scope='probe required for new action')
    if compute_fee is None:return dict(R,status='units not converted; no speculative scalar decision')
    c=compute_fee if isinstance(compute_fee,Bounds)else Bounds(compute_fee,compute_fee)
    if c.lo<0:raise ValueError("full actual computation cost")
    if U<=c.lo:return dict(R,status='no prior gives strictly positive net probe value',full_fee=c)
    if not available_without_probe and max(F(0),l)>c.hi:return dict(R,status='guaranteed net unlock improvement',full_fee=c)
    return dict(R,status='potential only; prior/robust contract or actual resource choice needed',full_fee=c)

def evidence_remaining(evidence,threshold,max_gaps,*,positive_test_support):
    """A bound on this bounded-score test LEDGER, not all possible
    learning. For a future certified endpoint gap |d|<=g<=1, either
    outcome increments target rejection log evidence <=2g−g²/2.
    Strictly positive test support premise excludes logical zero
    event elimination outside the martingale threshold."""
    z=F(evidence);K=F(threshold);G=tuple(map(F,max_gaps))
    if any(not 0<=g<=1 for g in G):raise ValueError("actual gap envelope")
    U=z+sum((2*g-g*g/2 for g in G),F(0))
    return dict(upper_evidence=U,threshold=K,ledger_rejection_impossible=bool(positive_test_support and U<K),scope='this certificate only')

@dataclass(frozen=True)
class World:
    ident:object
    values:tuple # [(action,scalar utility in declared common unit)]
    feasible:tuple # actual pathwise action IDs under full resource
    def __post_init__(self):
        A=tuple((a,F(v))for a,v in self.values)
        if len({a for a,v in A})!=len(A)or not set(self.feasible)<=set(a for a,v in A):raise ValueError("joint scenario utilities/feasibility")
        object.__setattr__(self,'values',A);object.__setattr__(self,'feasible',tuple(self.feasible))

@dataclass(frozen=True)
class Probe:
    outcomes:tuple # [(world ID,observed outcome ID)]
    fee:tuple # [(world ID,full sunk scalar cost, incl failed/unknown)]
    available:tuple # [(outcome ID,actions feasible with actual remainder contract)]
    feasible_worlds:tuple # full probe itself fits hard pathwise resource
class Decision:
    """Finite JOINT uncertainty scenarios, no independent marginal
    score/cost guesses. Values use an explicitly declared common
    utility unit; resource feasibility full pathwise. If preparation
    changes action residual utility/cost, use distinct action IDs
    for before/after paths. Probe includes
    all consequences, not only lucky successful implementation.
    """
    def __init__(self,worlds,immediate,probe):
        self.W=tuple(worlds);self.at={w.ident:w for w in self.W};self.A=tuple(immediate)
        if not self.W or len(self.at)!=len(self.W):raise ValueError("actual possible world set")
        if not set(probe.feasible_worlds)<=set(self.at):raise ValueError('actual probe feasibility')
        self.probe_feasible=set(probe.feasible_worlds)==set(self.at)
        self.O=dict(probe.outcomes);self.C={k:F(v)for k,v in probe.fee};self.P={o:tuple(a)for o,a in probe.available}
        if len(self.O)!=len(probe.outcomes)or len(self.C)!=len(probe.fee)or len(self.P)!=len(probe.available):raise ValueError('duplicate probe scenario receipt')
        if set(self.O)!=set(self.at)or set(self.C)!=set(self.at)or any(v<0 for v in self.C.values())or set(self.P)!=set(self.O.values()):raise ValueError("complete probe outcomes and full cost")
        self.groups=defaultdict(list)
        for w in self.W:self.groups[self.O[w.ident]].append(w.ident)
    def actions(self,I,A):
        return tuple(a for a in A if all(a in self.at[i].feasible for i in I))
    def value(self,i,a):return dict(self.at[i].values)[a]
    def choose(self,*,criterion,prior=None,oracle=None):
        if criterion not in ('bayes','maximin','minimax_regret'):raise ValueError("explicit decision criterion")
        if criterion=='bayes':
            if prior is None:raise ValueError("no invented source prior")
            P={i:F(v)for i,v in prior.items()}
            if set(P)!=set(self.at)or any(v<0 for v in P.values())or sum(P.values())!=1:raise ValueError("actual joint prior")
        elif criterion=='minimax_regret':
            if oracle is None or set(oracle)!=set(self.at):raise ValueError("actual full-cost clairvoyant comparator contract")
            O={i:F(v)for i,v in oracle.items()}
        def score(I,V):
            if criterion=='bayes':
                z=sum(P[i]for i in I);return sum((P[i]*V[i]for i in I),F(0))/z if z else F(0)
            if criterion=='maximin':return min(V.values())
            if any(O[i]<V[i]for i in I):raise ValueError("regret reference excludes available action")
            return -max(O[i]-V[i]for i in I)
        def best(I,A,fee):
            R=[]
            for a in self.actions(I,A):
                V={i:self.value(i,a)-fee(i)for i in I};R.append((score(I,V),a,V))
            if not R:raise ValueError("no pathwise feasible fallback")
            return max(R,key=lambda q:q[0])
        I=tuple(self.at);v,a,X=best(I,self.A,lambda i:F(0));policy={};Y={}
        if not self.probe_feasible:return dict(criterion=criterion,immediate_action=a,immediate_value=v,recommendation='immediate',reason='probe not robust pathwise feasible')
        for o,J in self.groups.items():
            _,b,V=best(J,self.P[o],lambda i:self.C[i]);policy[o]=b;Y.update(V)
        u=score(I,Y)
        return dict(criterion=criterion,immediate_action=a,immediate_value=v,probe_policy=policy,probe_value=u,net_value=u-v,
            pointwise_probe_dominates=all(Y[i]>=X[i]for i in I)and any(Y[i]>X[i]for i in I),recommendation='probe'if u>v else'immediate')

def affected_paid_upper(old_affected,fee_lower_bits,*,certified_unaffected,refined_logmass_upper=0):
    """Sparse source score bound from ACTUAL all-potential-affected
    occurrence superset. Every other causal conditional probability
    under each descendant exactly equals incumbent on observed
    history, including downstream state propagation/reconvergence.
    Optional refined count MLE upper for these affected positions.
    """
    if not certified_unaffected:raise ValueError("no exact downstream unchanged certificate")
    if old_affected.hi>0 or F(refined_logmass_upper)>0:raise ValueError("actual raw logmass convention")
    return F(refined_logmass_upper)-old_affected.lo-F(fee_lower_bits)

@dataclass(frozen=True)
class Branch:
    ident:object
    upper:F # SAME realized paid score reference as incumbent
    def __post_init__(self):object.__setattr__(self,'upper',F(self.upper))
@dataclass(frozen=True)
class OutcomeBound:
    ident:object
    updates:tuple # [(branch ID,new certified upper)] or None=fully settled
    incumbent_lower:F # guaranteed actual feasible lower after outcome
    resources:tuple # full probe+residual costs for this outcome
    fee:Bounds|None=None # common scalar only if actual conversion
    best_new_upper:F|None=None # max newly deployable paid merit incl all side effects
    def __post_init__(self):
        object.__setattr__(self,'incumbent_lower',F(self.incumbent_lower))
        if self.best_new_upper is not None:object.__setattr__(self,'best_new_upper',F(self.best_new_upper))
        if len({k for k,v in self.updates})!=len(self.updates)or len({k for k,v in self.resources})!=len(self.resources)or any(v.lo<0 for k,v in self.resources)or self.fee is not None and self.fee.lo<0:raise ValueError("actual outcome receipts")
class BranchReview:
    """Data-dependent safe pruning and full-outcome probe certificate.
    All possible descendant architectures (incl joint edits/reusable
    preparation side consequences) must already be covered by branch
    envelopes. Unknown/refusal outcome retains previous unresolved
    bound. This minimizes a certified residual UPPER, not necessarily
    the actual tight minimax regret unless joint uncertainty proves it.
    """
    def __init__(self,incumbent_lower,branches,caps):
        self.L=F(incumbent_lower);B=tuple(branches);self.U={x.ident:x.upper for x in B};self.caps=dict(caps)
        if len(self.U)!=len(B):raise ValueError("distinct actual branch domains")
    def residual(self,L=None,U=None):
        L=self.L if L is None else F(L);U=self.U if U is None else U
        return max(F(0),max(U.values(),default=L)-L)
    def excluded(self):return tuple(k for k,v in self.U.items()if v<=self.L)
    def review(self,affected,outcomes,*,complete_outcomes,all_side_effects_covered):
        A=set(affected);O=tuple(outcomes)
        if not complete_outcomes or not all_side_effects_covered:raise ValueError("incomplete joint probe consequences")
        if not A<=set(self.U)or not O or len({o.ident for o in O})!=len(O):raise ValueError("actual branch/outcome domains")
        old=self.residual();optimistic=max(F(0),max((self.U[k]for k in A),default=self.L)-self.L);R=[];all_fees=True;no_strict=True
        for o in O:
            D=dict(self.U);L=max(self.L,o.incumbent_lower)
            for k,v in o.updates:
                if k not in A:raise ValueError("unaccounted probe branch consequence")
                if v is None:del D[k] # actual fully settled branch proof
                else:
                    v=F(v)
                    if v>D[k]:raise ValueError("outcome does not tighten actual bound")
                    D[k]=v
            f,im,un=feasibility(o.resources,self.caps);r=self.residual(L,D)
            gain=optimistic if o.best_new_upper is None else max(F(0),o.best_new_upper-self.L)
            if gain>optimistic:raise ValueError("omitted side action in prior upper")
            all_fees&=o.fee is not None
            if o.fee is None or gain>o.fee.lo:no_strict=False
            R.append(dict(id=o.ident,remaining_regret_upper=r,possible_new_gain=gain,resources=f,violations=im,uncertain=un,
                fee=o.fee,net_regret_upper=None if o.fee is None else r+o.fee.hi))
        worst=max(r['remaining_regret_upper']for r in R);safe=all(r['resources']=='feasible'for r in R)
        net=max(r['net_regret_upper']for r in R)if all_fees else None
        status=('probe not robust pathwise feasible'if not safe else
            'score-excluded no speculative source gain'if optimistic<=0 else
            'no strictly positive net source probe for any prior'if all_fees and no_strict else
            'certified regret UPPER improvement after full cost'if net is not None and net<old else
            'residual upper improvement; scalar cost unspecified'if net is None and worst<old else
            'potential only / unresolved')
        return dict(status=status,initial_regret_upper=old,prior_free_possible_gain_upper=optimistic,
            worst_remaining_regret_upper=worst,worst_after_full_scalar_cost=net,all_outcomes=tuple(R),
            scope='finite source paid objective; not target correctness or actual minimax equality')

def pst_progress_edit(ident,old_wire,new_wire,receipt,resources,*,proper=True,complete=True,population_lower=None,target_certified=False):
    """Bind actual PST acquire progress callback's already paid receipt.
    No duplicate CP serialization or full raw replay. Caller must bind
    the actual decoded candidate CP and same frozen source evidence."""
    p=receipt;bits=p['bits'];scale=1<<bits;fee=8*(len(new_wire)-len(old_wire))*scale
    if p['fee']!=fee or p['raw_lo']-fee!=p['paid_lo']:raise ValueError("actual PST receipt fee binding")
    return actual_pst_edit(ident,old_wire,new_wire,p['raw_lo'],p['raw_hi'],bits,resources,proper=proper,complete=complete,population_lower=population_lower,target_certified=target_certified)
def pst_search_envelope(report):
    """Already PAID directed upper from actual offered PST source
    search. Wider/joint offers explicitly unresolved; None residual
    never silently interpreted as exact exhaustion."""
    d=1<<report['bits'];z=F(report['paid_lower'],d);U=F(report['global_paid_upper'],d);r=report.get('finite_offered_residual_upper',report.get('finite_map_residual_upper'))
    if U<z:raise ValueError("actual score bound")
    return dict(known_paid_lower=z,global_possible_paid_upper=U,finite_offered_residual_upper=None if r is None else F(r,d),
        finite_offered_upper_known=r is not None,global_architecture_certified=False,status=report['status'],actual_cp_cap=report.get('cp_cap'),work=report.get('work'),peak_named=report.get('peak_named'))

def pst_ratio_range(old_row,new_row,base_prob,log,bits,alphabet=tuple(range(256)),work=None):
    """Predictable gain range for actual sparse PST positive reserves
    Q=(b B+u_y)/Z. Only union of sparse extra-byte supports queried
    from frozen base, not full 256 rows. Ratio as function of p=B(y)
    is fractional linear with derivative constant sign; endpoints
    suffice for certified exact/directed interval. For all outside
    union ratio is constant b1 Z0/(b0 Z1)."""
    A=tuple(alphabet);B=dict(old_row.extra);Q=dict(new_row.extra);E=set(B)|set(Q)
    if not A or not E<=set(A)or old_row.base<=0 or new_row.base<=0:raise ValueError("actual proper residual rows")
    z0=old_row.total;z1=new_row.total;R=[]
    if len(E)<len(set(A)):
        p=F(new_row.base*z0,old_row.base*z1);R.append(log(p,bits))
    for y in sorted(E):
        if work is not None:work.charge(1,kind='predictable_sparse_range')
        l,h=interval(base_prob(y))
        if l<=0:raise ValueError("actual positive base lower for gain range")
        def ratio(p):return (new_row.base*p+Q.get(y,0))*z0/((old_row.base*p+B.get(y,0))*z1)
        a,b=ratio(l),ratio(h);R.append((log(min(a,b),bits)[0],log(max(a,b),bits)[1]))
    s=1<<bits
    return Bounds(F(min(a for a,b in R),s),F(max(b for a,b in R),s))
def pst_predictable_budget(old,new,exposures,base_probability,log,bits,work=None):
    """Actual chronological source replay exposure counts (s_old,
    s_new,base_leaf)->count, pre-byte states. Each range is a fixed
    causal function of these, irrespective of later outcome. Can
    collect these counts IN existing Tape.score, no second raw pass.
    Base callback (leaf,byte)->exact prob or directed enclosure,
    actual base preparation paid separately."""
    V=F(0);n=0
    for (s,t,l),k in exposures.items():
        if type(k)!=int or k<0:raise ValueError("actual exposure multiplicity")
        if not k:continue
        R=pst_ratio_range(old.rows[s],new.rows[t],lambda y:base_probability(l,y),log,bits,work=work)
        V+=k*(R.hi-R.lo)**2;n+=k
    return V,n
def pst_expected_certificate(old_wire,new_wire,raw_lo,raw_hi,bits,V,delta,*,base_independent,source_count,expected_count,actual_fee=True,descriptor=None):
    """Agnostic predictable expected gain lower from same chronological
    replay aggregate and actual predictable V. No true-class premise.
    If base was FIT-selected, actual joint CP description paid (or
    caller-certified fixed prefix-free descriptor). No claim target."""
    from raw_predictive_gain import best_parameter
    from raw_predictive_certify import blob,positive_threshold
    if source_count!=expected_count:raise ValueError("same raw workload exposure accounting")
    A=bytes(old_wire);B=bytes(new_wire)
    C=(B if base_independent else blob(A)+blob(B))if descriptor is None else bytes(descriptor)
    # Custom descriptor must be actual fixed causal pair decoder,
    # caller certified, prefix framed here as universal byte code.
    L=8*len(blob(C));K=positive_threshold(delta);k,p,t=best_parameter(F(V),L+K);g=Bounds(F(raw_lo,1<<bits),F(raw_hi,1<<bits));fee=8*(len(B)-len(A))if actual_fee else 0
    return dict(observed_raw_gain=g,predictable_expected_paid_lower=g.lo-p-fee,confidence_penalty=p,code_prior_bits=L,
        exponent=k,trials=t,V=F(V),raw_events=source_count,actual_fee_bits=fee,scope='same predictable observed raw workload only')

def state_capacity_upper(public_counts,log,bits,*,state_count=None,active_bits=None,certified_interface=False,certified_prefix_state_code=False):
    """Global source raw logmass upper when every descendant row
    depends only on actual public context C and its PREDICTIVE state
    (not hidden HMM state count). Empirical conditional entropy
    gives log P_new <= MLE(Y|C)+sum_c n_c log2 m_c.
    Active state code budget alternative uses conditional Kraft
    per public context; must include actual variable-width length
    information, and be a uniform upper across descendants, not CP.
    Works even if full causal state trajectories change.
    """
    if not certified_interface:raise ValueError("actual public/predictive interface")
    E=public_counts.log_upper(log,bits,certified_signature=True);V=[] # exact public-ONLY comparator MLE, not direct descendant upper
    if state_count is not None:
        d=1<<bits;v=F(0)
        for c,C in public_counts.A.items():
            m=state_count[c]if isinstance(state_count,dict)else state_count
            if type(m)!=int or m<1:raise ValueError("finite actual predictive state cap")
            v+=F(sum(C.values())*log(F(m),bits)[1],d)
        V.append(v)
    if active_bits is not None:
        if not certified_prefix_state_code or F(active_bits)<0:raise ValueError("actual conditional prefix-free active state code budget")
        V.append(F(active_bits))
    if not V:return F(0)
    return min(F(0),E.hi+min(V))

def settlement_plan(incumbent_lower,branches,costs,caps,*,guaranteed_settlement,certified_additive_cost):
    """Robust finite B&B planning under actual hard resource limits.
    Only branches with guaranteed COMPLETE settlement and certified
    additive nonnegative full costs; otherwise use BranchReview
    joint outcomes (shared preparation/refusal must not fake additivity).
    Minimizes residual UPPER certificate pessimistically holding
    incumbent lower fixed. To get residual <=r, every branch
    U>L+r must be settled, so process descending complete tie groups.
    Exact costs => optimal in this named bound/cost problem; cost
    upper receipts => robust feasible plan, not unknown true optimum.
    """
    if not guaranteed_settlement or not certified_additive_cost:raise ValueError("actual complete additive settlement contract")
    L=F(incumbent_lower);B=tuple(branches);C=dict(caps);R={i:dict(v)for i,v in costs.items()}
    if len({b.ident for b in B})!=len(B)or set(R)!=set(b.ident for b in B):raise ValueError("actual branch cost identities")
    G=defaultdict(list)
    for b in B:
        if b.upper>L:G[b.upper].append(b.ident)
    sums={k:Bounds(0,0)for k in C};take=[];defer=[]
    for u,I in sorted(G.items(),reverse=True):
        Q=dict(sums)
        for i in I:
            for k in C:
                if k not in R[i]or R[i][k].lo<0:raise ValueError("actual additive resource cost")
                Q[k]=Q[k].plus(R[i][k])
        f,dead,unknown=feasibility(Q.items(),C)
        if f!='feasible':
            defer.extend(I);break # no subset of equal-upper group improves max residual
        sums=Q;take.extend(I)
    active=set(take);remaining=max(F(0),max((b.upper for b in B if b.ident not in active),default=L)-L)
    return dict(settle=tuple(take),residual_upper=remaining,actual_full_cost_bounds=tuple(sums.items()),first_unsettled_tie_group=tuple(defer),
        scope='certified residual upper under fixed incumbent/pessimistic no new gain; replan after actual outcomes')

