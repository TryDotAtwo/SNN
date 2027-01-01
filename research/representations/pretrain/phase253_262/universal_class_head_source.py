"""Actual same-input universal class-head source acquisition.

Reads training owner's immutable complete joint_key_head.Panel only.
Query law fixed by independently decoded full JQU1/JQG2; output
posterior updates exact positive joint factors. For full source evidence,
actual causal public chart fixed, conditional likelihood factors commute:
can contract independent actual class-scope connected components in
one batch, same final posterior. NOT chronological prefix predictions.
No source data or model fitting runs here.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from bayesian_marked_forest import (Refused,ONE,pair,guard,add,div,mul,
                                    u,rational)
from universal_class_head import Head,route,panel_frame,blob
from segment_latent_state import upper_state

@dataclass(frozen=True)
class RowBound:
    query:tuple
    answer:tuple # actual adaptive conditional relative log ticks bound
    keys:tuple

@dataclass(frozen=True)
class Component:
    frames:tuple
    keys:tuple
    geometry:tuple # actual source occurrence count, factor rows, scope incidences
    bounds:tuple

@dataclass(frozen=True)
class Plan:
    owner:object
    model:object
    rate:F
    bits:int
    query:tuple
    rows:tuple
    components:tuple
    exposures:tuple
    active_occurrences:int
    held:int
    def close(self,L):L.release(self.held)

def _ticks(x,bits):
    from predictive_state_operations import ticks
    return ticks(x[0],bits)[0],ticks(x[1],bits)[1]

def _plus(a,b):return a[0]+b[0],a[1]+b[1]

def _optional_bounds(x,S):
    # log2((1+exp2(x))/2) between max(0,x)-1 and max(0,x)
    return max(0,x[0])-S,max(0,x[1])

def _frame_bounds(M,f,rate,L,bits):
    p=pair(f.current,L);o=pair(f.old,L);By=pair(f.old_answer,L)
    if not 0<p[0]<=p[1]<=1 or not 0<o[0]<=o[1]<=1 or not 0<By[0]<=By[1]<=1:raise ValueError("actual directed stopped source targets")
    if not f.n:
        Q=add((1-rate,1-rate),mul((rate,rate),div(o,p,L),L),L);A=(0,0);K=()
    else:
        a=M.attachments[0].namespace
        C=route(M.mode,(((a,c),rate*F(h,f.n))for c,h in f.classes))
        z=sum((v for _,v in C),F(0));guard(L,z)
        Q=add((1-rate,1-rate),div((z,z),p,L),L)
        K=tuple(k for k,v in C)
        if not z:A=(0,0)
        else:
            b=(1-rate)*p[0];x=b/(b+z)
            u0=1+z/(b+z)*(1/By[0]-1);guard(L,x,u0)
            # Every proper actual class row's target ratio lies between
            # old-branch conditional weight and max literal target 1/By.
            A=_ticks((x,u0),bits);A=f.count*A[0],f.count*A[1]
    q=_ticks(Q,bits);q=f.count*q[0],f.count*q[1]
    return RowBound(q,A,K)

def plan(P,M,base_query_cp,L,*,source_token,old_token,owner_certified=False):
    """Complete cheap source geometry/upper before posterior work.
    Owner cert actual chronological prior query and answer target
    chart, fixed same input law independent of adaptive head state."""
    if not owner_certified or source_token!=P.source_token or old_token!=P.old_token or P.answers!=M.answers or not P.rows:
        raise ValueError("actual complete immutable same-model source panel")
    rate=M.panel_rate(base_query_cp)
    if not 0<rate<1:raise ValueError("actual positive new query old reserve")
    bits=P.bits;rows=[];H=list(range(len(P.rows)));owner={};exp=defaultdict(int);held=len(H);L.take(held)
    Q=(0,0);N=0
    def find(i):
        while H[i]!=i:H[i]=H[H[i]];i=H[i]
        return i
    def join(i,j):
        a,b=find(i),find(j)
        if a!=b:H[max(a,b)]=min(a,b)
    try:
        for i,f in enumerate(P.rows):
            L.charge(1+len(f.classes));x=_frame_bounds(M,f,rate,L,bits);Q=_plus(Q,x.query)
            n=4+len(x.keys)+sum(map(len,x.keys));L.take(n);held+=n;rows.append(x)
            if not x.keys:continue
            N+=f.count
            for k in x.keys:
                if k in owner:join(i,owner[k])
                else:L.take(3+len(k));held+=3+len(k);owner[k]=i
                exp[k]+=f.count
        G=defaultdict(list)
        for i,x in enumerate(rows):
            if x.keys:L.take(1);held+=1;G[find(i)].append(i)
        C=[]
        for I in G.values():
            K=tuple(sorted({k for i in I for k in rows[i].keys}))
            l=sum(rows[i].answer[0]for i in I);h=sum(rows[i].answer[1]for i in I)
            v=(sum(P.rows[i].count for i in I),len(I),sum(len(rows[i].keys)for i in I))
            n=6+len(I)+len(K);L.take(n);held+=n
            C.append(Component(tuple(I),K,v,(l,h)))
        return Plan(P,M,rate,bits,Q,tuple(rows),tuple(C),tuple(sorted(exp.items())),N,held)
    except BaseException:L.release(held);raise

def kt_regret(plan,L):
    """Uniform upper on KT code regret versus ANY fixed proper rows
    with same input/route law. A complete latent path uses at most one
    active class row per answer. Actual per-row exposure caps and total
    active occurrences; balance counts to maximize product regret
    (decreasing marginal increments). Ignoring finer frame/class
    incidence is a safe relaxation. Optional model-choice adds 1 bit.
    """
    d=plan.model.K+1;E=tuple(n for k,n in plan.exposures);N=min(plan.active_occurrences,sum(E));S=1<<plan.bits
    if not E:return (0,0)
    from predictive_state_operations import ticks
    l=0;h=max(E)
    # Largest level with sum(min(cap,level))<=N; residual one more
    # on any not-yet-saturated rows (same marginal factor).
    while l<h:
        m=(l+h+1)//2;L.charge(len(E))
        if sum(min(n,m)for n in E)<=N:l=m
        else:h=m-1
    A=[min(n,l)for n in E];r=N-sum(A)
    for i,n in enumerate(E):
        if r and A[i]<n:A[i]+=1;r-=1
    if r:raise AssertionError("actual balanced regret capacities")
    lo=hi=0
    for n in A:
        L.charge(n)
        for j in range(n):
            a,b=ticks(F(2*j+d,2*j+1),plan.bits);lo+=a;hi+=b
    if plan.model.optional:lo+=S;hi+=S
    return lo,hi

def unprocessed_bounds(plan,done,adapt,mixture=None,remaining=None):
    """Full source answer/joint bounds after any evaluated components.
    Product of exact selected-factor evidence and pointwise bounds for
    omitted factors. Source-only contraction, not online prefix.
    Optional global structural switch adds at most 1 bit regret each
    to whole mixture, not per frame."""
    R=[c.bounds for i,c in enumerate(plan.components)if i not in done]if remaining is None else remaining
    a=adapt[0]+sum(x[0]for x in R),adapt[1]+sum(x[1]for x in R)
    if plan.model.optional:a=_optional_bounds(a,1<<plan.bits)
    return a,_plus(plan.query,a)

def can_decide(full,component,fee,incumbent):
    """No guessed prior. Exact factor evaluation can remove at most
    its current log bound width. With other bounds unchanged, could
    either outcome resolve paid compare? (Nonoptional direct case;
    optional mixture nonlinear envelope is handled separately.)"""
    L,U=full;w=component.bounds[1]-component.bounds[0]
    return (L+w-fee>incumbent,U-w-fee<=incumbent)

@dataclass(frozen=True)
class Receipt:
    complete:bool
    components_done:int
    components_total:int
    answer:object
    query:tuple
    joint:object
    full_bounds:tuple
    detached_paid:tuple
    initial_paid:object
    head_increment:int
    code_bytes:int
    state_bytes:object
    state_beta:object
    full_paid_with_state:object
    named:dict
    refusal:object=None

def envelope_wire(H,bits=None):
    """New proper exact state for an actual directed source posterior.
    Factor DAG upper state + actual outer structural weight envelope,
    one-cut whole future β. Query law unchanged. NOT exact original
    state; decoder uses actual new normalized continuation density."""
    E=upper_state(H.B,bits);z=E.wire();beta=E.beta;w=()
    if H.mix is not None:
        R=H.mix.envelope((F(1),beta));beta=R.beta;w=R.weights
    wire=b'JUS1'+H.M.binding()+H.reference+blob(z)+b"".join(rational(x)for x in w)
    return wire,beta

def score(P,M,base_query_cp,L,answer_reference,*,source_token,old_token,
          owner_certified=False,incumbent_paid_lower=None,all_rate_upper=None,upper_certified=False,
          want_state=False,envelope_bits=None,allow_envelope=False,
          component_cost=None):
    """Full exact source evidence and final posterior via actual
    connected-component contraction. Returns H to owner (complete
    model state only if receipt.complete). Query-only detached control
    exact complete; no raw replay. Actual source upper can reject
    before building any posterior. Partial source bound is not
    deployable state. Optional component_cost is actual measured
    resource forecast; otherwise canonical actual source order.
    """
    if not owner_certified:raise ValueError("actual same source/query/answer observer certificate")
    from predictive_state_operations import Refused as WorkRefused
    Z=plan(P,M,base_query_cp,L,source_token=source_token,old_token=old_token,owner_certified=True)
    H=None;refusal=None;done=set();adapt=mixed=(0,0);state=None;beta=None;completed=False
    S=1<<Z.bits;fee=8*(len(M.wire())-len(base_query_cp))*S
    qfee=8*(len(M.query_cp)-len(base_query_cp))*S
    d=(Z.query[0]-qfee,Z.query[1]-qfee)
    try:
        a,b=unprocessed_bounds(Z,done,adapt)
        if all_rate_upper is not None:
            if not upper_certified or type(all_rate_upper)is not int:raise ValueError("actual same offered family all-rate source upper ticks")
            b=b[0],min(b[1],all_rate_upper)
        if incumbent_paid_lower is not None and b[1]-fee<=incumbent_paid_lower:
            refusal="certified full paid upper cannot beat incumbent"
        else:
            H=Head(M,L,answer_reference);active=set(range(len(Z.components)))
            while active:
                if component_cost is None:i=min(active)
                else:
                    # Actual supplied resource comparison. Among probes
                    # that could decide from current robust bound,
                    # use cheapest; absent individually decisive probe,
                    # prefer greater eliminated uncertainty among equal
                    # actual cost. No invented outcome distribution.
                    if M.optional:J=tuple(active)
                    else:
                        _,product_bounds=unprocessed_bounds(Z,done,adapt)
                        J=tuple(j for j in active if incumbent_paid_lower is not None and any(can_decide(product_bounds,Z.components[j],fee,incumbent_paid_lower)))or tuple(active)
                    i=min(J,key=lambda j:(component_cost(Z.components[j]),-(Z.components[j].bounds[1]-Z.components[j].bounds[0]),j))
                C=Z.components[i];D=H.D;R=[];held=0
                try:
                    for k in C.frames:
                        f=P.rows[k];_,W=panel_frame(H,f,Z.rate);r=D.power(H.factor(W,f.target,f.old_answer),f.count)
                        L.take(1);held+=1;R.append(r)
                    T=H.B.stage_relative(D.product(R),answer_reference)
                    V=H.mix.stage((ONE,T.probability))if H.mix is not None else None
                    try:
                        q=_ticks(T.probability,Z.bits);v=q if V is None else _ticks(V.evidence,Z.bits)
                        if V is not None:H.mix.check(V)
                        H.B.commit(T)
                        if V is not None:H.mix.commit(V)
                        H.epoch+=1
                    except BaseException:
                        if V is not None and V.live:H.mix.discard(V)
                        raise
                finally:L.release(held)
                adapt=_plus(adapt,q);mixed=_plus(mixed,v);done.add(i);active.remove(i)
                a,b=unprocessed_bounds(Z,done,adapt)
                if all_rate_upper is not None:b=b[0],min(b[1],all_rate_upper)
                if incumbent_paid_lower is not None and active and b[1]-fee<=incumbent_paid_lower:
                    refusal="certified remaining full paid upper cannot beat incumbent";break
            completed=not active
            if completed:
                a=mixed;b=_plus(Z.query,a)
                if all_rate_upper is not None:b=b[0],min(b[1],all_rate_upper)
                if b[0]>b[1]:raise ArithmeticError("actual verified source upper contradicts exact head evidence")
                if want_state:
                    try:state=H.wire_state();beta=F(1)
                    except Refused:
                        if allow_envelope:state,beta=envelope_wire(H,envelope_bits)
                        else:refusal="likelihood complete, exact posterior snapshot unresolved"
    except (Refused,WorkRefused,MemoryError)as e:refusal=str(e)
    finally:
        a,b=unprocessed_bounds(Z,done,adapt)
        if completed:a=mixed;b=_plus(Z.query,mixed)
        if all_rate_upper is not None:b=b[0],min(b[1],all_rate_upper)
        Z.close(L)
    paid=(b[0]-fee,b[1]-fee)if completed else None
    st=None if state is None else len(state)
    extra=None if paid is None or st is None else tuple(x-8*st*S for x in paid)
    R=Receipt(completed,len(done),len(Z.components),a if completed else None,Z.query,b if completed else None,b,d,paid,
              len(M.wire())-len(M.query_cp),len(M.wire()),st,beta,extra,L.receipt(),refusal)
    return R,H,state

