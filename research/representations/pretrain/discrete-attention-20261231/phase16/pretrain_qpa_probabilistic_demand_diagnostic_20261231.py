"""One predeclared actual frozen FIT question, probabilistic QPA no fit.
Budget = actual complete forward one-operation support envelope; full
model horizon remains, unknown explicit. Two backends same structural
caps and separate absolute CPU diagnostic deadline.
"""
import time,json,hashlib,resource
from fractions import Fraction as F
import gsm_action_planner as R
import pretrain_qpa_probabilistic_demand_20261231 as Q

def frozen_first_fit():
    w=open('gsm_action_policy.bin','rb').read();P=R.Policy.unpack(w);ls=set(P.lit)
    # First admissible record in actual FIT source order, before inference
    # or observing its predicted quality. Mirrors root training eligibility.
    for ident,q,qs,y,pr in R.read_docs('gsm_qtrace.json.gz','gsm8k_train.jsonl'):
        if R.split(q)==0 or R.newsplit(q)==0 or pr is None:continue
        try:S,final=R.flatten(pr,qs)
        except ValueError:continue
        if not S or S[-1][-1]!=F(y):continue
        if not all(R.refclass(rr,ls) for o,A,B,v in S for rr in (A,B)):continue
        return P,q,F(y),w
    raise ValueError('no admitted FIT row')

def envelope(P,q):
    I=R.Info(q,P.phrases);n=I.n;V=len(set(map(F,I.qs))|{F(v) for v in P.lit})
    O=len(P.opset);K=O-1;L=len(P.lit);a=n+int(bool(L))+L
    # All STOP schedules length0 and length1 for every nonSTOP op:
    # root and O-1 one-step control rows, op/operand/STOP ref heads
    # including literal conditional action candidates.
    feature=O*O+(1+2*K)*a+K*(a+1)
    pairs=K*V*V
    # Strong exact forward terminal contraction: static STOP values once,
    # at most V² distinct one-op result records, one dynamic ref.
    refs=V+K*(3*V+V*V)
    return {'feature_action':feature,'control_action':O*O,'native_apply':pairs,
            'reference_reveal':refs,'joint_record':pairs+refs,'cache_records':max(1,pairs)},dict(question_numeric_refs=n,distinct_static_values=V,op_actions=O,literal_actions=L,maxsteps=P.maxsteps)

def frac(x):
    return {'exact':str(x),'decimal':float(x)}

def summarize(out,U,d,target,wall):
    r=Q.rank_bound(out,U,False);f=Q.rank_bound(out,U,True);m=out.get(target,F(0))
    v=sum(p for x,p in out.items() if x is not None)
    return dict(wall_s=wall,known_valid=frac(v),known_fail=frac(out.get(None,F(0))),unknown=frac(U),
                target_lower=frac(m),target_upper=frac(min(F(1),m+U)),
                valid_map_correct=r['winner']==target,valid_map_certified=r['certified'],
                valid_map_lower=frac(r['lower']),valid_map_upper=frac(r['upper']),
                full_map_is_fail=f['winner'] is None,full_map_certified=f['certified'],
                distinct_known_values=len(out)-(None in out),complete=d['complete'],
                full_schedules=d.get('full_schedules',0),partial_schedules=d.get('partial_schedules',0),
                expanded_prefixes=d.get('prefixes',0),exhausted=d.get('exhausted'),work=d.get('work',{}),
                feature_action_evals=d.get('feature_action_evals',0),op_compiles=d.get('op_compiles',0),ref_compiles=d.get('ref_compiles',0),
                schedule_depths=[len(z[0]) for z in d.get('schedule_diagnostics',[])])

def run(deadline_seconds):
    # Explicit resource allocation from coordinating turn, not model tuning.
    assert deadline_seconds>0
    t=time.perf_counter();P,q,target,w=frozen_first_fit();source_s=time.perf_counter()-t
    t=time.perf_counter();limits,e=envelope(P,q);plan_s=time.perf_counter()-t
    # Root greedy baseline, never controls question selection or budget.
    t=time.perf_counter();g=P.predict(q);greedy_s=time.perf_counter()-t
    outcomes={};report={}
    for backend in ('forward','subset'):
        t=time.perf_counter();L=Q.Law(P,q);B=Q.Budget(limits,deadline=t+deadline_seconds)
        a,u,d=Q.channel(L,B,backend=backend,depth=None)
        wall=time.perf_counter()-t
        outcomes[backend]=(a,u,d);report[backend]=summarize(a,u,d,target,wall)
    Fwd={z[0]:z for z in outcomes['forward'][2].get('schedule_diagnostics',[])}
    Bwd={z[0]:z for z in outcomes['subset'][2].get('schedule_diagnostics',[])}
    eq=bound=0
    for k in Fwd.keys()&Bwd.keys():
        _,p,u,_,A=Fwd[k];_,q0,v,_,C=Bwd[k];assert p==q0
        if u==v==0:assert A==C;eq+=1
        elif u==0:assert all(m<=A.get(x,0) for x,m in C.items());bound+=1
        elif v==0:assert all(m<=C.get(x,0) for x,m in A.items());bound+=1
    return dict(policy_sha256=hashlib.sha256(w).hexdigest(),policy_bytes=len(w),
      question_sha256=hashlib.sha256(q).hexdigest(),scope='first admitted FIT question in source order; exact frozen native law; no model fit/test; no answer used for resource/selection',
      source_s=source_s,common_plan_s=plan_s,greedy_s=greedy_s,greedy_defined=g is not None,
      greedy_correct=g==target,deadline_seconds_per_backend=deadline_seconds,resource_limits=limits,
      budget_rationale='complete chronological one-operation native support envelope from actual model alphabet/reference support, separate explicit CPU deadline; full horizon retained, unresolved mass not failure',
      common_completed_schedules_exact_equal=eq,common_partial_vs_complete_bound_controls=bound,
      input=e,backends=report,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
