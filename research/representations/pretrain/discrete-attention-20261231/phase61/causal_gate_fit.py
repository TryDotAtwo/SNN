"""Joint causal gate learning over exact whole positive chart. Native FP
posteriors are proposals; all raw base CTQ state exogenous to parses.
Support-complete auxiliary probe allows OFF births without pretending
zero-posterior EM can discover unreachable paths. No data loader.
"""
from causal_gate_aux import *
from causal_gate_native import Engine,strict_sign,log_interval,reference,value,endpoints
from time import perf_counter
from collections import Counter
from math import log2


def actual(M,K):X=unpack(M.wire(),M.base);X.K=K;return X
def global_model(M,g):return Model(M.base,M.K,odds(g),(),{}, {})
def proposal(M,T,*,deadline,allow_context=True,value_cap=None,state_cap=None,birth_node_cap=None,group_cap=None,max_width=None):
 """One frozen-posterior joint paid auxiliary pass. Exact counts give
 EM lower, native FP counts proposal only. Finite offered group/value
 menu and caps explicit; never global marginal optimum claim."""
 start=perf_counter();M=actual(M,M.K);old=M;L=Counter();V=[];logs=[];cache={}
 if score(M,T) is None:raise ValueError('positive anchor support')
 def row(c,m=1,default=False):
  key=c,m,default
  if key in cache:L['row_cache_hits']+=1;return cache[key]
  if perf_counter()>=deadline:raise Refuse('row proposal deadline')
  q,z=best_row(c,T.S,copies=m,default=default,deadline=deadline);cache[key]=q;L['row_fits']+=1;L['row_values']+=z.get('row_values',0);L['incomplete_rows']+=int(not z['complete']);return q
 def offer(X,Q=None):
  nonlocal M
  z=delta(M,X,T,Q);L['auxiliary_trials']+=1
  if cmp(z)>0:M=X;L['auxiliary_commits']+=1;return True
  return False
 try:
  g=row(T.pooled(T.C),default=True);offer(global_model(M,g));V.append(g)
  if allow_context:
   # Refit default while retaining explicit overrides. OFF default is
   # legal only if every used copy has positive gate in the map.
   p=tuple(q for q in T.C if q not in M.overrides());g=row(T.pooled(p),default=True);offer(assign(M,{},g));V.append(g)
   M=merge_same(M,T);Q=eligible(M,T);L['eligible_contexts']=len(Q);L['auxiliary_context_exclusions']=len(T.C)-len(Q)
   # Unknown first shared dyadic rate: exact conditional finite value
   # menu plus arbitrary subset. All other rational gates remain offered
   # separately in pooled row proposals, not declared globally excluded.
   if Q and not M.overrides() and M.default[1]:
    X,u,z=dyadic_birth(M,T,Q,deadline=deadline,node_cap=birth_node_cap,max_width=max_width);logs.append(dict(kind='dyadic unknown first gate',**z));offer(X)
   Q=eligible(M,T);V.extend((*M.entries,*M.inline.values()));
   if Q:V.append(row(T.pooled(Q)))
   def gross(q):return join(empirical(T.C[q]),negate(T.bag(q,M.gate(q))))
   # Order by exact upper potential (not magnitude of count or optimum
   # expected improvement from an invented prior). Every eligible
   # context remains offered until actual resource cap.
   H=sorted(Q,key=cmp_to_key(lambda a,b:-cmp(gross(a),gross(b))or(a>b)-(a<b)));seen=0
   for q in H:
    if perf_counter()>=deadline or group_cap is not None and seen>=group_cap:break
    c=T.C[q];g=row(c);V.append(g);seen+=1
    offer(assign(M,{q:('i',g)}),(q,));offer(assign(M,{q:None}),(q,))
   L['singletons_offered']=len(H);L['singletons_ranked']=seen
   # Pooled prefix/suffix values of empirical rate order (proposal only,
   # subset choice itself is not constrained to a contiguous interval).
   A=sorted(Q,key=lambda q:(F(T.C[q][1],sum(T.C[q])),q));P=T.pooled(A);x=y=0;cut=0
   for q in A[:-1]:
    if perf_counter()>=deadline or group_cap is not None and seen+cut>=group_cap:break
    a,b=T.C[q];x+=a;y+=b;V.extend((row((x,y)),row((P[0]-x,P[1]-y))));cut+=1
   L['rate_cuts']=cut;L['offered_rate_cuts']=max(0,len(A)-1)
   # Stable value de-duplication retains actual generation order.
   values=tuple(dict.fromkeys(V));L['gate_values_offered']=len(values)
   for g in values:
    if perf_counter()>=deadline or value_cap is not None and L['gate_values_tested']>=value_cap:break
    if g==M.default:continue
    Q=eligible(M,T);X,u,z=subset(M,T,g,Q,deadline=deadline,state_cap=state_cap);L['gate_values_tested']+=1;logs.append(dict(kind='arbitrary subset fixed gate',**z));offer(X)
 except Refuse as e:logs.append(dict(kind='proposal resource refusal',detail=str(e)))
 g=delta(old,M,T);assert cmp(g)>=0
 return M,dict(log=dict(L),details=logs,aux_gain_bits=[str(x)for x in bounds(g,T.S)],seconds=perf_counter()-start,stats=T.log,scope='one monotone offered auxiliary pass, not raw/global optimum')


def compare(E,M,X,P,Q,fee,exact_work_cap):
 z=strict_sign(Q,P,fee)
 if z is not None:return z,'directed mantissa strict comparison'
 if exact_work_cap is not None:
  try:a,_=reference(E.raw,E.ev,M,E.K,exact_work_cap);b,_=reference(E.raw,E.ev,X,E.K,exact_work_cap);r=F(2)**(8*fee);return (1 if b>a*r else -1),'exact Fraction fallback'
  except Refuse:pass
 return None,'directed overlap unresolved'

def seed_reference(M,E,A):
 # No artificial prior: positive seed scale 1/(eligible byte count+1)
 # gives order-one launch opportunities in an all-OFF document. Reuse
 # existing positive default when available. This is a proposal anchor,
 # not an actual accepted model and not a claimed optimum seed.
 seed=M.default if M.default[1]else odds((max(1,E.n),1));g=M.default if M.default[1]else seed
 Z={q:('i',seed)for q,v in M.overrides().items()if not v[1]};return assign(M,Z,g)

def learn(E,initial,seconds,*,allow_context=True,round_cap=None,value_cap=None,state_cap=None,birth_node_cap=None,group_cap=None,max_width=None,exact_work_cap=None):
 """Engine-owned prep charged separately in ledger. Repeated FP E and
 exact entire raw directed chart. Candidate after canonical decode.
 No generation lookahead; q from pre-byte phase0 ledger only."""
 start=perf_counter();end=start+seconds;M=actual(initial,E.K);L=[];work=Counter();status='round cap'
 try:t=perf_counter();P=E.score(M,deadline=end);reserve=perf_counter()-t;work['exact_chart_scores']+=1
 except Refuse as e:return M,dict(status=str(e),scope='unresolved initial score',native_prep=E.prep)
 R0=P;old0=len(M.wire());r=0
 def attempt(X,kind,H=None):
  nonlocal M,P,status,reserve
  X=actual(X,E.K)
  if X.wire()==M.wire():return False
  try:t=perf_counter();Q=E.score(X,deadline=end);reserve=max(reserve,perf_counter()-t);work['exact_chart_scores']+=1
  except Refuse as e:L.append(dict(kind=kind,accepted=False,status=str(e)));return False
  fee=len(X.wire())-len(M.wire());sg,method=compare(E,M,X,P,Q,fee,exact_work_cap);a,b=log_interval(P);c,d=log_interval(Q);l,h=c-b-8*fee,d-a-8*fee;L.append(dict(kind=kind,accepted=sg==1,sign=sg,comparison=method,paid_gain_bits=[str(l),str(h)],bytes=len(X.wire()),default=X.default,entries=len(X.entries),refs=len(X.refs),inline=len(X.inline),proposal=H,seconds=perf_counter()-start,native_score=Q))
  if sg==1:M=X;P=Q;work['accepted']+=1;return True
  return False
 # OFF is a genuine candidate, not a forced positive copy extension.
 if M.default[1]or M.overrides():attempt(global_model(M,(1,0)),'drop copy')
 while (round_cap is None or r<round_cap)and perf_counter()<end:
  r+=1;won=False
  if perf_counter()+reserve>=end:status='measured full chart scoring reserve';break
  try:
   A,st=E.posterior(M,deadline=end);work['posterior_passes']+=1;T=Stats({q:a for q,a in enumerate(A)});X,H=proposal(M,T,deadline=end-reserve,allow_context=allow_context,value_cap=value_cap,state_cap=state_cap,birth_node_cap=birth_node_cap,group_cap=group_cap,max_width=max_width)
   won=attempt(X,'ordinary joint posterior',dict(posterior=st,auxiliary=H))
   if not won and perf_counter()<end:
    # Conventional E at g=0 has zero native count. Distinguish support
    # birth from actual no-gain proof. Even nonpositive first derivative
    # is not a global finite-edit exclusion; one explicit positive probe.
    off=[q for q,a in enumerate(A)if not M.gate(q)[1]and (a[0]>0 or a[2]>float('-inf'))]
    if off:
     S=seed_reference(M,E,A);work['support_birth_probes']+=1;D,st1=E.posterior(S,deadline=end);work['posterior_passes']+=1;T=Stats({q:a for q,a in enumerate(D)});X,H=proposal(S,T,deadline=end-reserve,allow_context=allow_context,value_cap=value_cap,state_cap=state_cap,birth_node_cap=birth_node_cap,group_cap=group_cap,max_width=max_width);note=dict(off_contexts=len(off),positive_first_order=sum(A[q,2]>A[q,3]for q in off),anchor_default=S.default,anchor_posterior=st1,auxiliary=H)
     won=attempt(X,'support-complete joint posterior',note)
     if not won:won=attempt(S,'support seed actual score',note)
   if not won:status='no strict improvement in offered proposals';break
  except Refuse as e:status=str(e);break
 if perf_counter()>=end:status='deadline';
 a,b=log_interval(R0);c,d=log_interval(P);fee=len(M.wire())-old0;return M,dict(status=status,scope='causal byte-prefix external length, fixed K/base; exact paid whole-chart accept, FP proposals, no global optimum',raw_bytes=E.n,K=E.K,base_bytes=len(E.base),initial_bytes=old0,bytes=len(M.wire()),default=M.default,entries=len(M.entries),refs=len(M.refs),inline=len(M.inline),paid_gain_vs_initial_bits=[str(c-b-8*fee),str(d-a-8*fee)],raw_gain_vs_base_bits=[str(c),str(d)],final_native_score=P,measured_full_score_reserve_seconds=reserve,work=dict(work),history=L,seconds=perf_counter()-start,native_prep=E.prep)
