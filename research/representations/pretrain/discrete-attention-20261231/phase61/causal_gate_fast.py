"""Cheap constructive context-gate fallback after resource refusal of
full dyadic search. Existing audited exact row and fixed-g subset
optimizers; no exhaustive new value family, no data loader.
"""
from causal_gate_fit import *
from collections import Counter
from functools import cmp_to_key
from time import perf_counter


def fast_proposal(M,T,*,deadline,state_cap):
 M=actual(M,M.K);old=M;L=Counter();detail=[];cache={};V=set();K=M.K
 def row(c,default=False):
  key=c,default
  if key in cache:L['row_hits']+=1;return cache[key]
  if perf_counter()>=deadline:raise Refuse('row deadline')
  x,z=best_row(c,T.S,default=default,deadline=deadline);cache[key]=x;L['row_fits']+=1;L['row_values']+=z.get('row_values',0);L['incomplete_rows']+=int(not z['complete']);return x
 def offer(X,Q=None):
  nonlocal M
  z=delta(M,X,T,Q);L['aux_trials']+=1
  if cmp(z)>0:M=X;L['aux_commits']+=1;return True
  return False
 def candidates():
  # Safe auxiliary-only local charge screen at fixed default. Every
  # potentially useful context stays eligible until deadline.
  A=M.overrides();Q=[];F={}
  for q,c in T.C.items():
   if perf_counter()>=deadline:raise Refuse('context screening deadline')
   g=T.bag(q,M.gate(q));u=join(empirical(c),negate(g));F[q]=u
   if q in A or cmp(paid(u,T.S,ul(q)+1))>0:Q.append(q)
  Q.sort(key=cmp_to_key(lambda a,b:-cmp(F[a],F[b])or(a>b)-(a<b)));return tuple(Q)
 def recruit(g,Q):
  nonlocal M
  if g==M.default or g in V:return
  if perf_counter()>=deadline:raise Refuse('recruitment deadline')
  V.add(g);X,u,z=subset(M,T,g,Q,deadline=deadline,state_cap=state_cap);L['fixed_value_calls']+=1;detail.append(dict(gate=g,**z));hit=offer(X)
  if hit:
   # Refit the actual recruited group using pooled counts; any resulting
   # gate may recruit a different arbitrary subset on later proposals.
   P=tuple(q for q in Q if M.gate(q)==g and q in M.overrides());
   if P:
    h=row(T.pooled(P));X=assign(M,{q:('r',h)for q in P});offer(X,P)
 try:
  # Refit default (actual code), no separate global/base fits. Any global
  # intermediate is retained by the caller as a stronger comparator.
  P=tuple(q for q in T.C if q not in M.overrides());g=row(T.pooled(P),True);offer(assign(M,{},g));M=merge_same(M,T);Q=candidates();L['eligible']=len(Q);L['excluded_aux']=len(T.C)-len(Q)
  if Q:
   g=row(T.pooled(Q));recruit(g,Q)
   # Existing and OFF gate values, then individually pooled source rows
   # sorted by proven gross auxiliary potential. Immediate recruitment
   # rather than deferring all useful candidates until exhaustive search.
   for g in tuple(dict.fromkeys(((1,0),*M.entries,*M.inline.values()))):recruit(g,Q)
   for q in Q:
    if perf_counter()>=deadline:break
    g=row(T.C[q]);recruit(g,Q);offer(assign(M,{q:('i',g)}),(q,));offer(assign(M,{q:None}),(q,));L['singleton_profiles']+=1
   # Additional pooled neighboring-rate cuts only after genuine direct
   # candidate offers; no hidden feature cutoff, actual deadline.
   A=sorted(Q,key=lambda q:(F(T.C[q][1],sum(T.C[q])),q));P=T.pooled(A);a=b=0
   for q in A[:-1]:
    if perf_counter()>=deadline:break
    x,y=T.C[q];a+=x;b+=y
    for c in ((a,b),(P[0]-a,P[1]-b)):
     g=row(c);recruit(g,Q);L['pooled_cut_profiles']+=1
 except Refuse as e:detail.append(dict(status=str(e)))
 g=delta(old,M,T);assert cmp(g)>=0
 return M,dict(scope='constructive pooled row and fixed-value arbitrary subset fallback; incomplete all-value search, no dyadic exhaustive birth',log=dict(L),details=detail,aux_gain_bits=[str(x)for x in bounds(g,T.S)],stats=T.log)


def complete(E,initial,initial_score,seconds,*,score_reserve,state_cap,pending_sink=None):
 """Continue only context fitting from verified prior global score and
 identical immutable base/raw/events/K. No initial/global/off rescore.
 Save actual pending candidate before exact acceptance on deadline.
 """
 t=perf_counter();end=t+seconds;M=actual(initial,E.K);P=dict(initial_score);G=M;GP=P;hist=[];L=Counter();status='unresolved initial resource';reserve=score_reserve;old=len(M.wire());r=0
 def trial(X,kind,info):
  nonlocal M,P,G,GP,status,reserve
  X=actual(X,E.K)
  if X.wire()==M.wire():return False
  if pending_sink is not None:pending_sink(X,kind,info)
  a=perf_counter()
  try:Q=E.score(X,deadline=end);L['exact_scores']+=1
  except Refuse as e:status='candidate saved; exact chart unresolved';hist.append(dict(kind=kind,accepted=False,status=str(e),proposal=info,bytes=len(X.wire())));return False
  reserve=max(reserve,perf_counter()-a);fee=len(X.wire())-len(M.wire());sg=strict_sign(Q,P,fee);u,v=log_interval(P);x,y=log_interval(Q);hist.append(dict(kind=kind,accepted=sg==1,sign=sg,paid_gain_bits=[str(x-v-8*fee),str(y-u-8*fee)],native_score=Q,bytes=len(X.wire()),default=X.default,entries=len(X.entries),refs=len(X.refs),inline=len(X.inline),proposal=info,seconds=perf_counter()-t))
  if sg==1:
   M=X;P=Q;L['accepted']+=1
   if not M.overrides()and strict_sign(P,GP,len(M.wire())-len(G.wire()))==1:G,GP=M,P
   return True
  return False
 while perf_counter()+reserve<end:
  r+=1
  try:A,Z=E.posterior(M,deadline=end-reserve);L['posterior_passes']+=1;T=Stats({q:a for q,a in enumerate(A)});X,H=fast_proposal(M,T,deadline=end-reserve,state_cap=state_cap);won=trial(X,'cheap pooled/subset joint gate',dict(posterior=Z,auxiliary=H))
  except Refuse as e:status=str(e);break
  if not won:
   if status!='candidate saved; exact chart unresolved':status='no strict paid improvement in offered cheap context proposals'
   break
 if perf_counter()+reserve>=end and status not in ('candidate saved; exact chart unresolved','no strict paid improvement in offered cheap context proposals'):status='measured score reserve/deadline'
 a,b=log_interval(GP);c,d=log_interval(P);f=8*(len(M.wire())-len(G.wire()));return M,G,dict(status=status,scope='same frozen FIT raw/CTQ/K; no repeated base/global, cheap context fallback, exact whole chart signs',bytes=len(M.wire()),global_bytes=len(G.wire()),paid_context_gain_vs_strongest_global_bits=[str(c-b-f),str(d-a-f)],final_native_score=P,global_native_score=GP,overrides=len(M.overrides()),entries=len(M.entries),history=hist,work=dict(L),seconds=perf_counter()-t,measured_full_score_reserve=reserve,native_prep=E.prep)
