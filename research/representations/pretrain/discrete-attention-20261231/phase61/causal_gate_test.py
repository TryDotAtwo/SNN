"""Source-only causal gate controls; no corpus. Fixed generated mechanism
seed/length/rates before score; learner sees only emitted raw bytes.
"""
from causal_gate_fit import *
from causal_gate_native import events,dyadcmp
from random import Random
from itertools import product,combinations
from math import log2,isinf
from time import perf_counter
import json,resource

# Actual CTQ1 portable uniform binary rows, phase0 route splits on last
# raw bit only; BOS and other phases have distinct valid context IDs.
BASE=b'CTQ1'+bytes([11,1,1,8,1,1,8,1])+bytes([8,1])*7
LIB='./libcausal_gated_copy.so'

def exact_controls():
 r=Random(73);n=0;maxerr=0.;censored=0
 for raw in (b'a',b'abcabc',b'aaaaa',b'abaabaabb',bytes(r.randrange(4)for _ in range(9))):
  e=events(BASE,raw)
  for K in (1,3,5):
   E=Engine(LIB,BASE,raw,e,K,memory=64<<20)
   try:
    G=(Model(BASE,K,(1,0),(),{},{}),Model(BASE,K,(7,1),((1,3),),{2:(1,0)},{4:0}),Model(BASE,K,(1,1),((7,1),(1,0)),{0:(1,3)},{2:0,4:1}));L=Model(BASE,K,(7,1),(),{},{});H=Model(BASE,K,(1,3),(),{},{});B=E.score(L,H);x,y=endpoints(B)
    for M in G:
     X=unpack(M.wire(),BASE);assert X.wire()==M.wire();S,D=reference(raw,e,M,K);Q=E.score(M);a,b=endpoints(Q);assert value(a)<=S<=value(b);P,Z=E.posterior(M)
     for q,c in D.items():
      for j,v in enumerate(c):
       target=float(v)if j<2 else (log2(float(v))if v else float('-inf'));u=P[q,j]
       if isinf(target):assert u==target
       else:maxerr=max(maxerr,abs(u-target));assert abs(u-target)<1e-10
     lo,hi=log_interval(Q);assert lo<=log2(float(S))<=hi or abs(float(lo)-log2(float(S)))<1e-12 or abs(float(hi)-log2(float(S)))<1e-12;n+=1
    for g in ((7,1),(3,1),(1,1),(1,3)):
     M=Model(BASE,K,g,(),{},{});v,_=reference(raw,e,M,K);assert value(x)<=v<=value(y);censored+=1
   finally:E.close()
 return dict(exact_native_chart_controls=n,exact_gate_box_controls=censored,max_fp_count_derivative_log_error=maxerr)

def subset_controls():
 r=Random(3);Q=tuple(range(8));T=Stats({q:(r.randrange(5,70),r.randrange(5,70))for q in Q},exact=True);g=(3,1);M=Model(BASE,4,g,((1,3),(1,1)),{4:(7,1),5:(1,7)},{0:0,1:0,2:1,3:1});checks=0
 for x in ((1,1),(1,3),(7,1),(1,7)):
  X,U,L=subset(M,T,x,Q,state_cap=100000);best=()
  for n in range(9):
   for G in combinations(Q,n):
    B=assign(M,{q:('r',x)for q in G});z=delta(M,B,T,G);checks+=1
    if cmp(z,best)>0:best=z
  assert L['complete']and cmp(U,best)==0 and cmp(delta(M,X,T),best)==0
 A=Model(BASE,4,(3,1),(),{},{});E=Stats({q:(20+3*q,80-4*q)for q in range(6)},exact=True);Q=tuple(E.C);X,z,L=dyadic_birth(A,E,Q,max_width=6,node_cap=1000);best=();D=1<<6
 for t in range(D):
  g=odds((D-t,t));B,u,J=subset(A,E,g,Q);z0=delta(A,B,E)
  if cmp(z0,best)>0:best=z0
 assert L['complete']and cmp(delta(A,X,E),best)==0
 return dict(fixed_gate_all_subset_checks=checks,complete_dyadic_grid_values=D,dyadic_birth=L,dyadic_wire=len(X.wire()),dyadic_paid_gain=[str(x)for x in bounds(best,E.S)])

def fit_control():
 K=4;r=Random(192);n=2048;raw=bytearray()
 while len(raw)<n:
  i=len(raw);g=F(3,4)if i and raw[-1]%2==0 else F(0)
  if i and r.randrange(g.denominator)<g.numerator:
   d=sum(min(K,i-p)for p in range(i));z=r.randrange(d);p=0
   while z>=min(K,i-p):z-=min(K,i-p);p+=1
   raw+=raw[p:p+z+1]
  else:raw.append(r.randrange(256))
 raw=bytes(raw[:n]);ev=events(BASE,raw);E=Engine(LIB,BASE,raw,ev,K,memory=64<<20)
 try:
  off=Model(BASE,K,(1,0),(),{},{});G,L=learn(E,off,10,allow_context=False,round_cap=5);C,R=learn(E,G,10,allow_context=True,round_cap=4,value_cap=20,state_cap=10000,birth_node_cap=1000,group_cap=20)
  # Context may fail paid benefit, do not assert engineered positivity.
  assert G.wire()==unpack(G.wire(),BASE).wire() and C.wire()==unpack(C.wire(),BASE).wire()
  return dict(global_model=L,context_model=R,global_wire_hex=G.wire().hex(),context_wire_hex=C.wire().hex(),actual_context_overrides={str(q):v for q,v in C.overrides().items()},seed=192,mechanism='causal prefix uniform interval copy, gate3/4 when last raw byte even else OFF, length2048; no latent labels used')
 finally:E.close()
if __name__=='__main__':
 t=perf_counter();R=dict(exact=exact_controls(),subset=subset_controls(),fit=fit_control(),scope='manufactured source-only, no natural data');R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,indent=2,default=str))
