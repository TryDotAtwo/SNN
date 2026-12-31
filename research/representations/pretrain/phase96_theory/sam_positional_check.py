from sam_positional import *
from time import perf_counter
import json
t0=perf_counter();checks=0
def control(key,w,K=5):
 global checks
 A=Positional(K,K+1,3,1000,key);states=[key.initial];raw=bytearray()
 for c in w:
  A.append(c);raw.append(c);states.append(key.delta(c)[states[-1]]);t=len(raw)
  assert A.z==states[-1]
  for q in range(key.K):
   W=key.W[q]
   z=sum(W[states[i]]*min(K,t-i)for i in range(t))
   assert A.denominator(q)==z;checks+=1
   for age in range(min(K,t+1)):
    m=t-age;r=age+1
    for c0 in range(4):
     n=v=F(0);p=raw[m:t]+bytes((c0,))
     for i in range(m-r+1):
      if raw[i:i+r]==p:a=W[states[i]];n+=a;v+=a*(min(K,m-i)-age)
     assert A.moment(age,c0,q)==(n,v);checks+=1
  assert A.q_at(t)==states[-1]
  assert sum(len(v.refs)-1 for v in A.strata.values())==t
 return A
W=tuple(tuple(F(1+(i+1)*(j+2),2)+1 for j in range(3))for i in range(3))
R=Key(3,0,(0,1,2),{0:(1,2,0),1:(1,0,2),2:(0,2,1)},W)
assert Key.read(R.cp).cp==R.cp and R.permutation
w=bytes((0,1,0,2,1,0,2,0,1,3,0,0,1,2,2,1,0,3,0,1))
A=control(R,w);assert not A.me.count["key_fiber_fallbacks"]
# Non-injective positional automaton: equality on the actual fiber
# may hold for one query row but fail for another. Direct exact
# fallback, no false endpoint key assignment.
Q=Key(3,0,(0,1,2),{0:(0,0,0),1:(1,2,0),2:(0,2,1)},((2,2,2),(1,3,4),(2,1,5)))
B=control(Q,w);assert not Q.permutation and B.me.count["key_fiber_fallbacks"]>0 and B.me.count["key_fiber_success"]>0
print(json.dumps(dict(checks=checks,reversible_key_cp=len(R.cp),reversible_success=A.me.count["key_fiber_success"],reversible_fallback=A.me.count["key_fiber_fallbacks"],sparse_terminal_records=A.me.count["stratum_terminal_records"],strata=len(A.strata),noninjective_success=B.me.count["key_fiber_success"],noninjective_fallback=B.me.count["key_fiber_fallbacks"],noninjective_replay_bytes=B.me.count["key_fallback_replay_bytes"],seconds=perf_counter()-t0)))
