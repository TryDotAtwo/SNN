"""Constructed exact integer score certificate; no raw/model training."""
from attention_memory_bridge import *
from itertools import product,combinations
n=0
for eps in (F(1,3),F(1,4),F(1,17)):
 P=Port(2,eps)
 for T in range(5):
  W=masked_optimal(eps,T)
  for A in product(range(3),repeat=T):
   # symbol0 nonmatching write, symbol1 matching write, symbol2
   # nonwrite scratch containing the same address.
   R=tuple((0 if a else 1,a!=2,(i%2,))for i,a in enumerate(A))
   at=P.argmax(R,0);assert at==P.direct(R,0)
   Q=P.query(0,T);S=(dot(Q,P.sentinel()),)+tuple(dot(Q,P.key(k,i,v))for i,(k,v,x)in enumerate(R,1))
   # strict dominance is certified by all actual integer gaps
   assert all(S[at]>S[j]for j in range(len(S))if j!=at)
   Z=sum((F(1,1<<(S[at]-S[j]))for j in range(len(S))if j!=at),F(0))
   assert Z<=P.offmass_bound(bool(at)) and 1/(1+Z)>=1-eps
   J=[0]+[i for i,a in enumerate(A,1)if a==1]
   assert W[J[-1]]/sum(W[i]for i in J)>=1-eps
   n+=1
assert fixed_state_bits(1,1,2)==4 # (1+2)^2=9
print('PASS',n,'actual finite port score/decode certificates')

