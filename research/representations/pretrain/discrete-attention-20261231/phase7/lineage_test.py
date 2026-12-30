
from lineage import *
from itertools import combinations
import random,base64,hashlib,json
def audit():
 rng=random.Random(0);m=0.
 for t in range(2,8):
  post=[{k:a/sum(x) for k,a in zip(range(-1,j),x)} for j in range(t) for x in [[rng.randint(1,5) for v in range(j+1)]]]
  P=pair_matrix(post);pairs=list(combinations(range(t),2))
  for S in [(i,) for i in pairs]+[tuple(rng.choice(pairs) for z in range(3)) for _ in range(10)]:
    a,b=S[0];ref=brute(post,S);v=joint_equalities(post,S)
    assert abs(v-ref)<1e-12; m=max(m,abs(v-ref))
    if len(S)==1:assert abs(P[b][a]-ref)<1e-12
 return m
print('AUDIT',audit(),flush=True)
