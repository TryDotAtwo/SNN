from certified_log_accumulation import *
from random import Random
import json
r=Random(6);n=0;fallback=0;tt=time.perf_counter()
for _ in range(300):
 # actual arbitrary integer product signs, low word sizes force fallback often
 R=[[(r.randrange(1,128),r.randrange(-20,21))for _ in range(r.randrange(1,15))]for j in range(r.randrange(2,20))]
 if r.randrange(4)==0:R.append(R[0])
 w=r.choice((8,16,32,64))
 i,z=select(R,w);a=max(range(len(R)),key=lambda j:(exact(canonical(R[j])),-j));assert i==a
 n+=1;fallback+=z['survivors']>1
# constructed single repeated integer-menu score batch (not a GPU speed claim)
R=[[(r.randrange(1,65),r.randrange(-100,101))for _ in range(100)]for j in range(1500)]
s=time.perf_counter();i,z=select(R);fast=time.perf_counter()-s
s=time.perf_counter();j=max(range(len(R)),key=lambda j:(exact(canonical(R[j])),-j));slow=time.perf_counter()-s
assert i==j
print(json.dumps(dict(controls=n,fallback=fallback,seconds=time.perf_counter()-tt,constructed_batch=dict(rows=len(R),survivors=z['survivors'],precision=z['precision'],interval_seconds=fast,exact_seconds=slow))))
