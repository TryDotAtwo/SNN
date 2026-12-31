from signed_interval_score import *
from signed_hankel_native import mv
from pathlib import Path
from random import Random
from certified_log_accumulation import exact
import json,time
B=read(Path('signed_hankel_rotation_model.bin').read_bytes());A=B['ops'][0][1];c=B['center'];Ri=tuple(zip(*A))
op=('affine',Ri,tuple(x-y for x,y in zip(c,mv(Ri,c))))
C=[B]
def edit(ops=None,P=None,I=None):
 q=dict(B)
 if ops is not None:q['ops']=tuple(ops)
 if P is not None:q['readout']=tuple(P)
 if I is not None:q['init']=tuple(I)
 return read(wire(q))
ops=list(B['ops']);ops[0]=op;C.append(edit(ops))
P=list(B['readout']);P[1],P[2]=P[2],P[1];C.append(edit(P=P))
ops=list(B['ops']);ops[2]=('reset',tuple(2*x-y for x,y in zip(c,B['init'])));C.append(edit(ops))
ops=list(B['ops']);ops[2]=op;C.append(edit(ops,P,I=c))
r=Random(20);docs=[(tuple(r.randrange(5)for j in range(r.randrange(1,45))),bool(r.randrange(2)))for i in range(80)]
# Same frozen menu used earlier for exact edit dependency, new precision comparison only.
t=time.perf_counter();j,s=choose(C,docs);elapsed=time.perf_counter()-t
e=[exact_raw(x,docs)[0]for x in C];k,_=select(e);assert j==k
checks=0
for c in C:
 for word in (8,16,32,64):
  l,u,z=interval_raw(c,docs,word)
  x=exact_raw(c,docs)[0]
  assert compare(l,x)[0]<=0<=compare(u,x)[0];checks+=1
print(json.dumps(dict(controls=checks,selected=j,stats=s,seconds=elapsed,scope='same frozen constructed menu, not fit or GPU')))
