from signed_all_use_score import *
from certified_log_accumulation import exact
from pathlib import Path
from random import Random
import json
B=read(Path('signed_hankel_rotation_model.bin').read_bytes())
A=B['ops'][0][1];c=B['center'];Ri=tuple(zip(*A))
# use exact transpose as an alternative isometric operator, center preserved
from signed_hankel_native import mv
op=('affine',Ri,tuple(x-y for x,y in zip(c,mv(Ri,c))))
C=[]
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
N=0
for x,k in docs:
 t=Trace(B,x,k)
 for c1 in C:
  p,_=delta(B,c1,t);q=full_delta(B,c1,t)
  assert exact(canonical(p.items()))==exact(canonical(q.items()));N+=1
j,C1,s=choose(B,C,docs)
print(json.dumps(dict(exact_controls=N,selector=s,chosen=j,scope='arbitrary constructed token sequences, not raw distribution sample or fit')))
