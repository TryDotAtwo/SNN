from signed_hankel_native import *
import json
# This exact population oracle defines a proper raw law; no teacher labels or
# signed hidden states are passed to the learner. The rank<=3 contract follows
# because the unnormalized homogeneous state (mass,mass*x,mass*y) is linear.
A=tuple(range(5));r0=F(3,5);r1=F(4,5)
def step_truth(x,y,a):
 if a==0:return F(1,4),(r0*x-r1*y,r1*x+r0*y)
 p=F(1,8)+(x if a==1 else -x if a==2 else y if a==3 else -y)/16
 return p,(F(1),F(0))
def oracle(w):
 f=F(1);x=F(1);y=F(0)
 for a in w:
  p,(x,y)=step_truth(x,y,a);f*=p
 return f

M,stats=realize(oracle,A,3)
B,st=compile_native(M);assert B is not None
eps=F(1,100);E=proper_eps(B,eps);assert E is not None
print(stats,st,{'E':str(E),'G':B['G'],'center':B['center'],'radius2':B['radius2'],'readnorm':B['readnorm']})
# Exact population reconstruction from the learned checkpoint, not a fit.
for i in range(5):
 for j in range(5):
  z=B['init'];p=raw_prob(B,z)[i];z=advance(B,z,i);p*=raw_prob(B,z)[j]
  assert p==oracle((i,j))
z=B['init'];q,p=round_state(B,z,1,E);maxerr=F(0);maxprob=F(0);rawx=F(1);rawy=F(0)
# One long-horizon separation/precision test, including reset behavior.
for t in range(1,1001):
 a=0 if t<991 else (t%4)+1
 target=tuple(step_truth(rawx,rawy,k)[0]for k in A)+(F(1,4),)
 pred=raw_prob(B,z);assert pred==target
 v=raw_prob(B,q);assert sum(v)==1 and min(v)>0
 err=sum(abs(x-y)for x,y in zip(v,target))/2;assert err<=eps;maxprob=max(maxprob,err)
 _,(rawx,rawy)=step_truth(rawx,rawy,a)
 z=advance(B,z,a);q,p=round_state(B,advance(B,q,a),t+1,E)
 e=tuple(x-y for x,y in zip(z,q));err=metric(B['G'],e,e);assert err<=E*E;maxerr=max(maxerr,err)
print(json.dumps(dict(rank=stats['rank'],oracle_queries=stats['queries'],native=st,steps=1000,precision=p,proved_eps=str(eps),state_E=str(E),max_tv=float(maxprob),max_G_error2=float(maxerr))))
from pathlib import Path
cp=wire(B);assert read(cp)==B;Path('signed_hankel_rotation_model.bin').write_bytes(cp)
print({'bytes':len(cp),'unique_ops':len(set(B['ops'])),'raw_KL_certificate':{k:str(v)for k,v in precision_budget(B,raw_kl_bits=F(1,100)).items()}})
