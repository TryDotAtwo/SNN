"""All complete actual chain likelihoods, exact adaptive integer contractions."""
import math,time,json,hashlib
from collections import Counter,defaultdict
from learned_composition_int import IntegerComposition,Native,assoc,AI
from learned_composition import chains
from learned_composition_fit import opt
from native_em import load_docs,split,nested
from mixed_native_deploy import unpack
from mixed_native_lm import base_arrays
from stochastic_native import lq
from gsm_raw_arithmetic import field
def run():
 t=time.perf_counter();fw=open('learned_native_fst.bin','rb').read();F=Native.load(fw);B=unpack(open('EM_initial.bin','rb').read())[0][0]
 E=[]
 for s,d in load_docs():
  if split(d)==0 or nested(d)==0:continue
  ch=chains(F,d)
  if not ch:continue
  L,_=base_arrays(d,B)
  for p,w in ch:
   if p>=len(d):continue
   e=p
   while e<len(d) and d[e] in AI:e+=1
   # Previous fit verified all complete; refuse silent change.
   assert e<len(d) and d[e]==F.marker
   x=d[p:e];lp=float(L[e+1]-L[p])
   # Work ordering can use observed target length for exact likelihood, not values.
   T=len(x)+1;K=len(F.cells);A=len(F.q);m=len(w)-1;Z=sum((A-1)**j for j in range(T+1))
   bt=T*(K+1)**m*A**max(0,m-1);br=T*(Z**2*max(m-2,0)+Z+1)
   E.append((min(bt,br),w,x,lp))
 E.sort(key=lambda z:z[0]);print('events',len(E),flush=True)
 R=[[],[]];methods=Counter();times=defaultdict(float);detail=[]
 for i,(_,w,x,lp) in enumerate(E):
  for side in (0,1):
   a=time.perf_counter();C=IntegerComposition(F,assoc(len(w),bool(side)),w);q,m=C.likelihood_auto(x)
   z=lq(q)-lp;R[side].append(z);methods[m]+=1;times[m]+=time.perf_counter()-a
  if (i+1)%100==0:print('progress',i+1,dict(methods),time.perf_counter()-t,flush=True)
 out=[]
 for side,P in enumerate(R):
  g,v=opt(P);w=b'CMP2'+field(fw)+bytes([side,g])
  open('learned_composition_full'+str(side)+'.bin','wb').write(w)
  out.append(dict(side=side,gate=g,raw_gain=v,wire=len(w),priced_gain=v-len(w)*8*math.log(2),sha=hashlib.sha256(w).hexdigest()))
 r=dict(events=len(E),methods=dict(methods),times=dict(times),arms=out,seconds=time.perf_counter()-t,scope='all complete actual nested FIT chains; exact full probability, no previous DEV')
 open('learned_composition_full_result.json','w').write(json.dumps(r,indent=2));print('RESULT',r,flush=True)
if __name__=='__main__':run()
