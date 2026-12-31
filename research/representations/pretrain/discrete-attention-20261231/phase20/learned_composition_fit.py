"""FIT-only raw chain probability with acquired stochastic primitive.
Resource-aware exact composition; simpler generic fallbacks separately paid.
"""
import math,time,json,hashlib,sys
from collections import Counter,defaultdict
import numpy as np
from native_em import load_docs,split,nested
from mixed_native_deploy import unpack
from mixed_native_lm import base_arrays
from stochastic_native import lq
from learned_composition import Composition,assoc,chains,Native,AI
from gsm_raw_arithmetic import field
def modal(F,words,right):
 v=words[-1] if right else words[0]
 seq=reversed(words[:-1]) if right else words[1:]
 for x in seq:
  v=F.greedy(x,v) if right else F.greedy(v,x)
  if v is None:return None
 return v+bytes([F.marker])
def opt(R):
 if len(R)==0:return 0,0.
 a=1;b=255;R=np.array(R,float)
 def v(k):
  g=k/256
  return float(np.sum(np.logaddexp(math.log1p(-g),math.log(g)+R)))
 while a<b:
  m=(a+b)//2
  if v(m+1)>v(m):a=m+1
  else:b=m
 return max([(0,0.),(a,v(a))],key=lambda z:z[1])
def run():
 t=time.perf_counter();F=Native.load(open('learned_native_fst.bin','rb').read());fw=open('learned_native_fst.bin','rb').read()
 B=unpack(open('EM_initial.bin','rb').read())[0][0];D=[(s,d) for s,d in load_docs() if split(d)!=0 and nested(d)!=0]
 E=[]
 for j,(s,d) in enumerate(D):
  ch=chains(F,d)
  if not ch:continue
  L,_=base_arrays(d,B)
  for p,w in ch:
   if p>=len(d):continue
   e=p
   while e<len(d) and d[e] in AI:e+=1
   if e<len(d):e+=1
   E.append((p,w,d[p:e],float(L[e]-L[p]),j,e))
 E.sort(key=lambda z:(len(z[1]),sum(map(len,z[1])),z[4],z[0]))
 print('events',len(E),dict(Counter(len(z[1]) for z in E)),flush=True)
 R=defaultdict(list);C=defaultdict(Counter);E_comp=[];tim=defaultdict(list);budget=600. # experiment resource allocation < user's 20 minute direction cap
 # Choose exact work from input-derived worst state/emission product; pilot each next complexity level
 # only if conservative projected full work fits remaining explicit budget; otherwise generic direct fallback.
 completed=0
 # Timing-only calibration of one actual input-derived product transition, no target.
 # Freeze input-complexity eligibility before computing any observed-output scores.
 def unit(w):return (len(F.cells)+1)**(len(w)-1)*len(F.q)**(len(w)-1)*max(map(len,w))
 # Source identity only, no observed target used for resource eligibility.
 source_hash=hashlib.sha256(b''.join(field(x) for _,w,_,_,_,_ in E for x in w)).hexdigest()
 if '--recover-calibration' in sys.argv:
  c=json.load(open('learned_composition_calibration.json'));assert c['source_hash']==source_hash
  pilot=c['pilot_s'];threshold=c['threshold'];cum=c['estimated_seconds'];zz=range(c['step_edges'])
 else:
  w0=E[0][1];C0=Composition(F,assoc(len(w0)),w0);u0=time.perf_counter()
  zz=C0.step(C0.tree,C0.initial,C0.symbols(0));pilot=time.perf_counter()-u0
  ref_sec_unit=pilot/max(1,len(zz));hist=Counter(unit(z[1]) for z in E);cum=0.;threshold=0
  for u,n in sorted(hist.items()):
   nxt=cum+2*ref_sec_unit*u*n
   if nxt>budget-(time.perf_counter()-t):break
   threshold=u;cum=nxt
  json.dump(dict(source_hash=source_hash,pilot_s=pilot,threshold=threshold,estimated_seconds=cum,step_edges=len(zz)),open('learned_composition_calibration.json','w'),indent=2)
 print('eligibility frozen',threshold,'pilot seconds',pilot,'reference step edges',len(zz),'projected seconds',cum,flush=True)
 for idx,(p,w,raw,lp,j,e) in enumerate(E):
  n=len(w);T=max(map(len,w));K=len(F.cells);A=len(F.q)
  baseq=F.atom_prefix(w[-2],w[-1],raw)
  rb=lq(baseq)-lp if baseq else -math.inf
  R['last_pair'].append(rb)
  for side in (False,True):
   v=modal(F,w,side);m=v is not None and v.startswith(raw)
   R['modal'+str(int(side))].append(-lp if m else -math.inf)
  for z in (0,-1):
   v=w[z]+bytes([F.marker]);R['copy'+str(z)].append(-lp if v.startswith(raw) else -math.inf)
  # Exact composition uses no authored target value for scheduling.
  upper=unit(w)
  if upper<=threshold:
   start=time.perf_counter();vals=[]
   for side in (False,True):
    M=Composition(F,assoc(n,side),w)
    q=M.atom_prefix(raw)
    vals.append(lq(q)-lp if q else -math.inf)
   sec=time.perf_counter()-start;tim[n].append(sec)
   completed+=1;E_comp.append((idx,n,sec,vals))
  else:vals=[rb,rb]
  for side,r in enumerate(vals):R['stoch'+str(side)].append(r)
  if idx%100==0:print('progress',idx,completed,dict((n,len(v)) for n,v in tim.items()),time.perf_counter()-t,flush=True)
 # All event arms actual NLL; exact composition fallback is direct and off native allowed.
 res=[]
 for k,v in R.items():
  gate,g=opt(v);wire=b'CMP1'+field(fw)+field(k.encode())+bytes([gate])
  if k.startswith('stoch'):
   from gsm_raw_arithmetic import uv
   wire+=uv(threshold)
  # Code includes entire acquired provider even for cheaper modal or direct comparator;
  # copy controls do NOT need the provider table, only learned trigger interface.
  if k.startswith('copy'):
   wire=b'CMP1'+field(F.op)+field(F.bound)+field(F.left)+bytes([F.marker,gate])+field(k.encode())
  open('learned_composition_'+k.replace('-','m')+'.bin','wb').write(wire)
  res.append(dict(arm=k,gate=gate,raw_gain=g,wire=len(wire),priced_gain=g-len(wire)*8*math.log(2),sha=hashlib.sha256(wire).hexdigest()))
 # Best single constant per whole learned chain interface, all observed complete raw outputs;
 # strong FIT literal control with actual paid literal code and proper mismatch.
 hits=defaultdict(list)
 for i,(p,w,raw,lp,j,e) in enumerate(E):
  if raw and raw[-1]==F.marker:hits[raw].append(i)
 best=dict(arm='literal',gate=0,raw_gain=0.,wire=0,priced_gain=0.)
 for lit,ids in hits.items():
  rr=np.full(len(E),-np.inf)
  for i,z0 in enumerate(E):
   if lit.startswith(z0[2]):rr[i]=-z0[3]
  z,g=opt(rr);w=b'CMP1'+field(F.op)+field(F.bound)+field(F.left)+field(lit)+bytes([z])
  net=g-len(w)*8*math.log(2)
  if net>best['priced_gain']:best=dict(arm='literal',gate=z,raw_gain=g,wire=len(w),priced_gain=net,sha=hashlib.sha256(w).hexdigest())
 res.append(best);res.append(dict(arm='off',gate=0,raw_gain=0.,wire=0,priced_gain=0.))
 out=dict(recovery='first compute interrupted in final literal opt due ndarray truth value; original timing-only threshold retained; whole first compute charged',eligibility_threshold=threshold,timing_pilot_s=pilot,estimated_seconds=cum,events=len(E),event_lengths=dict(Counter(len(z[1]) for z in E)),exact_events=completed,exact_by_length={n:len(v) for n,v in tim.items()},time_by_length={n:sum(v) for n,v in tim.items()},arms=res,winner=max(res,key=lambda r:r['priced_gain']),seconds=time.perf_counter()-t,scope='raw nested FIT only; computationally unavailable exact tree arms use same direct last pair provider fallback; no external or prior validation')
 open('learned_composition_result.json','w').write(json.dumps(out,indent=2));print('RESULT',out,flush=True)
if __name__=='__main__':run()
