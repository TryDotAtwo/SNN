"""Actual QGRD training with semantics-preserving exact family skip.
Other arms use unmodified qgrd_reference.train. Fresh source protocol separate.
"""
import qgrd_reference as Q
from qgrd_plateau import modes,trace,same_consumer
import numpy as np,sys,time,json,hashlib,resource,math
def search(p,delta,cp,old,xx,yy,a,h,sec,limit,C):
 # Exact original alpha candidates, generated lazily; inspect actual packed tensor family.
 cache={}
 def make(k):
  if k in cache:return cache[k]
  alpha=np.float32(math.ldexp(1.,-k));q=[(u-alpha*d).astype(np.float32) for u,d in zip(p,delta)]
  if all(np.array_equal(u,z) for u,z in zip(p,q)):z=('noop',None,None,None)
  else:
   try:
    c=Q.quant(q,a,h)
    z=('latent',q,None,None) if c==cp else ('probe',None,c,Q.unpack(c)[2])
   except ValueError:z=('invalid',None,None,None)
  cache[k]=z;C['packed']+=1;return z
 k=0
 while sec()<limit:
  kind,q,c,T=make(k)
  if kind=='noop':C['noop']+=1;return p,cp
  if kind=='latent':C['noop']+=1;return q,cp
  if kind=='invalid':C['invalid']+=1;return p,cp
  if sec()>=limit:break
  n=Q.Net(c)
  try:
   st=time.perf_counter();s,Tr=trace(n,xx,yy);C['rep_ns']+=int((time.perf_counter()-st)*1e9)
   if Tr[-1].dtype==object:raise ValueError('integer logit exceeds ABI')
  except ValueError:C['invalid']+=1;return p,cp
  C['replays']+=1;C['replay_bytes']+=yy.size
  sg=Q.cmp(s,old)
  if sg>=0:
   C['accepted']+=1;C['neutral']+=sg==0
   alpha=np.float32(math.ldexp(1.,-k));q=[(u-alpha*d).astype(np.float32) for u,d in zip(p,delta)]
   assert Q.quant(q,a,h)==c
   return q,c
  C['rejected_semantic']+=1
  if sec()>=limit:break
  z=make(k+1)
  if z[0]!='probe':k+=1;continue
  mode=modes(T,z[3],1)
  if mode is None:k+=1;continue
  # Maximal actual packed family, all arrays/exponents verified relative to rep.
  j=k+1
  while sec()<limit:
   z=make(j+1)
   if z[0]!='probe' or modes(T,z[3],j+1-k)!=mode:break
   j+=1
  if j-k<2 or sec()>=limit:k+=1;continue
  # A fixed consumer endpoint requires one affine pass at comparable arithmetic
  # volume; at least two future candidates necessary for possible work savings.
  def ok(u):
   t=time.perf_counter();C['endpoint_checks']+=1
   try:f=same_consumer(Q.Net(make(u)[2]),xx,Tr)
   except ValueError:f=False
   C['endpoint_ns']+=int((time.perf_counter()-t)*1e9);return f
  if ok(j):e=j
  else:
   lo=k;hi=j
   while hi-lo>1 and sec()<limit:
    m=(lo+hi)//2
    if ok(m):lo=m
    else:hi=m
   e=lo
  C['skipped']+=e-k;C['rejected_semantic']+=e-k
  # Proven equal-rejected representatives only. Leave all future uncertainty.
  k=e+1
  for z in tuple(cache):
   if z<k:cache.pop(z)
 return p,cp
def train(raw,seconds,out):
 start=time.perf_counter();sec=lambda:time.perf_counter()-start
 a=sorted(set(raw));K=len(a)+int(len(a)<256);h=1
 while Q.wiresize(len(a),h+1)<=Q.CAP:h+=1
 p=Q.init(K,h);m=[np.zeros_like(z) for z in p];v=[np.zeros_like(z) for z in p]
 x,y=Q.ids(raw,a);cp=Q.quant(p,a,h);net=Q.Net(cp);rng=np.random.default_rng(0)
 initial=Q.fullscore(net,x,y);best=initial;bestcp=cp;last=cp;updates=epochs=0
 C=Q.collections.Counter();hist=[]
 def freeze(kind):
  nonlocal best,bestcp,last
  s=Q.fullscore(net,x,y);last=cp
  if Q.cmp(s,best)>0:best=s;bestcp=cp
  row={'kind':kind,'epochs':epochs,'updates':updates,'loss_bits':s.bits(),'best_bits':best.bits(),'sec':sec(),'counter':dict(C)}
  hist.append(row);print(json.dumps(row),flush=True)
 print(json.dumps({'kind':'initial','hidden':h,'wire':len(cp),'loss_bits':initial.bits(),'sec':sec()}),flush=True)
 while sec()<seconds:
  order=rng.permutation(x.shape[1]);complete=True
  for j in range(0,len(order),Q.BDOC):
   if sec()>=seconds:complete=False;break
   ii=order[j:j+Q.BDOC];xx=x[:,ii];yy=y[:,ii];old,g=Q.batch(net,xx,yy,True);updates+=1;C['grad_bytes']+=yy.size
   delta=[]
   for k in range(len(p)):
    z=g[k]/yy.size;m[k]=.9*m[k]+.1*z;v[k]=.999*v[k]+.001*z*z
    mh=m[k]/(1-.9**updates);vh=v[k]/(1-.999**updates)
    delta.append((.001*mh/(np.sqrt(vh)+1e-8)).astype(np.float32))
   p2,c2=search(p,delta,cp,old,xx,yy,a,h,sec,seconds,C)
   p=p2
   if c2!=cp:cp=c2;net=Q.Net(cp)
  epochs+=int(complete)
  if complete:freeze('epoch')
  else:break
 if cp!=last:freeze('terminal')
 with open(out,'wb') as f:f.write(bestcp)
 print(json.dumps({'type':'FIT','mode':'plateau','wire':len(bestcp),'train_bpb':best.bits()/len(raw),'train_bits':best.bits(),'epochs':epochs,'updates':updates,'counter':dict(C),'elapsed_s':sec(),'maxrss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sha256':hashlib.sha256(bestcp).hexdigest(),'history':hist}),flush=True)
if __name__=='__main__':
 mode=sys.argv[1];raw=open(sys.argv[2],'rb').read();secs=float(sys.argv[3])
 if mode=='plateau':train(raw,secs,sys.argv[4])
 else:Q.train(raw,mode,secs,sys.argv[4])
