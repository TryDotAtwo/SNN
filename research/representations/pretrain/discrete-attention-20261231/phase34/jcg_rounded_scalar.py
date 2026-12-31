"""JCG1 normalized latent posterior, byte tickets, exact fallback.
The scalar source future-law representation is a reference backend, not bounded
provider workspace. Existing FIT bytes only; no refitting or new reserve.
"""
import sys,json,math,time,hashlib,collections
from pathlib import Path
from fractions import Fraction as F
import joint_decode as C
import joint_native as J

class Rounded(C.Decoder):
 def reset(self):
  super().reset();self.tickets=bytearray();self.coords=[];self.fallback=False
  self.ledger=collections.Counter()
  self.regret=0.
 def starts(self):
  if self.startcache is None and not self.fallback:
   if self.coords:
    self.bound=F(self.tickets[0],256)
    self.open=[(F(t,256),*x) for t,x in zip(self.tickets[1:],self.coords)]
   else:self.bound=F(1);self.open=[]
  return super().starts()
 def observe(self,y):
  n=super().observe(y)
  weights=[self.bound]+[w for w,*_ in self.open]
  self.ledger['max_support']=max(self.ledger['max_support'],len(weights))
  assert weights[0]>0 and min(weights)>0 and sum(weights)==1
  k=len(weights)
  if k>256:
   self.fallback=True;self.coords=[];self.tickets=bytearray()
   self.ledger['exact_fallback']+=1
   return n
  self.fallback=False
  if k==1:
   self.tickets=bytearray();self.coords=[];self.ledger['implicit']+=1
  else:
   scale=257-k
   low=[(scale*w.numerator+w.denominator-1)//w.denominator for w in weights]
   assert sum(low)<=256
   # Exact max-min additive allocation of leftover mass, no guessed threshold.
   for _ in range(256-sum(low)):
    j=min(range(k),key=lambda i:(F(low[i],256)-weights[i],i))
    low[j]+=1
   assert all(0<t<256 and F(t,256)>=F(scale,256)*w for t,w in zip(low,weights))
   self.regret+=math.log2(256/scale)
   self.ledger['rounded']+=1
   self.coords=[tuple(x) for _,*x in self.open]
   self.tickets=bytearray(low)
   self.ledger['max_posterior_bytes']=max(self.ledger['max_posterior_bytes'],len(low))
  # No exact posterior weights persistent in rounded mode. Source prefix
  # likelihood q is exact provider state, not a posterior ticket.
  self.bound=None;self.open=[]
  return n

def score(cp,docs,root):
 t=time.perf_counter();old=C.Decoder(cp,root);new=Rounded(cp,root)
 a=b=bound=0.;N=0;L=collections.Counter();largest_diff=0.;violations=0
 for j,doc in enumerate(docs):
  old.reset();new.reset();p=q=0.
  for y in doc:
   z=old.observe(y);v=new.observe(y)
   p+=math.log2(z.denominator)-math.log2(z.numerator)
   q+=math.log2(v.denominator)-math.log2(v.numerator)
   if q>p+new.regret+1e-8:violations+=1
   largest_diff=max(largest_diff,q-p)
  a+=p;b+=q;bound+=new.regret;N+=len(doc)
  for k,v in new.ledger.items():
   if k.startswith('max'):L[k]=max(L[k],v)
   else:L[k]+=v
  if j%100==99:print(json.dumps(dict(kind='progress',docs=j+1,bytes=N,elapsed=time.perf_counter()-t)),flush=True)
 assert violations==0
 return dict(scope='previously scored original FIT docs only, frozen JCG1',docs=len(docs),bytes=N,model_sha256=hashlib.sha256(cp).hexdigest(),exact_bits=a,rounded_bits=b,display_regret_bound_bits=bound,largest_prefix_excess_display=largest_diff,violations=violations,ledger=dict(L),elapsed=time.perf_counter()-t,provider_state_excluded_from_posterior_bytes=True)
if __name__=='__main__':
 tmp=Path(sys.argv[1]);root=Path(sys.argv[2]);cp=(tmp/'joint.bin').read_bytes()
 print(json.dumps(score(cp,J.load_train(tmp),root)),flush=True)
