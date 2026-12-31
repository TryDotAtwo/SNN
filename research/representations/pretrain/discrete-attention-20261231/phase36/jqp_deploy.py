"""Portable JQP1 one-arm decoder, exact law or physical byte-ticket renewal.
No exact posterior shadow in rounded mode. General raw program providers
remain causal and update on every observed byte."""
import sys,struct,math,json,hashlib,time
from pathlib import Path
from fractions import Fraction as F
import joint_native as J
import shared_decode as C
from jqp_joint_memory import APQ,round_add,pack
class BaseOnly:
 def __init__(self,b):
  self.B=J.Base(b);self.ac=self.B.ac;self.reset()
 def reset(self):self.t=0;self.state=self.ac['root']
 def law(self):return C.numerators(bytes(self.ac['bos']if not self.t else self.ac['oq'][self.ac['out'][self.state]]))
 def exact(self):return self.law(),1<<64
 def greedy(self):v=self.law();return max(range(256),key=v.__getitem__)
 def observe(self,y):
  q=self.ac['bos'] if not self.t else self.ac['oq'][self.ac['out'][self.state]];n=1
  for i,k in C.PATH[y]:n*=int(q[i]) if k else 256-int(q[i])
  p=F(n,1<<64);self.state=int(self.ac['go'][self.state,y]);self.t+=1;return p,p
class Decoder:
 def __init__(self,cp,root):
  assert cp[:4]==b'JQP1';n,p,m,mode=struct.unpack_from('<IIIB',cp,4);assert len(cp)==17+n+p+m and mode in (0,1)
  b=cp[17:17+n];pr=cp[17+n:17+n+p];a=cp[17+n+p:];self.base=APQ(b,a)if a else BaseOnly(b);self.P=J.Offers(pr,root)if pr else None;self.mode=mode;self.reset()
 def reset(self):
  self.raw=bytearray();self.base.reset();self.coord=[];self.W=[F(1)];self.tickets=None;self.starts_cache=None;self.maxK=0;self.rounds=0;self.regret=0.;self.fallbacks=0
 def weights(self):return [F(x,256)for x in self.tickets]if self.tickets is not None else self.W
 def starts(self):
  if self.starts_cache is None:
   r,L=self.P.exact_starts(bytes(self.raw))if self.P else(F(1),[])
   w=self.weights();self.starts_cache=(w[0]*r,w[1:]+[w[0]*g for j,g,f,d in L],self.coord+[(f,d,b'',F(1))for j,g,f,d in L])
  return self.starts_cache
 def vector(self):
  a,W,S=self.starts();v,den=self.base.exact();p=[a*F(x,den)for x in v]
  for w,(f,d,s,q)in zip(W,S):
   for y in range(256):
    x=f(s+bytes([y]))
    if x:p[y]+=w*x/q
  assert sum(p)==1 and min(p)>0;return p
 def greedy(self):
  a,W,S=self.starts()
  if not S:return self.base.greedy()
  v=self.vector();return max(range(256),key=v.__getitem__)
 def observe(self,y):
  a,W,S=self.starts();p,_=self.base.observe(y);out=[a*p];after=[]
  for w,(f,d,s,q)in zip(W,S):
   x=s+bytes([y]);z=f(x)
   if not z:continue
   v=w*z/q
   if x.endswith(d):out[0]+=v
   else:after.append((f,d,x,z));out.append(v)
  n=sum(out);u=[x/n for x in out];assert n>0 and min(u)>0 and sum(u)==1
  self.coord=after;K=len(u);self.maxK=max(self.maxK,K)
  if self.mode:
   ids,b=round_add(u);self.tickets=ids
   if K==1:self.W=[F(1)]
   elif b is None:self.W=u;self.fallbacks+=1
   else:self.W=None;self.rounds+=1;self.regret+=b
  else:self.W=u
  self.raw.append(y);self.starts_cache=None;return n
 def step(self):y=self.greedy();return y,self.observe(y)
if __name__=='__main__':
 tmp=Path(sys.argv[1]);root=Path(sys.argv[2]);m=Path(sys.argv[3]).read_bytes();b,p=J.unpack((tmp/'joint.bin').read_bytes());docs=J.load_train(tmp)
 # Existing exact source control derives first activation from the actual
 # provider, not a desired input. All content is the original scored FIT.
 P=J.Offers(p,root);doc=None
 for d in docs:
  g,s=P.graph(d)
  if g[1]:doc=d[:g[1][0][1]];break
 assert doc
 st=time.perf_counter();out={}
 for mode in (0,1):
  cp=pack(b,p,m,mode);d=Decoder(cp,root);pc=0.;checks=0;Z=F(1);seen=set()
  for y in doc:
   a,W,S=d.starts()
   # Check all 256 outcomes at each distinct first active support size.
   key=(bool(S),len(S))
   if key not in seen:
    v=d.vector();z=d.observe(y);assert v[y]==z;seen.add(key);checks+=1
   else:z=d.observe(y)
   pc+=math.log2(z.denominator)-math.log2(z.numerator);Z*=z
  out[str(mode)]=dict(wire=len(cp),bits=pc,checked_vectors=checks,max_support=d.maxK,rounds=d.rounds,fallbacks=d.fallbacks,ticket_bytes=len(d.tickets or b''),likelihood_numerator_bits=Z.numerator.bit_length(),likelihood_denominator_bits=Z.denominator.bit_length())
 out.pop('keys',None);out['scope']='first causal native activation prefix from same original FIT';out['bytes']=len(doc);out['seconds']=time.perf_counter()-st;print(json.dumps(out))
