"""Exact streaming raw marginal of variable-length native UTF8 token source.
The latent path is never given to the consumer; identical pending suffixes
merge exact physical posterior masses. No hidden state is dropped."""
import struct,sys,math,json,time,hashlib
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from jqp_joint_memory import APQ
def vint(buf,i):
 n=0;s=0
 while True:
  x=buf[i];i+=1;n|=(x&127)<<s
  if not x&128:return n,i
  s+=7;assert s<64
def unpack(cp):
 tag=cp[:4];assert tag in (b'TAP1',b'TAP2');n=struct.unpack_from('<I',cp,4)[0];inner=cp[8:8+n];i=8+n
 assert inner[:8]==b'UAP1IAC1';b=struct.unpack_from('<I',inner,8)[0];base=inner[12:12+b];apq=inner[12+b:]
 def word(i):
  n,i=vint(cp,i);w=cp[i:i+n];assert w and len(w)==n;w.decode('utf8');return w,i+n
 if tag==b'TAP1':
  gate,bits,M=struct.unpack_from('<BBH',cp,i);i+=4;D=1<<bits;T=[]
  assert 1<=bits<=16 and 0<M<=D
  for _ in range(M):
   w,i=word(i)
   if M==1:k=D
   else:z=(bits+7)//8;k=int.from_bytes(cp[i:i+z],'little');i+=z
   assert k>0;T.append((w,F(k,D)))
  assert i==len(cp)and len({w for w,a in T})==M and sum(a for w,a in T)==1
  return base,apq,(F(gate,256),T),{}
 mode,R=struct.unpack_from('<BH',cp,i);i+=3;rules={};assert mode in (0,1,2)and R
 def add(q,g,w):
  assert g and q not in rules
  rules[q]=(F(g,256),[(w,F(1))])
 if mode==0:
  for _ in range(R):
   q,i=vint(cp,i);g=cp[i];i+=1;w,i=word(i);add(q,g,w)
 else:
  M,i=vint(cp,i);D=[]
  for _ in range(M):w,i=word(i);D.append(w)
  assert len(set(D))==M
  if mode==1:
   for _ in range(R):
    q,i=vint(cp,i);g=cp[i];i+=1;j,i=vint(cp,i);add(q,g,D[j])
  else:
   K,i=vint(cp,i)
   for q in range(K):
    j,i=vint(cp,i)
    if j:g=cp[i];i+=1;add(q,g,D[j-1])
 assert len(rules)==R and i==len(cp)
 return base,apq,(F(0),[]),rules
class U:
 def __init__(self):self.n=0;self.lo=128;self.hi=191
 def allow(self,y):
  if self.n:return self.lo<=y<=self.hi
  return y<=127 or 194<=y<=244
 def observe(self,y):
  assert self.allow(y)
  if self.n:self.n-=1;self.lo=128;self.hi=191;return
  if y<=127:return
  self.lo=128;self.hi=191
  if y<=223:self.n=1
  elif y<=239:
   self.n=2
   if y==224:self.lo=160
   if y==237:self.hi=159
  else:
   self.n=3
   if y==240:self.lo=144
   if y==244:self.hi=143
class Decoder:
 def __init__(self,cp,rounded=False):
  b,m,self.default,self.rules=unpack(cp);self.base=APQ(b,m);self.rounded=rounded;assert not rounded,'exact trained outer law; do not silently round';self.reset()
 def reset(self):
  self.base.reset();self.u=U();self.b=F(1);self.pending={};self.cache=None;self.max_pending=0
 def starts(self):
  if self.cache is None:
   v,d=self.base.exact();allowed=[self.u.allow(y)for y in range(256)];Z=sum(x for x,a in zip(v,allowed)if a);assert Z>0
   p=[F(x,Z)if a else F(0)for x,a in zip(v,allowed)]
   assert sum(p)==1
   g,T=self.rules.get(self.base.q(),self.default) if not self.u.n else (F(0),[])
   B=self.b*(1-g);P=dict(self.pending)
   if g:
    for w,a in T:P[w]=P.get(w,F(0))+self.b*g*a
   self.cache=(B,P,p,F(Z,d))
  return self.cache
 def vector(self):
  B,P,p,z=self.starts();v=[B*x for x in p]
  for w,a in P.items():assert self.u.allow(w[0]);v[w[0]]+=a
  assert sum(v)==1 and all((x>0)==self.u.allow(y)for y,x in enumerate(v));return v
 def observe(self,y):
  assert self.u.allow(y);B,P,p,z=self.starts();base,_=self.base.observe(y);assert base==p[y]*z
  b=B*p[y];Q=defaultdict(F)
  for w,a in P.items():
   if w[0]!=y:continue
   if len(w)==1:b+=a
   else:Q[w[1:]]+=a
  total=b+sum(Q.values());assert total>0;self.b=b/total;self.pending={w:a/total for w,a in Q.items()};assert self.b+sum(self.pending.values())==1
  self.max_pending=max(self.max_pending,len(self.pending));self.u.observe(y);self.cache=None;return total,p[y]
def verify(cp,raw):
 d=Decoder(cp);Z=F(1);P=[];B=[];checks=0
 for i,y in enumerate(raw):
  B.append(d.rules.get(d.base.q(),d.default) if not d.u.n else (F(0),[]));v=d.vector();z,p=d.observe(y);assert v[y]==z;Z*=z;P.append(p);checks+=1
 # Independent exact boundary-prefix DAG (all complete and censored chunks).
 n=len(raw);A=[F(0)]*(n+1);A[0]=1
 for i in range(n):
  g,T=B[i]
  A[i+1]+=A[i]*(1-g)*P[i]
  if not g:continue
  for w,a in T:
   z=min(len(w),n-i)
   if raw[i:i+z]==w[:z]:A[min(i+len(w),n)]+=A[i]*g*a
 assert A[n]==Z
 return dict(raw_prefix_bytes=n,all_256_law_checks=checks,exact_marginal_stream_DAG_equal=True,max_merged_pending_suffixes=d.max_pending,numerator_bits=Z.numerator.bit_length(),denominator_bits=Z.denominator.bit_length())
if __name__=='__main__':
 cp=Path(sys.argv[1]).read_bytes();raw=Path(sys.argv[2]).read_bytes()[:int(sys.argv[3])];st=time.perf_counter();r=verify(cp,raw);r['seconds']=time.perf_counter()-st;r['cp_sha']=hashlib.sha256(cp).hexdigest();print(json.dumps(r))
