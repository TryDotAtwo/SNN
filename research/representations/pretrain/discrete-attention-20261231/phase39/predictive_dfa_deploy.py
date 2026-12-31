"""Exact portable PDA1 learned control + frozen causal context/Dirichlet law.
All original byte probabilities positive; counts are exact unbounded integers."""
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction
import struct,sys,json,hashlib,time,random
import shared_decode as C
from integer_attention_deploy import pack
def parse_module(m,K):
 if m[:4]==b'BAS1':base=m;f=[[0]*256]
 else:
  assert m[:4]==b'PDA1';n=struct.unpack_from('<H',m,4)[0];base=m[6:6+n];p=6+n;S=m[p];p+=1;assert S>=2;f=[]
  for _ in range(S):
   d,c=m[p:p+2];p+=2;assert d<S;row=[d]*256;seen=set()
   for j in range(c):
    y,v=m[p:p+2];p+=2;assert y not in seen and v<S and v!=d;seen.add(y);row[y]=v
   f.append(row)
  assert p==len(m)
 assert base[:4]==b'BAS1';e,k=struct.unpack_from('<hH',base,4);assert len(base)==8+4*k
 ex=[e]*K;seen=set()
 for q,v in struct.iter_unpack('<Hh',base[8:]):
  assert q<K and q not in seen;seen.add(q);ex[q]=v
 return ex,f
class Decoder:
 def __init__(self,cp):
  assert cp[:4]==b'IAC1';n=struct.unpack_from('<I',cp,4)[0];r,G=C.parse(cp[8:8+n]);self.ac,self.stats=C.compile_ac(r,G);self.K=len(self.ac['go'])+1;self.e,self.f=parse_module(cp[8+n:],self.K);self.reset()
 def reset(self):
  self.q=self.ac['root'];self.s=0;self.t=0;self.N=Counter();self.C=defaultdict(Counter);self.cache={}
 def key(self):return self.K-1 if not self.t else self.q
 def base(self):
  k=self.key()
  if k not in self.cache:self.cache[k]=tuple(C.numerators(bytes(self.ac['bos']if not self.t else self.ac['oq'][self.ac['out'][self.q]])))
  return self.cache[k]
 def exact(self):
  q=self.key();key=(q,self.s);b=self.base();e=self.e[q];a=1<<max(e,0);k=1<<max(-e,0);d=(a+k*self.N[key])<<64;v=[a*z+(k*self.C[key][y]<<64)for y,z in enumerate(b)]
  assert min(v)>0 and sum(v)==d;return v,d
 def observe(self,y):
  key=(self.key(),self.s);self.N[key]+=1;self.C[key][y]+=1;self.q=int(self.ac['go'][self.q,y]);self.s=self.f[self.s][y];self.t+=1
 def sample(self,rng):
  v,d=self.exact();a=rng.randrange(d)
  for y,p in enumerate(v):
   if a<p:self.observe(y);return y
   a-=p
  raise RuntimeError
def verify(base,m,events,limit,output):
 cp=pack(base,m);d=Decoder(cp);raw=Path(events).read_bytes();K,T=struct.unpack_from('<II',raw);assert K==d.K
 N=Counter();C0=Counter();state=0;checks=0
 for q,y,b in struct.iter_unpack('<HBQ',raw[8:8+min(T,limit)*11]):
  k=d.key();assert k==q and d.s==state and d.base()[y]==b
  e=d.e[q];a=1<<max(e,0);s=1<<max(-e,0);v,den=d.exact();key=(q,state)
  assert v[y]==a*b+(s*C0[key,y]<<64)and den==(a+s*N[key])<<64
  C0[key,y]+=1;N[key]+=1;state=d.f[state][y];d.observe(y);checks+=1
 Path(output).write_bytes(cp)
 print(json.dumps(dict(full_cp_bytes=len(cp),module_bytes=len(m),states=len(d.f),context_states=K,all_256_normalization_checks=checks,exact_reference_event_checks=checks,sha=hashlib.sha256(cp).hexdigest(),module_sha=hashlib.sha256(m).hexdigest(),touched_count_rows=len(d.N),touched_symbol_counts=sum(len(x)for x in d.C.values()))))
if __name__=='__main__':verify(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),sys.argv[3],int(sys.argv[4]),sys.argv[5])
