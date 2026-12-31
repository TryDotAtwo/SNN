"""Portable exact raw decoder for SLM1, lazy observed-operator materialization."""
import json,math,sys,time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import latent as L
class Decoder:
 def __init__(self,cp):
  a,S,C,q=L.unpack(cp);self.a=a;self.S=S;self.C=C;E,G,T,pi=map(L.exact_rows,q);self.E=E;self.G=G;self.T=T;self.pi=pi[0];self.K=len(G)
  self.map={x:i for i,x in enumerate(a)};self.cache={};self.reset()
 def reset(self):self.f=list(self.pi);self.pos=0
 def matrix(self,x):
  if x not in self.cache:
   self.cache[x]=[[sum((self.G[x][o]*self.T[o*self.S+i][j] for o in range(self.C)),F(0)) for j in range(self.S)] for i in range(self.S)]
  return self.cache[x]
 def vector(self):
  cats=[sum((self.f[s]*self.E[s][x] for s in range(self.S)),F(0)) for x in range(self.K)]
  out=[cats[len(self.a)]/(256-len(self.a))]*256 if len(self.a)<256 else [F(0)]*256
  for x,i in self.map.items():out[x]=cats[i]
  return out
 def observe(self,y):
  x=self.map.get(int(y),len(self.a));a=[self.f[i]*self.E[i][x] for i in range(self.S)];p=sum(a,F(0));T=self.matrix(x)
  self.f=[sum((a[i]*T[i][j] for i in range(self.S)),F(0))/p for j in range(self.S)]
  self.pos+=1
  if self.pos==L.DOC:self.reset()
  return p/(256-len(self.a)) if x==len(self.a) else p
def check(cp,init,raw,lib):
 st=time.perf_counter();d=Decoder(cp);P=F(1);Y=[]
 for y in raw:
  v=d.vector();assert sum(v,F(0))==1 and v[y]>0
  p=d.observe(y);assert p==v[y];P*=p;Y.append(d.map.get(y,len(d.a)))
 Y=np.asarray(Y,np.uint16)[None,:];sc,M=L.score(cp,Y,lib)
 # Actual TRAIN prefix contains no OOV under fitted alphabet.
 assert all(y in d.map for y in raw)
 hat=F(2)**sc.S
 for z,n in sc.Z.items():hat*=F(z)**(-n)
 err=F((1<<53)-M,1<<53);assert err*hat<=P<=hat/err
 a,S,C,q=L.unpack(cp);a0,S0,C0,q0=L.unpack(init);assert (a,S,C)==(a0,S0,C0)
 def canonical(x):return x-x.min(axis=-1,keepdims=True)
 changes=[]
 for A,B in zip(q,q0):
  x=canonical(A);y=canonical(B);delta=x!=y
  changes.append(dict(entries=int(delta.sum()),total=int(x.size),rows_changed=int(np.any(delta,axis=-1).sum()),rows=int(x.reshape(-1,x.shape[-1]).shape[0])))
 T=canonical(q[2]);G=canonical(q[1]);E=canonical(q[0]);op=len({x.tobytes() for x in T});route=len({x.tobytes() for x in G});em=len({x.tobytes() for x in E})
 print(json.dumps(dict(type='DECODER',prefix_bytes=len(raw),normalized_raw_vectors=len(raw),exact_likelihood_in_certificate=True,exact_numerator_bits=P.numerator.bit_length(),exact_denominator_bits=P.denominator.bit_length(),
   approximate_bits=sc.bits(),cached_observed_operators=len(d.cache),changes=changes,distinct_transition_operators=op,distinct_byte_routes=route,distinct_emission_rows=em,sec=time.perf_counter()-st)),flush=True)
if __name__=='__main__':check(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),Path(sys.argv[3]).read_bytes()[:8],L.loadlib(sys.argv[4]))
