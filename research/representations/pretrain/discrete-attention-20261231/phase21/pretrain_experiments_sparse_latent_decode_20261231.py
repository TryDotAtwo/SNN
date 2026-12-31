"""Exact streaming decoder for SLSP positive default + sparse transition overrides.
A finite positive rational law; no assertion of efficient unbounded bit growth.
"""
import hashlib,json,sys,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import sparse as S
import latent as L

class Decoder:
 def __init__(self,cp):
  self.a,self.n,self.c,q=S.unpack(cp)
  E,G,T,pi=q
  self.E=L.exact_rows(E);self.G=L.exact_rows(G);self.pi=L.exact_rows(pi)[0]
  self.K=len(self.G);self.map={x:i for i,x in enumerate(self.a)}
  self.defs=[];self.edges=[]
  for op in T:
   D=[];V=[]
   for i,r in enumerate(op):
    den=sum(1<<int(k) for k in r);D.append(F(1,den))
    V.extend((i,int(j),F((1<<int(r[j]))-1,den)) for j in np.flatnonzero(r))
   self.defs.append(D);self.edges.append(V)
  self.cache={};self.reset()
 def reset(self):self.f=list(self.pi);self.pos=0
 def operator(self,x):
  if x not in self.cache:
   W=self.G[x];D=[sum((W[o]*self.defs[o][i] for o in range(self.c)),F(0)) for i in range(self.n)]
   V={}
   for o,w in enumerate(W):
    for i,j,v in self.edges[o]:
     k=(i,j);V[k]=V.get(k,F(0))+w*v
   self.cache[x]=(D,V)
  return self.cache[x]
 def vector(self):
  cat=[sum((self.f[i]*self.E[i][x] for i in range(self.n)),F(0)) for x in range(self.K)]
  out=[cat[len(self.a)]/(256-len(self.a))]*256 if len(self.a)<256 else [F(0)]*256
  for y,x in self.map.items():out[y]=cat[x]
  return out
 def observe(self,y):
  x=self.map.get(int(y),len(self.a));z=[a*r[x] for a,r in zip(self.f,self.E)];p=sum(z,F(0));D,V=self.operator(x)
  c=sum((a*d for a,d in zip(z,D)),F(0));u=[c]*self.n
  for (i,j),v in V.items():u[j]+=z[i]*v
  assert sum(u,F(0))==p
  self.f=[v/p for v in u];self.pos+=1
  if self.pos==S.DOC:self.reset()
  return p/(256-len(self.a)) if x==len(self.a) else p

def check(cp,init,raw,lib):
 start=time.perf_counter();d=Decoder(cp);exact=F(1);Y=[]
 # Cross-check decoder transition via literal all-op dense probability sums on the first actual byte.
 a,N,C,q=S.unpack(cp);T=L.exact_rows(q[2]);y=raw[0];x=d.map[y];z=[f*r[x] for f,r in zip(d.f,d.E)];p=sum(z,F(0))
 ref=[sum((d.G[x][o]*z[i]*T[o*N+i][j] for o in range(C) for i in range(N)),F(0))/p for j in range(N)]
 for k,y in enumerate(raw):
  v=d.vector();assert sum(v,F(0))==1 and all(t>0 for t in v)
  r=d.observe(y);assert r==v[y];exact*=r;Y.append(d.map[y])
  if k==0:assert ref==d.f
 Y=np.asarray(Y,np.uint16)[None,:];sc,M,stats=S.score(cp,Y,lib);hat=F(2)**sc.S
 for z,n in sc.Z.items():hat*=F(z)**(-n)
 err=F((1<<53)-M,1<<53);assert err*hat<=exact<=hat/err
 a0,N0,C0,q0=S.unpack(init);assert (a,N,C)==(a0,N0,C0)
 changes=[]
 for A,B in zip(q,q0):
  nz=A!=0;oz=B!=0
  changes.append(dict(entries=int(A.size),old_overrides=int(oz.sum()),new_overrides=int(nz.sum()),births=int((nz&~oz).sum()),deaths=int((~nz&oz).sum()),retuned=int((nz&oz&(A!=B)).sum()),rows_changed=int(np.any(A!=B,axis=-1).sum())))
 print(json.dumps(dict(type='DECODER',prefix_bytes=len(raw),normalized_raw_vectors=len(raw),literal_dense_transition_equal=True,exact_likelihood_in_certificate=True,
 exact_numerator_bits=exact.numerator.bit_length(),exact_denominator_bits=exact.denominator.bit_length(),approximate_bits=sc.bits(),cached_observed_ops=len(d.cache),changes=changes,
 distinct_transition_operators=len({r.tobytes() for r in q[2]}),distinct_byte_routes=len({r.tobytes() for r in q[1]}),distinct_emission_rows=len({r.tobytes() for r in q[0]}),
 wire_delta=len(cp)-len(init),score_stats=stats,sec=time.perf_counter()-start,sha256=hashlib.sha256(cp).hexdigest())),flush=True)
if __name__=='__main__':check(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),Path(sys.argv[3]).read_bytes()[:2],S.loadlib(sys.argv[4]))
