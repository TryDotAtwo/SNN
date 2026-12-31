"""Portable exact positive multiplicative incidence memory (APM1).
Formal finite key/query sets, dynamic aggregate append/delete and full law.
Explicit memory admission chooses expansion or direct dictionary; not a
claimed full-wall optimal selector."""
import math,struct,time,json,sys
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from additive_attention_deploy import Decoder as Old
from product_attention_fit import wire
class Memory:
 def __init__(self,K,F0,product,backend='auto',extra_rows=None):
  self.K=K;self.F=F0;self.product=product;self.N=Counter();self.C=defaultdict(Counter);self.terms={}
  cap=K if extra_rows is None else extra_rows
  if backend!='direct':
   for e,V,U in F0:
    old=list(self.terms.items());self.terms[(V,U)]=self.terms.get((V,U),F(0))+F(2)**e
    if product:
     for (W,S),a in old:
      z=(V&W,U&S)
      if all(z):self.terms[z]=self.terms.get(z,F(0))+a*F(2)**e
    if backend=='auto'and len(self.terms)>cap:self.terms={};backend='direct';break
  self.backend='direct'if backend=='direct'else'expansion';self.Nf=Counter();self.Cf=defaultdict(Counter)
 def update(self,k,y,d=1):
  assert 0<=k<self.K and 0<=y<256 and d in (-1,1)
  assert self.C[k][y]+d>=0
  self.N[k]+=d;self.C[k][y]+=d
  if self.N[k]==0:del self.N[k]
  if self.C[k][y]==0:del self.C[k][y]
  for j,((V,U),w) in enumerate(self.terms.items()):
   if k in V:
    self.Nf[j]+=d;self.Cf[j][y]+=d
    if not self.Cf[j][y]:del self.Cf[j][y]
 def weight(self,q,k):
  X=[F(2)**e for e,V,U in self.F if q in U and k in V]
  return (math.prod(1+x for x in X)-1 if self.product else sum(X,F(0)))
 def moments(self,q):
  N=F(self.N[q]);A=[F(self.C[q][y])for y in range(256)]
  if self.backend=='direct':
   for k,n in self.N.items():
    w=self.weight(q,k)
    if w:
     N+=w*n
     for y,c in self.C[k].items():A[y]+=w*c
  else:
   for j,((V,U),w)in enumerate(self.terms.items()):
    if q in U:
     N+=w*self.Nf[j]
     for y,c in self.Cf[j].items():A[y]+=w*c
  assert N==sum(A)and min(A)>=0;return N,A
class Decoder:
 def __init__(self,cp,backend='auto',extra_rows=None):
  assert cp[:4]==b'IAC1';n=struct.unpack_from('<I',cp,4)[0];tag=cp[8+n:12+n];assert tag in (b'APM1',b'AQM1')
  de=Old(cp[:8+n]+b'AQM1'+cp[12+n:]);self.ac=de.ac;self.K=de.K;self.e=de.e;self.F=[(e,frozenset(V),frozenset(U))for e,V,U in de.F];self.M=Memory(self.K,self.F,tag==b'APM1',backend,extra_rows);self.s=self.ac['root'];self.n=0
 def q(self):return self.K-1 if not self.n else self.s
 def vector(self):
  import shared_decode as C
  q=self.q();b=C.numerators(bytes(self.ac['bos']if not self.n else self.ac['oq'][self.ac['out'][self.s]]));N,A=self.M.moments(q);al=F(2)**int(self.e[q])
  v=[(al*F(x,1<<64)+a)/(al+N)for x,a in zip(b,A)];assert sum(v)==1 and min(v)>0;return v
 def observe(self,y):q=self.q();self.M.update(q,y);self.s=int(self.ac['go'][self.s,y]);self.n+=1
if __name__=='__main__':
 root=Path('.');st=time.perf_counter()
 # Overlapping support with positive, negative, zero exponents; same
 # general dynamic state on all queries and deletions.
 G=[(-2,frozenset({0,1,2}),frozenset({0,1,3})),(0,frozenset({1,2,3}),frozenset({0,2,3})),(1,frozenset({0,2,3}),frozenset({0,1,2}))]
 A=Memory(4,G,True,'direct');B=Memory(4,G,True,'expansion');C=Memory(4,G,True,'auto')
 assert C.backend=='direct'
 seq=[(k,y)for y in range(4)for k in range(4)];checks=0
 for d,H in [(1,seq),(-1,reversed(seq))]:
  for k,y in H:
   for M in (A,B,C):M.update(k,y,d)
   for q in range(4):assert A.moments(q)==B.moments(q)==C.moments(q);checks+=1
 # Actual frozen candidates: raw vector equality, no extra heldout.
 base=Path('warpeace_base_model.bin').read_bytes();A0=Path('warpeace_product_additive_candidate.bin').read_bytes();M0=Path('warpeace_product_product_candidate.bin').read_bytes()
 pack=lambda z:b'IAC1'+struct.pack('<I',len(base))+base+z
 D=Decoder(pack(M0),'direct');E=Decoder(pack(M0),'expansion');F0=Decoder(pack(A0),'expansion')
 raw=Path('warpeace_memory.raw').read_bytes()[:256]
 for y in raw:assert D.vector()==E.vector()==F0.vector();D.observe(y);E.observe(y);F0.observe(y)
 print(json.dumps(dict(generic_append_delete_checks=checks,generic_expanded_terms=len(B.terms),auto_fallback=C.backend,actual_fit_prefix_checks=len(raw),actual_product_terms=len(E.M.terms),actual_same_law_as_matched_additive=True,seconds=time.perf_counter()-st)))
