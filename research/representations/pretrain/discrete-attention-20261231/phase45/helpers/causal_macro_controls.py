"""Source-only checker for natural macro compiler; no corpus."""
from causal_macro_natural import *
from random import Random
from itertools import product
from collections import Counter,defaultdict
from functools import lru_cache
from math import prod

def brute_ppm(raw,t,D,y):
 seen=set();p=F(1)
 for d in range(min(D,t),-1,-1):
  h=raw[t-d:t];C=Counter(raw[j]for j in range(d,t)if raw[j-d:j]==h and raw[j]not in seen)
  if not C:continue
  n=sum(C.values());u=len(C);av=256-len(seen)
  den=n+(u if u!=av else 0)
  if y in C:return p*F(C[y],den)
  p*=F(u,den);seen.update(C)
 return p/F(256-len(seen))

def ctl():
 C=Counter();r=Random(12);raw=bytes(r.randrange(4)for _ in range(31));idx=Index(raw)
 O=skeletons()
 for o in O:
  for L in product(range(1,4),repeat=variable_count(o)):
   n,D0=layout(o,L);S=list(map(int,starts(idx,n,D0)));T=[]
   for i in range(len(raw)-n+1):
    if all(raw[i+b:i+b+l]==(raw[i+a:i+a+l][::-1]if rev else raw[i+a:i+a+l])for a,b,l,rev in D0):T.append(i)
   assert S==T;C["exact_match_tuples"]+=1
   for i in range(max(0,len(raw)-n+1),len(raw)):
    a=partial(raw,i,n,D0);b=[];ok=True
    for s,d,l,rev in D0:
     if i+d>=len(raw):break
     x=raw[i+s:i+s+l];x=x[::-1]if rev else x
     k=min(l,len(raw)-i-d)
     if raw[i+d:i+d+k]!=x[:k]:ok=False;break
     b.append((i+d,i+d+k))
    assert a==(b if ok else None);C["censored_tuples"]+=1
 for d,(A,K,N)in enumerate(gatekeys(raw,4),1):
  for i in range(d,len(raw)):
   s=int(K[A[i]]).to_bytes(d,"big");assert s==raw[i-d:i];C["suffix_keys"]+=1
 p,l,meta=ppm_scalar(raw,4,2+13*len(raw))
 for i,y in enumerate(raw):
  assert F(*p[i])==brute_ppm(raw,i,4,y);C["ppm_scalar"]+=1
 # Proper binary causal base with genuinely changing history-dependent
 # spelling probabilities, independently enumerate all macro outputs.
 @lru_cache(None)
 def prob(h,y):
  a=1+h.count(0);b=1+h.count(1);return F(a if y==0 else b,a+b)
 def atoms(h,o,M):
  Q=defaultdict(F)
  for ll in product(range(1,M+1),repeat=variable_count(o)):
   def go(i,s,v,w):
    if i==len(o):Q[s]+=w;return
    x=o[i]
    if x[0]=="ref"and x[1]not in v:
     j=x[1]
     for z in product((0,1),repeat=ll[j]):
      z=bytes(z);p=F(1);h0=h+s
      for y in z:p*=prob(h0,y);h0+=bytes([y])
      go(i+1,s+z,dict(v)|{j:z},w*p)
    else:
     z=v[x[1]]if x[0]=="ref"else v[x[2][0]][::-1]
     go(i+1,s+z,v,w)
   go(0,b"",{},F(1,M**len(ll)))
  assert sum(Q.values())==1;return Q
 def oracle(x,o,M,suf,g):
  n=len(x)
  @lru_cache(None)
  def f(i):
   if i==n:return F(1)
   h=x[:i];active=not suf or h.endswith(suf)
   d=F(g,256)if active else F(0)
   z=(1-d)*prob(h,x[i])*f(i+1)
   if d:
    for y,p in atoms(h,o,M).items():
     if x[i:].startswith(y):z+=d*p*f(i+len(y))
     elif y.startswith(x[i:]):z+=d*p
   return z
  return f(0)
 for o in [(("ref",0),("ref",0)),(("ref",0),("ref",1),("op",0,(0,))), (("ref",0),("ref",1),("ref",0),("ref",1))]:
  for M in(1,2,3):
   for suf in(b"",b"\x00",b"\x01\x00"):
    for n in range(1,5):
     for x in product((0,1),repeat=n):
      x=bytes(x);ps=[prob(x[:i],y)for i,y in enumerate(x)];P=[(z.numerator,z.denominator)for z in ps];A=Arithmetic(48)
      e,m,L=compile_events(x,P,o,M,suf,Index(x),A)
      assert not L["refused"]
      g=53;z=exact_sparse(e,m,g,A);q=oracle(x,o,M,suf,g)/prod(ps)
      assert z.contains(q);C["causal_fullprefix"]+=1
    w=pack(o,M,suf,53);assert unpack(w)==(o,M,suf,53);C["wire"]+=1
 return dict(C,shapes=len(O))
if __name__=="__main__":print(json.dumps(ctl(),sort_keys=True))
