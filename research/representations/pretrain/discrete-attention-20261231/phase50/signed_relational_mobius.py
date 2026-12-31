"""Canonical signed visible-fact interaction kernel on downward-closed raw pairs.

At each source word x, subtract all proper-subword kernel contributions.
Residual is the full-support Mobius coefficient. No gold hidden supports.
Negative raw total after extrapolation is undefined, not clipped.
"""
from natural_relational_kernel import parsed,raw_split,positions,occurrences,fact_render,order_key
from affine_address_grid import candidates
from affine_address_template import encstr,uv,zig
from collections import Counter
from itertools import product
import time

def counts(K,x,g):
 D=positions(x);R=Counter()
 for k,V in K.items():
  for S in occurrences(D,k):
   for A,c in V.items():R[fact_render(S,A,g)]+=c
 return {z:n for z,n in R.items()if n}
def full_template(x,z,g):
 F=parsed(x,z,None,g)
 if F is None or len(F)!=1:return None
 S,A=F[0]
 return tuple(a if a[0]==0 else(1,a[1],S[a[2]])for a in A)
def induced(P,d,g):
 K={}
 for x in sorted(P,key=lambda x:(len(x),x)):
  Y=raw_split(P[x],d)
  if Y is None:return None
  R=Counter(Y);R.subtract(counts(K,x,g))
  V={}
  for z,c in R.items():
   if not c:continue
   A=full_template(x,z,g)
   if A is None:return None
   V[A]=c
  if V:K[x]=V
 return K
def decode(M,x):
 d,g,K,o=M;R=counts(K,x,g);F=[]
 for z,c in R.items():
  if c<0:return None
  A=parsed(x,z,None,g)
  if A is None or len(A)!=1:return None
  S,T=A[0];F.append((S,T,z,c))
 F.sort(key=lambda t:order_key(t[0],t[1],g,o));Y=[]
 for S,T,z,c in F:
  for _ in range(c):
   if Y:
    if d is None:return None
    Y.append(d)
   Y.extend(z)
 return tuple(Y)
def seq(x):return uv(len(x))+b''.join(map(encstr,x))
def wire(M):
 d,g,K,o=M;b=bytearray(b'SMK1')+(b'\0'if d is None else b'\1'+encstr(d))+uv(len(g))
 for f,(k,z)in sorted(g.items()):b+=encstr(f[0])+encstr(f[1])+uv(zig(k))+uv(zig(z))
 b+=uv(o)+uv(len(K))
 for key,V in sorted(K.items()):
  b+=seq(key)+uv(len(V))
  for A,c in sorted(V.items()):
   b+=uv(zig(c))+uv(len(A))
   for a in A:
    if a[0]==0:b+=b'\0'+encstr(a[1])
    else:b+=b'\1'+encstr(a[1][0])+encstr(a[1][1])+uv(a[2])
 return bytes(b)
def fit(pairs,seconds):
 P={}
 for x,y in pairs:
  x,y=tuple(x),tuple(y)
  if x in P and P[x]!=y:raise ValueError('nonfunction')
  P[x]=y
 if any(x[:i]+x[i+1:]not in P for x in P for i in range(len(x))):
  return None,dict(status='not_downward_closed')
 start=time.perf_counter();G=candidates(P.items());fs=sorted(f for f,z in G.items()if z['status']=='compatible')
 V=[(None,)+tuple(G[f]['grids'])for f in fs];D=[None]+sorted({t for y in P.values()for t in y});best=None;attempts=0;complete=True
 for Q in product(*V):
  g={f:z for f,z in zip(fs,Q)if z is not None}
  for d in D:
   if time.perf_counter()-start>=seconds:complete=False;break
   attempts+=1;K=induced(P,d,g)
   if K is None:continue
   for o in range(4):
    M=d,g,K,o
    if not all(decode(M,x)==y for x,y in P.items()):continue
    w=wire(M);q=(len(w),w,M)
    if best is None or q[:2]<best[:2]:best=q
  if not complete:break
 return (None if best is None else best[2]),dict(status='complete'if complete else'unresolved',attempts=attempts,wire=None if best is None else best[0],seconds=time.perf_counter()-start)

def control():
 from itertools import product
 def target(x):
  F=[];m=0
  for i,a in enumerate(x):
   if a=='b':m+=1
   if a=='a':F.extend([('u','p'+str(i))]*((m-1)**2))
  Y=[]
  for j,v in enumerate(F):
   if j:Y.append(';')
   Y.extend(v)
  return tuple(Y)
 P=[(x,target(x))for n in range(4)for x in product('ab',repeat=n)]
 M,r=fit(P,30);assert M is not None and M[0]==';'
 z=tuple('bbaabbbabaa');assert decode(M,z)==target(z)
 # Exact recovered kernel gives polynomial (m-1)^2 for every finite input:
 C={k:tuple(V.values())for k,V in M[2].items()};assert C=={('a',):(1,),('b','a'):(-1,),('b','b','a'):(2,)}
 r['coefficient_keys']={''.join(k):v for k,v in C.items()};r['unseen_exact']=True;r['rows']=len(P)
 r['missing_subword_refused']=fit([(('a','b'),('x',))],30)[1]['status']=='not_downward_closed'
 return r
if __name__=='__main__':
 import json;print(json.dumps(control()))

def read(data):
 from affine_address_template import readuv,readstr,unzig
 if data[:4]!=b'SMK1':raise ValueError('magic')
 tag=data[4];i=5
 if tag==0:d=None
 elif tag==1:d,i=readstr(data,i)
 else:raise ValueError('chart tag')
 n,i=readuv(data,i);g={}
 for _ in range(n):
  p,i=readstr(data,i);q,i=readstr(data,i);k,i=readuv(data,i);z,i=readuv(data,i);g[p,q]=unzig(k),unzig(z)
 o,i=readuv(data,i);n,i=readuv(data,i);K={}
 for _ in range(n):
  k,i=readuv(data,i);x=[]
  for _ in range(k):w,i=readstr(data,i);x.append(w)
  m,i=readuv(data,i);V={}
  for _ in range(m):
   c,i=readuv(data,i);k,i=readuv(data,i);A=[]
   for _ in range(k):
    tag=data[i];i+=1
    if tag==0:w,i=readstr(data,i);A.append((0,w))
    elif tag==1:p,i=readstr(data,i);q,i=readstr(data,i);r,i=readuv(data,i);A.append((1,(p,q),r))
    else:raise ValueError('atom tag')
   V[tuple(A)]=unzig(c)
  K[tuple(x)]=V
 if i!=len(data):raise ValueError('trailing bytes')
 return d,g,K,o
