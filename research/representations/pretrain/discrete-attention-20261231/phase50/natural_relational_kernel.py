"""Learn an address-equivariant finite-support relation kernel from raw pairs.

The model class is natural under order-preserving injections: a fact has the
explicit support of its address fields, and depends on the induced labelled
source subword on that support. Unknown local keys are the sparse zero kernel.
Canonical fact order is part of the paid representation; raw replay required.
"""
from affine_address_template import numeric,spelling,encstr,uv,zig
from affine_address_grid import candidates
from collections import defaultdict
from itertools import product
from bisect import bisect_right
import time

def raw_split(y,d):
 if not y:return ()
 if d is None:return (tuple(y),)
 T=[[]]
 for t in y:
  if t==d:T.append([])
  else:T[-1].append(t)
 return tuple(map(tuple,T))if all(T)else None
def parsed(x,y,d,grid):
 T=raw_split(y,d)
 if T is None:return None
 F=[]
 for f in T:
  A=[];S=set()
  for t in f:
   v=numeric(t)
   if v is None or v[0]not in grid:A.append((0,t));continue
   z,n=v;k,b=grid[z]
   if (n-b)%k:return None
   j=(n-b)//k
   if not 0<=j<len(x):return None
   S.add(j);A.append((1,z,j))
  S=tuple(sorted(S));idx={j:i for i,j in enumerate(S)}
  F.append((S,tuple(a if a[0]==0 else(1,a[1],idx[a[2]])for a in A)))
 return tuple(F)
def positions(x):
 D=defaultdict(list)
 for i,w in enumerate(x):D[w].append(i)
 return D
def occurrences(D,key):
 def go(i,last,p):
  if i==len(key):yield p;return
  Z=D.get(key[i],())
  for j in Z[bisect_right(Z,last):]:yield from go(i+1,j,p+(j,))
 yield from go(0,-1,())
def fact_render(S,A,grid):
 Z=[]
 for a in A:
  if a[0]==0:Z.append(a[1])
  else:
   _,f,r=a;k,b=grid[f];Z.append(spelling(f,k*S[r]+b))
 return tuple(Z)
def order_key(S,A,grid,order):
 # Two coordinate-free canonical lex orders (support then local template,
 # or local template then support); actual selection by exact raw replay.
 if order==0:return S,A
 if order==1:return A,S
 if order==2:return S[::-1],A
 if order==3:return A,S[::-1]
 raise ValueError(order)
def decode_model(model,x):
 d,grid,K,order=model;D=positions(x);F=[]
 for key,V in K.items():
  for S in occurrences(D,key):
   for A in V:F.append((S,A))
 F.sort(key=lambda z:order_key(*z,grid,order))
 Y=[]
 for i,(S,A)in enumerate(F):
  if i:
   if d is None:return None
   Y.append(d)
  Y.extend(fact_render(S,A,grid))
 return tuple(Y)
def induce(P,d,grid):
 K={};R=[]
 for x,y in P:
  F=parsed(x,y,d,grid)
  if F is None:return None
  G=defaultdict(list)
  for S,A in F:G[S].append(A)
  G={S:tuple(sorted(V))for S,V in G.items()}
  for S,V in G.items():
   key=tuple(x[j]for j in S)
   if key in K and K[key]!=V:return None
   K[key]=V
  R.append((x,G))
 # Every occurrence of every nonzero kernel must agree, including empty
 # observed support. This is the negative/all-use constraint.
 for x,G in R:
  D=positions(x)
  for key,V in K.items():
   for S in occurrences(D,key):
    if G.get(S,())!=V:return None
 return K
def seq(x):return uv(len(x))+b''.join(map(encstr,x))
def wire(model):
 d,grid,K,order=model;b=bytearray(b'NRK1')+ (b'\0'if d is None else b'\1'+encstr(d))+uv(len(grid))
 for f,(k,z)in sorted(grid.items()):b+=encstr(f[0])+encstr(f[1])+uv(zig(k))+uv(zig(z))
 b+=uv(order)+uv(len(K))
 for key,V in sorted(K.items()):
  b+=seq(key)+uv(len(V))
  for A in V:
   b+=uv(len(A))
   for a in A:
    if a[0]==0:b+=b'\0'+encstr(a[1])
    else:b+=b'\1'+encstr(a[1][0])+encstr(a[1][1])+uv(a[2])
 return bytes(b)
def fit(pairs,seconds):
 P=tuple((tuple(x),tuple(y))for x,y in pairs);start=time.perf_counter();G=candidates(P)
 fs=sorted(f for f,z in G.items()if z['status']=='compatible')
 M=[(None,)+tuple(G[f]['grids'])for f in fs]
 D=[None]+sorted({t for _,y in P for t in y});r=[];best=None;complete=True;attempts=0
 for Q in product(*M):
  g={f:z for f,z in zip(fs,Q)if z is not None}
  for d in D:
   if time.perf_counter()-start>=seconds:complete=False;break
   attempts+=1;K=induce(P,d,g)
   if K is None:continue
   for o in range(4):
    model=d,g,K,o
    if not all(decode_model(model,x)==y for x,y in P):continue
    w=wire(model);z=(len(w),w,model)
    r.append(dict(delimiter=d,grid=tuple(sorted(g.items())),order=o,wire=len(w),kernel=len(K)))
    if best is None or z[:2]<best[:2]:best=z
  if not complete:break
 return (None if best is None else best[2]),dict(attempts=attempts,complete=complete,feasible=r,wire=None if best is None else best[0],seconds=time.perf_counter()-start)

def control():
 from itertools import product
 def target(x):
  F=[]
  for i,a in enumerate(x):
   if a=='a':
    F.append(((i,),('u','p'+str(i))))
    for j in range(i+1,len(x)):
     if x[j]=='b':F.append(((i,j),('r','p'+str(i),'p'+str(j))))
  F.sort();y=[]
  for i,(_,v)in enumerate(F):
   if i:y.append(';')
   y.extend(v)
  return tuple(y)
 X=[x for n in range(4)for x in product('ab',repeat=n)]
 P=[(x,target(x))for x in X];M,r=fit(P,30);assert M is not None
 z=tuple('aaababaabbbabba')
 assert decode_model(M,z)==target(z)
 r['raw_lookup']=4+len(uv(len(P)))+sum(len(seq(x))+len(seq(y))for x,y in P);r['unseen_exact']=True
 r['kernel']=repr(M)
 return r
if __name__=='__main__':
 import json;print(json.dumps(control()))

def read(data):
 from affine_address_template import readuv,readstr,unzig
 if data[:4]!=b'NRK1':raise ValueError('magic')
 tag=data[4];i=5
 if tag==0:d=None
 elif tag==1:d,i=readstr(data,i)
 else:raise ValueError('chart tag')
 n,i=readuv(data,i);grid={}
 for _ in range(n):
  p,i=readstr(data,i);q,i=readstr(data,i);a,i=readuv(data,i);b,i=readuv(data,i);grid[p,q]=unzig(a),unzig(b)
 o,i=readuv(data,i);n,i=readuv(data,i);K={}
 for _ in range(n):
  k,i=readuv(data,i);key=[]
  for _ in range(k):w,i=readstr(data,i);key.append(w)
  m,i=readuv(data,i);V=[]
  for _ in range(m):
   k,i=readuv(data,i);A=[]
   for _ in range(k):
    tag=data[i];i+=1
    if tag==0:w,i=readstr(data,i);A.append((0,w))
    elif tag==1:
     p,i=readstr(data,i);q,i=readstr(data,i);r,i=readuv(data,i);A.append((1,(p,q),r))
    else:raise ValueError('atom tag')
   V.append(tuple(A))
  K[tuple(key)]=tuple(V)
 if i!=len(data):raise ValueError('trailing bytes')
 return d,grid,K,o
