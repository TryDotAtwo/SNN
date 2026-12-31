"""Exact support discovery for arbitrary finite raw input/output-coordinate maps.

A colliding pair with different outputs proves every feasible extension must add
a coordinate on which the pair differs. No fixed subset/rank cap. The table
and support are paid in the same portable wire; unknown keys abstain.
"""
from affine_address_template import uv,encstr
from collections import defaultdict
from heapq import heappush,heappop
import time,math
def value(v):
 if v is None:return b'\0'
 if isinstance(v,tuple):return b'\2'+uv(len(v))+b''.join(map(encstr,v))
 return b'\1'+encstr(v)
def support_code(S):return uv(len(S))+b''.join(map(uv,S))
def encode(S,T):
 return support_code(S)+uv(len(T))+b''.join(b''.join(map(encstr,k))+value(v)for k,v in sorted(T.items()))
def examine(X,Y,S):
 # At each partial support, each distinct target within each key requires a
 # distinct full key in any feasible extension. Include mandatory bytes now.
 D={};witness=None
 for i,(x,y)in enumerate(zip(X,Y)):
  k=tuple(x[j]for j in S);A=D.setdefault(k,{})
  if witness is None and A and y not in A:witness=(next(iter(A.values())),i)
  A.setdefault(y,i)
 n=sum(map(len,D.values()))
 bound=len(support_code(S))+len(uv(n))+sum(sum(map(lambda z:len(value(z)),A))+len(A)*sum(map(lambda t:len(encstr(t)),k))for k,A in D.items())
 if witness is None:return bound,None,{k:next(iter(A))for k,A in D.items()}
 return bound,witness,None
def fit_column(X,Y,deadline=math.inf,required=()):
 X,Y=tuple(X),tuple(Y)
 if not X or len(X)!=len(Y):raise ValueError('shape')
 n=len(X[0]);assert all(len(x)==n for x in X)
 U=tuple(range(n));b,w,T=examine(X,Y,U)
 if T is None:return None,dict(status='infeasible',nodes=1,pruned=0)
 best=(b,encode(U,T),U,T);assert len(best[1])==b
 Q=[];seen=set();nodes=0;pruned=0;complete=True
 def offer(S):
  nonlocal nodes,pruned,best
  if S in seen:return
  seen.add(S);nodes+=1;b,w,T=examine(X,Y,S)
  if b>best[0]:pruned+=1;return
  if T is not None:
   q=(b,encode(S,T),S,T);assert len(q[1])==b
   if q[:2]<best[:2]:best=q
   return
  heappush(Q,(b,S,w))
 offer(tuple(required))
 while Q:
  if time.perf_counter()>=deadline:complete=False;break
  b,S,(i,j)=heappop(Q)
  if b>best[0]:pruned+=1;continue
  # Every feasible extension must split this conflicting pair.
  for k in range(n):
   if X[i][k]!=X[j][k]and k not in S:offer(tuple(sorted(S+(k,))))
 return (best[2],best[3]),dict(status='optimal'if complete else'unresolved',wire=best[0],nodes=nodes,pruned=pruned,queued=len(Q))
def predict(model,x):
 if model is None:return None,False
 S,T=model;k=tuple(x[j]for j in S)
 return (T[k],True)if k in T else(None,False)

def forced_columns(X,Y,m):
 # Across each leave-one-coordinate-out class, every target column differing
 # from a representative proves that coordinate essential. No pair explosion.
 n=len(X[0]);masks=[0]*m
 for i in range(n):
  R={}
  for x,y in zip(X,Y):
   k=x[:i]+x[i+1:]
   if k not in R:R[k]=y;continue
   z=R[k]
   if y==z:continue
   for j in range(max(len(y),len(z))):
    a=y[j]if j<len(y)else None;b=z[j]if j<len(z)else None
    if a!=b:masks[j]|=1<<i
 return tuple(tuple(i for i in range(n)if mask>>i&1)for mask in masks)

def fit_pairs(pairs,seconds,use_forced=True):
 """Source length is a known observable; target length never used to route.
    STOP is a paid value, and unseen length/key returns undefined/fallback.
 """
 start=time.perf_counter();deadline=start+seconds;G=defaultdict(list)
 for x,y in pairs:G[len(x)].append((tuple(x),tuple(y)))
 models={};reports={}
 for n,P in sorted(G.items(),key=lambda kv:len(kv[1])*(max(len(y)for _,y in kv[1])+1)*(1<<kv[0])):
  if time.perf_counter()>=deadline:
   reports[n]=dict(rows=len(P),columns=max(len(y)for _,y in P)+1,completed=0,wire=0,nodes=0,exact_optimal=False,per_column=[]);continue
  X,Y=zip(*P);m=max(map(len,Y))+1;C=[];R=[];cache={}
  required=forced_columns(X,Y,m)if use_forced else ((),)*m
  for j in range(m):
   if time.perf_counter()>=deadline:break
   z=tuple(y[j]if j<len(y)else None for y in Y)
   if z in cache:
    a,r=cache[z];r=dict(r,nodes=0,pruned=0,reused=True)
   else:
    a,r=fit_column(X,z,deadline,required[j]);cache[z]=a,r
   if a is None:break
   C.append(a);R.append(r)
  if len(C)==m:models[n]=tuple(C)
  reports[n]=dict(rows=len(P),columns=m,completed=len(C),wire=sum(z['wire']for z in R),nodes=sum(z['nodes']for z in R),exact_optimal=all(z['status']=='optimal'for z in R)and len(R)==m,per_column=R)
 def decode(x):
  if len(x)not in models:return None
  out=[]
  for M in models[len(x)]:
   t,ok=predict(M,x)
   if not ok:return None
   if t is None:return tuple(out)
   out.append(t)
  return None
 return models,reports,decode

def selftest():
 from itertools import product,combinations
 import random
 rnd=random.Random(0);checks=0
 # Independent all-subsets reference for generated finite incomplete support.
 for n in range(1,7):
  X=list(product(('a','b'),repeat=n))
  for _ in range(15):
   A=[x for x in X if rnd.randrange(2)]
   if not A:A=X[:1]
   s=rnd.sample(range(n),rnd.randrange(n+1))
   Y=[str(sum(x[i]=='b'for i in s))for x in A]
   M,r=fit_column(A,Y);q=[]
   for k in range(n+1):
    for S in combinations(range(n),k):
     b,w,T=examine(A,Y,S)
     if T is not None:q.append((b,encode(S,T),S))
   B=min(q);assert (len(encode(*M)),encode(*M),M[0])==B;checks+=1
 # Full raw variable length sequences, source order hidden and nonlocal.
 def target(x):return (x[2],x[0],x[2])+(('extra',)if x[1]=='b'else())
 X=list(product(('a','b'),repeat=3))
 train=[(x,target(x))for x in X if x!=('b','b','b')]
 M,R,d=fit_pairs(train,30)
 assert all(d(x)==y for x,y in train)
 return dict(exhaustive=checks,actual_wire=R[3]['wire'],unseen=d(('b','b','b'))==target(('b','b','b')),support=[z[0]for z in M[3]],nodes=R[3]['nodes'])
if __name__=='__main__':
 import json;print(json.dumps(selftest()))

def wire_model(M):
 # Deduplicate equal complete paid operator tables across all source-length
 # groups; each group stores only ordered operator IDs.
 pool=[];idx={};G=[]
 for n,C in sorted(M.items()):
  z=[]
  for op in C:
   b=encode(*op)
   if b not in idx:idx[b]=len(pool);pool.append(b)
   z.append(idx[b])
  G.append((n,tuple(z)))
 return b'FSL1'+uv(len(pool))+b''.join(uv(len(b))+b for b in pool)+uv(len(G))+b''.join(uv(n)+uv(len(z))+b''.join(map(uv,z))for n,z in G)
def decode_model(M,x):
 if len(x)not in M:return None
 y=[]
 for op in M[len(x)]:
  t,ok=predict(op,x)
  if not ok:return None
  if t is None:return tuple(y)
  y.append(t)
 return None
def read_op(data):
 from affine_address_template import readuv,readstr
 m,i=readuv(data,0);S=[]
 for _ in range(m):j,i=readuv(data,i);S.append(j)
 n,i=readuv(data,i);T={}
 for _ in range(n):
  k=[]
  for _ in range(m):t,i=readstr(data,i);k.append(t)
  tag=data[i];i+=1
  if tag==0:v=None
  elif tag==1:v,i=readstr(data,i)
  elif tag==2:
   n,i=readuv(data,i);L=[]
   for _ in range(n):z,i=readstr(data,i);L.append(z)
   v=tuple(L)
  else:raise ValueError('value tag')
  T[tuple(k)]=v
 if i!=len(data):raise ValueError('trailing op data')
 return tuple(S),T
def read_model(data):
 from affine_address_template import readuv
 if data[:4]!=b'FSL1':raise ValueError('magic')
 m,i=readuv(data,4);P=[]
 for _ in range(m):
  n,i=readuv(data,i);P.append(read_op(data[i:i+n]));i+=n
 g,i=readuv(data,i);M={}
 for _ in range(g):
  n,i=readuv(data,i);m,i=readuv(data,i);Z=[]
  for _ in range(m):j,i=readuv(data,i);Z.append(P[j])
  M[n]=tuple(Z)
 if i!=len(data):raise ValueError('trailing model data')
 return M
