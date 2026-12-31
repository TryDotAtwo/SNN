"""Exact paired-string positional lexicon induction with latent target boundaries.
No supplied leaf translations, numeric role labels or coefficient bound.
"""
from affine_address_template import numeric,shift,encstr,zig,uv
from collections import Counter
from pathlib import Path
import time,json

def encode(D,K):
 # Every observed source symbol must get a paid entry, even empty.
 M=tuple(sorted((f,k)for f,k in K.items()if k))
 b=bytearray(b'ALX1')+uv(len(M))
 for f,k in M:b+=encstr(f[0])+encstr(f[1])+uv(zig(k))
 b+=uv(len(D))
 for w,(a,F)in sorted(D.items()):
  b+=encstr(w)+uv(a)+uv(len(F))+b''.join(map(encstr,F))
 return bytes(b)
def decode(x,D,K):
 if any(w not in D for w in x):return None
 return tuple(t for i,w in enumerate(x)for t in shift(D[w][1],i-D[w][0],tuple(K.items())))

def impose(F,Y,d,K,allow_shift):
 if len(F)!=len(Y):return None
 R=dict(K)
 for a,b in zip(F,Y):
  q=numeric(a);z=numeric(b)
  if q is None:
   if a!=b:return None
   continue
  if z is None or q[0]!=z[0]:return None
  df=z[1]-q[1]
  if not d or not allow_shift:
   if df:return None
   continue
  if df%d:return None
  k=df//d;f=q[0]
  if f in R and R[f]!=k:return None
  R[f]=k
 return R

class Stop(Exception):pass
def fit(pairs,allow_shift=True,deadline=None,node_cap=None):
 # Canonical order of input only; anchors are first occurrence in this
 # order, derived without inspecting target boundaries.
 T={}
 for x,y in pairs:
  x,y=tuple(x),tuple(y)
  if x in T and T[x]!=y:return dict(status='infeasible_nonfunction')
  T[x]=y
 rows=sorted(T.items(),key=lambda q:(len(q[0]),q[0]));anchors={}
 for x,y in rows:
  for i,w in enumerate(x):anchors.setdefault(w,i)
 best=None;nodes=pruned=0;complete=True
 def go(j,i,k,D,K):
  nonlocal best,nodes,pruned
  if deadline is not None and time.perf_counter()>=deadline or node_cap is not None and nodes>=node_cap:raise Stop()
  nodes+=1
  # Actual partial serialized wire is a valid lower: new entries and
  # nonzero coefficient assignments cannot reduce existing bytes.
  b=encode(D,K)
  if best is not None and len(b)>best[0]:pruned+=1;return
  if j==len(rows):
   assert len(D)==len(anchors)
   assert all(decode(x,D,K)==y for x,y in rows)
   z=(len(b),b,dict(D),dict(K))
   if best is None or z[:2]<best[:2]:best=z
   return
  x,y=rows[j]
  if i==len(x):
   if k==len(y):go(j+1,0,0,D,K)
   return
  w=x[i]
  if w in D:
   a,F=D[w];z=y[k:k+len(F)]
   if len(z)!=len(F):return
   K1=impose(F,z,i-a,K,allow_shift)
   if K1 is not None:go(j,i+1,k+len(F),D,K1)
   return
  # First occurrence anchor equals current actual input position.
  assert anchors[w]==i
  remains=Counter(x[i:]);known=sum(n*len(D[u][1])for u,n in remains.items()if u in D)
  cap=(len(y)-k-known)//remains[w]
  for n in range(max(-1,cap)+1):
   F=y[k:k+n];go(j,i+1,k+n,D|{w:(i,F)},K)
 try:go(0,0,0,{},{} )
 except Stop:complete=False
 return dict(status='optimal' if complete and best else 'infeasible' if complete else 'unresolved',wire=None if best is None else best[0],dictionary=None if best is None else best[2],coefficients=None if best is None else tuple(sorted(best[3].items())),nodes=nodes,paid_pruned=pruned,anchors=anchors)
def literal_wire(pairs):
 T=dict(pairs);return b'ADL1'+uv(len(T))+b''.join(uv(len(x))+b''.join(map(encstr,x))+uv(len(y))+b''.join(map(encstr,y))for x,y in sorted(T.items()))
def selftest():
 # Hidden leaf meanings and positional coefficients generated only for
 # control; fitter receives raw whole pairs without output boundaries.
 F={'a':('foo','v0','q10'),'b':('bar','q1','v2'),'c':(), 'd':('opaque','v4')}
 M=((('v',''),1),(('q',''),-2))
 def target(x):return tuple(t for i,w in enumerate(x)for t in shift(F[w],i,M))
 words=[('a','b','c'),('b','c','a'),('c','a','b'),('d','a','c'),('a','d','b'),('b','d','a'),('d','c','b')]
 pairs=[(x,target(x))for x in words]
 t=time.perf_counter();q=fit(pairs,True,time.perf_counter()+120);sec=time.perf_counter()-t
 assert q['status']=='optimal'
 K=dict(q['coefficients']);D=q['dictionary'];assert all(decode(x,D,K)==y for x,y in pairs)
 w=('c','d','b','a','c','a','d','b');transfer=decode(w,D,K)==target(w)
 z=fit(pairs,False,time.perf_counter()+120)
 assert z['status'] in ('optimal','infeasible')
 return dict(result=q,baseline_literal_bytes=len(literal_wire(pairs)),ordinary_no_rebase=z,constructed_unseen=transfer,seconds=sec)
if __name__=='__main__':print(json.dumps(selftest(),default=str))

def read(data):
 from affine_address_template import readuv,readstr,unzig
 assert data[:4]==b'ALX1';i=4
 def u():
  nonlocal i
  q,i=readuv(data,i);return q
 def s():
  nonlocal i
  q,i=readstr(data,i);return q
 K={}
 for _ in range(u()):
  f=(s(),s());k=unzig(u());assert f not in K and k;K[f]=k
 D={}
 for _ in range(u()):
  w=s();a=u();F=tuple(s()for _ in range(u()));assert w not in D;D[w]=(a,F)
 assert i==len(data)and encode(D,K)==data
 return D,K
