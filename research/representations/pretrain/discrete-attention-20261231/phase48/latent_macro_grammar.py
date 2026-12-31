"""Joint source-pattern, latent child output, shared operation and affine rebase.
Finite offered menus; every accepted physical code decrease replays all pairs.
"""
from latent_address_macro import fit as fit_group
from affine_address_template import shift,encstr,uv,zig
from synchronous_macro import match
from collections import defaultdict
import time,json
def srcwire(P):
 return uv(len(P))+b''.join(bytes([k])+(uv(v)if k else encstr(v))for k,v in P)
def outwire(T):
 return uv(len(T))+b''.join(bytes([k])+(uv(v)if k else encstr(v))for k,v in T)
def literal_wire(x,y):
 return uv(len(x))+b''.join(map(encstr,x))+uv(len(y))+b''.join(map(encstr,y))
def wire(L,R,K):
 b=bytearray(b'AGL1');M=tuple(sorted((f,k)for f,k in K.items()if k));b+=uv(len(M))
 for f,k in M:b+=encstr(f[0])+encstr(f[1])+uv(zig(k))
 b+=uv(len(L))+uv(len(R))
 for x,y in sorted(L.items()):b+=literal_wire(x,y)
 for P,T in R:b+=srcwire(P)+outwire(T)
 return bytes(b)
def origins(P,C):
 i=0;O=[]
 for k,v in P:
  if k:assert v==len(O);O.append(i);i+=len(C[v])
  else:i+=1
 return tuple(O)
def patterns(x):
 # All finite nonempty disjoint spans, strict subspans, ordered vars.
 # No source semantic tokens or assumed arity.
 n=len(x)
 def go(i,P,C,O):
  if i==n:
   if C and len(P)>=2:yield tuple(P),tuple(C),tuple(O)
   return
  yield from go(i+1,P+[(0,x[i])],C,O)
  for j in range(i+1,n+1):
   if i==0 and j==n:continue
   yield from go(j,P+[(1,len(C))],C+[x[i:j]],O+[i])
 yield from go(0,[],[],[])
class G:
 def __init__(self,L,R,K):
  self.L=dict(L);self.R=tuple(R);self.K=dict(K);self.cache={}
 def derive(self,x):
  if x in self.cache:return self.cache[x]
  if x in self.L:y=self.L[x]
  else:
   y=None
   for P,T in self.R:
    for C in match(P,x):
     if any(len(c)>=len(x)for c in C):continue
     O=origins(P,C);V=[self.derive(c)for c in C]
     # Every source child must have a derivation; unused fragments may be
     # represented as explicit empty literals when learning.
     if any(z is None for z in V):continue
     y=tuple(q for k,v in T for q in ((v,)if not k else shift(V[v],O[v],tuple(self.K.items()))))
     break
    if y is not None:break
  self.cache[x]=y;return y

def fit(pairs,seconds):
 start=time.perf_counter();deadline=start+seconds;T={}
 for x,y in pairs:
  x,y=tuple(x),tuple(y)
  if x in T and T[x]!=y:raise ValueError('nonfunction')
  T[x]=y
 L=dict(T);R=[];K={};base=len(wire(L,R,K));now=base;groups=defaultdict(dict);complete=True;visited=0
 for x,y in sorted(T.items()):
  if time.perf_counter()>=deadline:complete=False;break
  visited+=1
  for P,C,O in patterns(x):
   groups[P].setdefault(x,(C,O))
   if time.perf_counter()>=deadline:complete=False;break
  if not complete:break
 accepted=[];trials=unresolved=0
 while time.perf_counter()<deadline:
  ranks=[]
  for P,D in groups.items():
   X=tuple(x for x in D if x in L)
   if not X:continue
   pot=sum(len(literal_wire(x,L[x]))for x in X)+len(uv(len(L)))-len(uv(len(L)-len(X)))
   if pot>len(srcwire(P))+1:ranks.append((-pot,P,X))
  ranks.sort();progress=False
  for neg,P,X in ranks:
   if time.perf_counter()>=deadline:break
   D=groups[P];rows=[(T[x],*D[x])for x in X]
   q=fit_group(rows,max(0,deadline-time.perf_counter()))
   if q['status']=='unresolved':unresolved+=1;continue
   if q['template'] is None:continue
   rule=(P,tuple(map(tuple,q['template'])));K1=dict(q['coefficients'])
   if rule in R or any(f in K and K[f]!=v for f,v in K1.items()):continue
   KM=K|K1;LL=dict(L);ok=True
   for x,a,F in q['dictionary']:
    x=tuple(x);z=shift(tuple(F),-a,tuple(KM.items()))
    if x in LL and LL[x]!=z:ok=False;break
    LL[x]=z
   if not ok:continue
   # All source children need legal output even when unused. Empty fallback
   # is paid and only accepted with exact whole-parent replay.
   for x in X:
    for c in D[x][0]:
     if c not in LL:LL[c]=()
   for x in X:LL.pop(x,None)
   options=[]
   for i in range(len(R)+1):
    RR=R[:i]+[rule]+R[i:];H=G(LL,RR,KM);A=dict(LL)
    for x in X:
     if H.derive(x)!=T[x]:A[x]=T[x]
    n=len(wire(A,RR,KM));trials+=1
    if n>=now:continue
    H=G(A,RR,KM)
    if all(H.derive(x)==y for x,y in T.items()):options.append((n,i,A,RR))
   if not options:continue
   now,_,L,R=min(options,key=lambda z:z[:2]);K=KM;accepted.append(dict(wire=now,rules=len(R),literals=len(L),group=len(X),latent_solver_nodes=q['nodes']));progress=True;break
  if not progress:break
 H=G(L,R,K);assert all(H.derive(x)==y for x,y in T.items())
 return H,dict(initial_wire=base,wire=now,rules=len(R),literals=len(L),coefficients=tuple(sorted(K.items())),groups=len(groups),source_rows=visited,source_complete=complete,trials=trials,unresolved=unresolved,accepted=accepted,seconds=time.perf_counter()-start)
def selftest():
 from itertools import product
 keys=[('a',),('b','b'),('c','c','c')]
 F={keys[0]:('longalpha','p0'),keys[1]:('longbeta','p1'),keys[2]:('longgamma','p2')}
 K={( 'p',''):1}
 def target(a,b):return shift(F[b],len(a)+1,tuple(K.items()))+F[a]+shift(F[b],len(a)+1,tuple(K.items()))
 unseen=(keys[2],keys[0]);P=[]
 for a,b in product(keys,repeat=2):
  if (a,b)!=unseen:P.append((a+('opaqueop',)+b,target(a,b)))
 H,q=fit(P,30)
 x=unseen[0]+('opaqueop',)+unseen[1]
 return dict(result=q,learned_rules=H.R,constructed_unseen=H.derive(x)==target(*unseen))
if __name__=='__main__':print(json.dumps(selftest(),default=str))

def read(data):
 from affine_address_template import readuv,readstr,unzig
 assert data[:4]==b'AGL1';i=4
 def u():
  nonlocal i
  q,i=readuv(data,i);return q
 def s():
  nonlocal i
  q,i=readstr(data,i);return q
 def strings():return tuple(s()for _ in range(u()))
 def atoms():
  nonlocal i
  z=[]
  for _ in range(u()):
   k=data[i];i+=1;assert k in (0,1);z.append((k,u()if k else s()))
  return tuple(z)
 K={}
 for _ in range(u()):
  f=(s(),s());k=unzig(u());assert k and f not in K;K[f]=k
 nl,nr=u(),u();L={};R=[]
 for _ in range(nl):
  x,y=strings(),strings();assert x not in L;L[x]=y
 for _ in range(nr):
  P,T=atoms(),atoms();vs=[j for k,j in P if k];assert vs==list(range(len(vs)))and vs and len(P)>1 and all(not k or j<len(vs)for k,j in T);R.append((P,T))
 assert i==len(data)and wire(L,R,K)==data;return G(L,R,K)
