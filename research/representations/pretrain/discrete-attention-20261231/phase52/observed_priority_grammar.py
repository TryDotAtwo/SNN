"""Raw paired compositional grammar with learned rule order and literal fallback.

Candidates derive solely from actually observed proper contiguous child pairs.
Every source tiling is data-derived, no arity cap. Tied output template uses
exact counterexample-guided product cursor solver. Ordered rules chosen by
whole paid checkpoint saving with exact TRAIN replay; no global grammar claim.
"""
from collections import defaultdict
from functools import lru_cache
from affine_address_template import uv,encstr
from observed_macro_template import learn,apply,wire as outwire
import time

HOLE=(1,)
def lit(a):return (0,a)
def seq(x):return uv(len(x))+b''.join(map(uv,x))
def patternwire(P):return uv(len(P))+b''.join(b'\1'if a[0]else b'\0'+uv(a[1])for a in P)
def rulewire(rule):p,t=rule;return patternwire(p)+outwire(t,uv)
def entry(x,y):return seq(x)+seq(y)
def checkpoint(V,L,R):
 return b'OPG1'+uv(len(V))+b''.join(map(encstr,V))+uv(len(L))+b''.join(entry(x,y)for x,y in sorted(L.items()))+uv(len(R))+b''.join(rulewire(r)for r in R)
def tokenize(pairs):
 A=sorted({t for x,y in pairs for t in x+y});D={t:i for i,t in enumerate(A)};P={}
 for x,y in pairs:
  a=tuple(D[t]for t in x);b=tuple(D[t]for t in y)
  if a in P and P[a]!=b:raise ValueError('nonfunction')
  P[a]=b
 return A,P
def decompositions(x,P):
 n=len(x);S=[]
 for i in range(n):S.append([(j,x[i:j])for j in range(i+1,n+1)if (i,j)!=(0,n)and x[i:j]in P])
 def go(i,p,C):
  if i==n:
   if C:yield p,C
   return
  yield from go(i+1,p+(lit(x[i]),),C)
  for j,c in S[i]:yield from go(j,p+(HOLE,),C+(c,))
 yield from go(0,(),())
def groups(P,deadline):
 G=defaultdict(list);n=0
 for x,y in P.items():
  if time.perf_counter()>=deadline:return G,n,False
  for p,C in decompositions(x,P):
   G[p].append((x,tuple(P[c]for c in C),y));n+=1
 return dict(G),n,True
def matches(x,P):
 N=len(x);tail=[0]*(len(P)+1)
 for i in range(len(P)-1,-1,-1):tail[i]=tail[i+1]+1
 def go(i,j,C):
  if i==len(P):
   if j==N:yield C
   return
  if j>=N:return
  a=P[i]
  if a[0]==0:
   if x[j]==a[1]:yield from go(i+1,j+1,C)
  else:
   for k in range(j+1,N-tail[i+1]+1):
    if k-j>=N:continue
    yield from go(i+1,k,C+(x[j:k],))
 yield from go(0,0,())
class Model:
 def __init__(self,V,L,R):
  self.V=tuple(V);self.L=dict(L);self.R=tuple(R);self.memo={}
 def decode(self,x):
  if x not in self.memo:self.memo[x]=self._decode(x)
  return self.memo[x]
 def _decode(self,x):
  if x in self.L:return self.L[x]
  for p,t in self.R:
   Y=set()
   for C in matches(x,p):
    z=tuple(self.decode(c)for c in C)
    if any(v is None for v in z):continue
    Y.add(apply(t,z))
    if len(Y)>1:break
   if len(Y)==1:return next(iter(Y))
  return None

def stabilize(V,L,R,P,deadline):
 L=dict(L);n=0
 while True:
  if time.perf_counter()>=deadline:return None,n
  M=Model(V,L,R);bad=[]
  for x,y in P.items():
   if M.decode(x)!=y:bad.append(x)
  if not bad:return L,n
  for x in bad:L[x]=P[x]
  n+=len(bad)

def fit(pairs,seconds):
 start=time.perf_counter();end=start+seconds;V,P=tokenize(pairs);L=dict(P);R=[]
 G,n,complete=groups(P,end);initial=len(checkpoint(V,L,R));cost=initial;rounds=[];tested=attempts=0
 if not complete:return Model(V,L,R),dict(initial=initial,wire=cost,complete=False,tilings=n)
 while time.perf_counter()<end:
  candidates=[]
  for p,rows in G.items():
   H=[(x,C,y)for x,C,y in rows if x in L]
   if not H:continue
   X=set(x for x,C,y in H);bound=sum(len(entry(x,P[x]))for x in X)+len(uv(len(L))) # conservative whole count header saving
   if bound<=len(patternwire(p))+1:continue
   candidates.append((bound,p,H,X))
  candidates.sort(key=lambda z:(-z[0],z[1]));best=None
  for bound,p,H,X in candidates:
   if time.perf_counter()>=end:complete=False;break
   if best is not None and bound<=best[0]:break
   t,r=learn(((C,y)for x,C,y in H),max(0,end-time.perf_counter()),uv);tested+=1
   if t is None:
    if r['status']=='unresolved':complete=False;break
    continue
   rule=p,t
   if rule in R:continue
   # Remove only directly evidenced residual parent rows; any semantic
   # ambiguity or new wrong parse restores explicit exact raw fallback.
   T=R+[rule];J={x:y for x,y in L.items()if x not in X};K,restored=stabilize(V,J,T,P,end);attempts+=1
   if K is None:complete=False;break
   w=len(checkpoint(V,K,T));gain=cost-w
   if gain>0 and (best is None or gain>best[0]):best=gain,rule,K,w,r,restored
  if best is None:break
  gain,rule,L,cost,r,restored=best;R.append(rule)
  rounds.append(dict(gain=gain,wire=cost,remaining=len(L),source_pattern=[V[a[1]]if a[0]==0 else '*'for a in rule[0]],template=[V[a[1]]if a[0]==0 else {'child':a[1]}for a in rule[1]],template_rows=r['rows'],active_rows=r['active_rows'],restored=restored))
  if not complete:break
 M=Model(V,L,R);assert all(M.decode(x)==y for x,y in P.items())
 return M,dict(initial=initial,wire=cost,rules=len(R),remaining=len(L),tilings=n,source_groups=len(G),groups_solved=tested,actual_replays=attempts,rounds=rounds,complete_local=complete and time.perf_counter()<end,seconds=time.perf_counter()-start)
def control():
 from itertools import product
 # No supplied syntax roles; operations from already observed subexpressions.
 def tar(x):
  if 'j' in x:
   i=x.index('j');return tar(x[i+1:])+tar(x[:i])
  if x[-1]=='r':return tar(x[:-1])*2
  return (x[0].upper(),)
 X=[(a,)+('r',)*n for a in 'abc'for n in range(3)]
 Q=X+[a+('j',)+b for a in X for b in X]
 P=[(x,tar(x))for x in Q];M,r=fit(P,30);I={t:i for i,t in enumerate(M.V)}
 x=tuple('arrjbr');assert M.decode(tuple(I[t]for t in x))==tuple(I[t]for t in tar(x))
 r['known_composition']=True
 return r
if __name__=='__main__':
 import json;print(json.dumps(control()))

def read(b):
 """Read the complete OPG1 checkpoint; reject malformed/noncanonical bytes."""
 if not b.startswith(b'OPG1'):raise ValueError('magic')
 i=4
 def take(n):
  nonlocal i
  if n<0 or i+n>len(b):raise ValueError('truncated')
  q=b[i:i+n];i+=n;return q
 def u():
  v=0;s=0
  while True:
   q=take(1)[0];v|=(q&127)<<s
   if q<128:return v
   s+=7
 def seq1():return tuple(u()for _ in range(u()))
 V=tuple(take(u()).decode('utf8')for _ in range(u()))
 L={}
 for _ in range(u()):
  x=seq1();y=seq1()
  if x in L:raise ValueError('duplicate')
  L[x]=y
 R=[]
 for _ in range(u()):
  P=[]
  for _ in range(u()):
   q=take(1)[0]
   if q==0:P.append((0,u()))
   elif q==1:P.append(HOLE)
   else:raise ValueError('pattern')
  T=[];K=P.count(HOLE)
  for _ in range(u()):
   q=take(1)[0];a=u()
   if q not in (0,1) or a>=(len(V)if q==0 else K):raise ValueError('atom')
   T.append((q,a))
  if any(a[0]==0 and a[1]>=len(V)for a in P):raise ValueError('token')
  R.append((tuple(P),tuple(T)))
 if i!=len(b) or len(set(V))!=len(V) or any(t>=len(V)for x,y in L.items()for t in x+y):raise ValueError('invalid wire')
 M=Model(V,L,R)
 if checkpoint(V,L,R)!=b:raise ValueError('noncanonical')
 return M
