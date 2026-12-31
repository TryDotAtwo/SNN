"""Generic equality-equivariant ordered grammar with learned slice operations.
Source-only constructed controls before any external benchmark body.
"""
from nominal_slice import Orbit,mobile_candidates,shortest_slices,execute,template_wire,seq,uv,dicwire,readuv,template_read
from synchronous_macro import match,V,seq as sourcewire,tok
from dataclasses import dataclass
from collections import defaultdict
import time,json
@dataclass(frozen=True)
class SliceRule:
 src:tuple
 out:tuple
 encoding:str
 def wire(self):
  q=template_wire(self.out,self.encoding)
  return sourcewire(self.src)+uv(len(q))+q

class NominalGrammar:
 def __init__(self,orbit,lits,rules,copy):
  self.O=orbit;self.L=dict(lits);self.R=tuple(rules);self.copy=copy;self.cache={}
  for r in rules:
   ids=[i for k,i in r.src if k];assert ids==list(range(len(ids)))and ids and len(r.src)>1
   assert all(a[0]==0 or a[1]<len(ids)for a in r.out)
 def decode(self,x,local=False):
  a,N,T=self.O.input(x,local);y=self.canonical(a)
  return None if y is None else self.O.expand(y,N)
 def canonical(self,x):
  if x in self.cache:return self.cache[x]
  if x in self.L:y=self.L[x]
  elif self.copy and x and all(t>=self.O.base for t in x):y=x
  else:
   y=None;bound=set(t for t in x if t>=self.O.base)
   for R in self.R:
    # A root-scoped literal reference must be structurally bound in this input.
    if any(a[0]==0 and a[1]>=self.O.base and a[1] not in bound for a in R.out):continue
    for C in match(R.src,x):
     if any(len(c)>=len(x)for c in C):continue
     v=[self.decode(c,True)for c in C]
     if any(z is None for z in v):continue
     y=execute(R.out,v);break
    if y is not None:break
  self.cache[x]=y;return y

def wire(v,O,L,R,copy):
 return b'NGP1'+dicwire(v,L,O,copy)[4:]+uv(len(R))+b''.join(r.wire()for r in R)
def read(data):
 assert data[:4]==b'NGP1';i=4
 def u():
  nonlocal i
  z,i=readuv(data,i);return z
 def s():return tuple(u()for _ in range(u()))
 v=[]
 for _ in range(u()):
  n=u();v.append(data[i:i+n].decode());i+=n
 assert len(set(v))==len(v)
 orbit,copy=data[i:i+2];i+=2;assert orbit==1 and copy in (0,1)
 mode=data[i];i+=1
 if mode==0:
  n=(len(v)+7)//8;M={t for t in range(len(v))if data[i+t//8]>>(t%8)&1};i+=n
 else:
  assert mode==1;M=set(s())
 O=Orbit(len(v),M);L={}
 for _ in range(u()):
  x,y=s(),s();assert x not in L;L[x]=y
 R=[]
 for _ in range(u()):
  P=tuple((q&1,q>>1)for q in s());n=u();T,E=template_read(data[i:i+n]);i+=n
  R.append(SliceRule(P,T,E))
 assert i==len(data);G=NominalGrammar(O,L,R,bool(copy))
 assert wire(v,O,L,R,bool(copy))==data
 return v,G
def best_decomp(x,T,O,copy):
 # Proposal menu: minimum source wire among all teacher/copy supported
 # shrinking decompositions. Exact path DP by (pos,arity,atomcount).
 # It is a search proposal, not global grammar optimality.
 n=len(x);sp=[[]for _ in x]
 for i in range(n):
  for j in range(i+1,n+1):
   if i==0 and j==n:continue
   y=O.lookup(x[i:j],T,True,copy)
   if y is not None:sp[i].append((j,y))
 D=[{}for _ in range(n+1)];D[0][0,0]=(0,(),())
 for i in range(n):
  for (k,m),(b,P,C)in D[i].items():
   opts=[(i+1,(0,x[i]),None)]+[(j,(1,k),y)for j,y in sp[i]]
   for j,a,y in opts:
    h=k+int(y is not None);g=m+1
    r=(b+len(V(a[1]*2+a[0])),P+(a,),C+(()if y is None else (y,)))
    q=D[j].get((h,g))
    if q is None or r[:2]<q[:2]:D[j][h,g]=r
 cand=[(len(V(m))+b,P,C)for (k,m),(b,P,C)in D[n].items()if k and m>=2]
 return None if not cand else min(cand,key=lambda t:(t[0],t[1]))[1:]

def fit(v,pairs,seconds=30,encoding='gamma',copy=True):
 st=time.perf_counter();end=st+seconds;O=Orbit(len(v),mobile_candidates(pairs));T=O.dictionary(pairs)
 if T is None:return None,dict(status='conflicting_nominal_orbit')
 # Copy primitive is an explicit paid flag, exact direct leaves remove only if same output.
 L=dict(T);R=[]
 if copy:
  L={x:y for x,y in L.items()if not (x and all(t>=O.base for t in x)and y==x)}
 base=len(dicwire(v,{x:y for x,y in pairs}));initial=len(wire(v,O,L,R,copy));now=initial
 groups=defaultdict(dict);visited=0
 for x,y in sorted(T.items(),key=lambda z:(len(z[0]),z[0])):
  if time.perf_counter()>=end:break
  visited+=1;a=best_decomp(x,T,O,copy)
  if a is not None:P,C=a;groups[P][x]=C
 rounds=[];trials=0;unresolved=0
 while time.perf_counter()<end:
  rank=[]
  for P,D in groups.items():
   X=tuple(x for x in D if x in L)
   if not X:continue
   # Cost of proposed removal only, not a global lower bound.
   potential=sum(len(seq(x))+len(seq(L[x]))for x in X)+len(uv(len(L)))-len(uv(len(L)-len(X)))
   if potential>len(sourcewire(P))+4:rank.append((-potential,P,X))
  rank.sort();advanced=False
  for neg,P,X in rank:
   if time.perf_counter()>=end:break
   q=shortest_slices([(T[x],groups[P][x])for x in X],deadline=end,encoding=encoding)
   if q['status']=='unresolved':unresolved+=1;continue
   if q['template'] is None:continue
   r=SliceRule(P,q['template'],encoding)
   if r in R or len(r.wire())>=-neg:continue
   LL=dict(L)
   for x in X:LL.pop(x)
   candidates=[]
   for i in range(len(R)+1):
    RR=R[:i]+[r]+R[i:];G=NominalGrammar(O,LL,RR,copy)
    A=dict(LL)
    for x in X:
     if G.canonical(x)!=T[x]:A[x]=T[x]
    n=len(wire(v,O,A,RR,copy));trials+=1
    if n>=now:continue
    G=NominalGrammar(O,A,RR,copy)
    if all(G.canonical(x)==y for x,y in T.items()):candidates.append((n,i,A,RR))
   if not candidates:continue
   now,_,L,R=min(candidates,key=lambda t:t[:2]);rounds.append(dict(wire=now,literals=len(L),rules=len(R),arity=sum(k for k,i in P),atom_count=len(r.out)));advanced=True;break
  if not advanced:break
 G=NominalGrammar(O,L,R,copy)
 assert all(G.canonical(x)==y for x,y in T.items())
 assert all(G.decode(x)==y for x,y in pairs)
 vv,G=read(wire(v,O,L,R,copy));assert vv==v and all(G.decode(x)==y for x,y in pairs)
 return G,dict(status='fit_exact',literal_wire=base,orbit_wire=initial,wire=now,raw_pairs=len(pairs),orbit_pairs=len(T),mobile=len(O.mobile),literals=len(L),rules=len(R),copies=copy,encoding=encoding,source_rows_visited=visited,source_groups=len(groups),source_menu_complete=visited==len(T),proposals='one minimum source-wire teacher-or-copy decomposition per parent',trials=trials,unresolved=unresolved,rounds=rounds,seconds=time.perf_counter()-st)

def selftest():
 # Opaque operators, raw atom names repeated only through equality;
 # content symbols unparsed, no operator semantics supplied to learner.
 corpus=[]
 # Learn two nested operators from arbitrary content strings, every
 # selected mobile symbol has observed output support.
 for a,b,c,d in [('a','b','c','d'),('d','c','b','a'),('b','d','a','c')]:
  for C in [(a,b),(a,b,c),(a,b,c,d)]:
   corpus.append((('op0',*C),tuple(reversed(C))))
   corpus.append((('op1',*C),C+C))
   corpus.append((('op1','op0',*C),tuple(reversed(C))*2))
 v,T,I=tok(corpus);pairs=list(T.items())
 G,z=fit(v,pairs,30)
 assert G is not None and z['wire']<z['literal_wire']
 test=('op1','op0','d','a','c','b','d')
 y=tuple(I[t]for t in ('d','b','c','a','d','d','b','c','a','d'))
 result=G.decode(tuple(I[t]for t in test))==y
 print(json.dumps(dict(**z,constructed_unseen=result)))
if __name__=='__main__':selftest()
