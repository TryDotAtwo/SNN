"""Frozen paired edit-transfer predictor from raw TRAIN only.

Every reference is one observed-token replacement away. Tied greedy all-use
rewrite candidates are learned separately in each direction, over all observed
star contexts (at least two by definition of observed reuse). Only a unanimous
answer across every modeled reference/rule is emitted. Unsupported routes do
not count as evidence; no prediction beyond learned route support.
"""
from collections import defaultdict
from all_use_rewrite_learner import apply,intersect,rule_code
from affine_address_template import uv,encstr,readuv,readstr
import time,zlib,json

def index(P):
 G=defaultdict(dict)
 for x,y in P.items():
  for i,w in enumerate(x):G[len(x),i,x[:i]+x[i+1:]][w]=(x,y)
 return dict(G)
def learn(pairs):
 start=time.perf_counter();P={}
 for x,y in pairs:
  x,y=tuple(x),tuple(y)
  if x in P and P[x]!=y:raise ValueError('nonfunction')
  P[x]=y
 G=index(P);R=defaultdict(list)
 for D in G.values():
  if len(D)<2:continue
  a=min(D);_,y=D[a]
  for b,(_,z)in D.items():
   if a==b:continue
   R[a,b].append((y,z));R[b,a].append((z,y))
 H={}
 rejected=unknown=single=0
 for k,V in sorted(R.items()):
  if len(V)<2:single+=1;continue
  S=intersect(V)
  if S:H[k]=S
  elif S is None:unknown+=1
  else:rejected+=1
 return (P,H,G),dict(rows=len(P),source_contexts=len(G),learned_directed=len(H),rejected=rejected,unknown=unknown,single_context=single,menu_atoms=sum(map(len,H.values())),seconds=time.perf_counter()-start)
def routes(G,x):
 for i,b in enumerate(x):
  for a,(r,y)in G.get((len(x),i,x[:i]+x[i+1:]),{}).items():
   if a!=b:yield(i,a,b,r,y)
def predict(model,x):
 P,H,G=model;x=tuple(x)
 if x in P:return dict(status='train_overlap',pred=P[x],copy=P[x],literal=P[x],literal_consensus=P[x])
 R=list(routes(G,x))
 if not R:return dict(status='no_reference',pred=None,copy=None,literal=None,literal_consensus=None)
 _,a,b,r,y=min(R,key=lambda q:(q[3],q[0]))
 c=y;lit=apply(y,(a,),(b,))
 L={apply(z,(a,),(b,))for _,a,b,_,z in R}
 Z=set();n=0;M=[]
 for i,a,b,r,y in R:
  S=H.get((a,b))
  if S is None:continue
  n+=1;M.append((i,a,b,r,y))
  for u,v in S:
   Z.add(apply(y,u,v))
   if len(Z)>1:break
  if len(Z)>1:break
 # Baseline on same modeled routes; compute only if an emitted answer.
 C2=L2=None
 if len(Z)==1:
  _,a,b,r,y=min(M,key=lambda q:(q[3],q[0]));C2=y;L2=apply(y,(a,),(b,))
 return dict(status='covered'if len(Z)==1 else'disagreement'if Z else'no_rule',pred=next(iter(Z))if len(Z)==1 else None,copy=c,literal=lit,literal_consensus=next(iter(L))if len(L)==1 else None,same_route_copy=C2,same_route_literal=L2)
def seq(x):return uv(len(x))+b''.join(map(encstr,x))
def wire(model,include_rules=True):
 P,H,G=model
 b=bytearray(b'CRL1')+uv(len(P))
 for x,y in sorted(P.items()):b+=seq(x)+seq(y)
 b+=uv(len(H)if include_rules else 0)
 if include_rules:
  for (a,z),S in sorted(H.items()):
   b+=encstr(a)+encstr(z)+uv(len(S))
   for u,v in sorted(S):b+=seq(u)+seq(v)
 return bytes(b)
def read(data):
 if data[:4]!=b'CRL1':raise ValueError('magic')
 def rs(i):
  n,i=readuv(data,i);A=[]
  for _ in range(n):w,i=readstr(data,i);A.append(w)
  return tuple(A),i
 n,i=readuv(data,4);P={}
 for _ in range(n):x,i=rs(i);y,i=rs(i);P[x]=y
 n,i=readuv(data,i);H={}
 for _ in range(n):
  a,i=readstr(data,i);b,i=readstr(data,i);m,i=readuv(data,i);S=set()
  for _ in range(m):u,i=rs(i);v,i=rs(i);S.add((u,v))
  H[a,b]=frozenset(S)
 if i!=len(data):raise ValueError('trailing bytes')
 return P,H,index(P)
def evaluate(model,pairs):
 from collections import Counter
 S=Counter();matches=Counter();covered=Counter();on=Counter();start=time.perf_counter()
 names=('pred','copy','literal','literal_consensus')
 for x,y in pairs:
  x,y=tuple(x),tuple(y);r=predict(model,x);S[r['status']]+=1
  if r['status']=='train_overlap':continue
  for k in names:
   if r[k] is not None:covered[k]+=1;matches[k]+=r[k]==y
  if r['pred'] is not None:
   for k in ('pred','copy','literal','literal_consensus','same_route_copy','same_route_literal'):on[k]+=r.get(k)==y
 return dict(status=S,covered=covered,exact=matches,on_model_covered=on,seconds=time.perf_counter()-start)
def control():
 def target(x):
  L,w,R=x;z={'a':('r','s'),'b':('t',)}[w]
  return (L,)+z+(R,)+z
 P=[((L,w,R),target((L,w,R)))for L,R in [('p','q'),('j','k')]for w in ('a','b')]
 # a-only context not part of contrast learning.
 x=('new','a','other');P.append((x,target(x)))
 M,r=learn(P);b=wire(M);N=read(b);assert wire(N)==b
 xx=('new','b','other');assert predict(N,xx)['pred']==target(xx)
 return dict(train=r,test=evaluate(N,[(xx,target(xx))]),wire=len(b))
if __name__=='__main__':print(json.dumps(control()))
