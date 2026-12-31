"""Proof-carrying compositional program from terminating decorated string rewrites.

Each source contraction lhs→rhs decreases shortlex (finite alphabet).
Each target expansion is a total finite transduction from contracted semantics
to expanded semantics, not assumed invertible. All critical overlap joins and
all disjoint swaps must agree as target functions on the declared full alphabet.
"""
from rewrite_transducer import edit,edits,equivalent,all_words
from all_use_rewrite_learner import intersect,apply,rule_code
from affine_address_template import uv,encstr
from collections import defaultdict
import time

def order(x):return len(x),tuple(x)
def match(x,L,i):return x[i:i+len(L)]==L
def step(x,rule,i):
 L,R,u,v=rule
 if not match(x,L,i):raise ValueError('source match')
 return x[:i]+R+x[i+len(L):]
def normal(x,R):
 trace=[];x=tuple(x)
 while True:
  found=False
  for i in range(len(x)):
   for j,rule in enumerate(R):
    if match(x,rule[0],i):
     y=step(x,rule,i);assert order(y)<order(x)
     trace.append(j);x=y;found=True;break
   if found:break
  if not found:return x,tuple(trace)
def expand(y,R,trace):
 for j in reversed(trace):y=apply(y,*R[j][2:])
 return tuple(y)
def tcomp(A,R,trace):return edits(A,[R[j][2:]for j in reversed(trace)])
def peak_words(L,M):
 # All minimal unions of overlapping nonempty source lhs occurrences,
 # including either inclusion and both orientations; no arbitrary examples.
 for off in range(1-len(M),len(L)):
  lo=min(0,off);hi=max(len(L),off+len(M));a=[None]*(hi-lo);ok=True
  for i,w in enumerate(L):a[i-lo]=w
  for j,w in enumerate(M):
   k=off+j-lo
   if a[k]is not None and a[k]!=w:ok=False;break
   a[k]=w
  if ok:yield tuple(a),-lo,off-lo
def certify(A,R):
 R=tuple(R)
 if any(not L or order(r)>=order(L)or not u or any(t not in A for t in u+v) for L,r,u,v in R):return dict(valid=False,reason='termination or target alphabet/pattern')
 D=all_words(tuple(A));checks=0
 for i,ri in enumerate(R):
  for j,rj in enumerate(R):
   # Distinct disjoint occurrences are independent source reductions.
   z=equivalent(tcomp(A,R,(i,j)),tcomp(A,R,(j,i)),D);checks+=1
   if not z['equivalent']:return dict(valid=False,reason='disjoint target noncommutation',rules=(i,j),target_witness=z['witness'])
   for x,a,b in peak_words(ri[0],rj[0]):
    if i==j and a==b:continue
    y=step(x,ri,a);z=step(x,rj,b);ny,py=normal(y,R);nz,pz=normal(z,R)
    if ny!=nz:return dict(valid=False,reason='source critical pair',source=x,normal_left=ny,normal_right=nz)
    P=(i,)+py;Q=(j,)+pz
    w=equivalent(tcomp(A,R,P),tcomp(A,R,Q),D);checks+=1
    if not w['equivalent']:return dict(valid=False,reason='overlap target noncommutation',source=x,paths=(P,Q),target_witness=w['witness'])
 return dict(valid=True,checks=checks)

def source_contraction_menu(pairs):
 # Each raw source context offers all actual contiguous interiors incl empty.
 # The shortlex-least interior is a canonical observed anchor. Star offers
 # only actual contrasts, not all possible source rules.
 G=defaultdict(dict);P={}
 for x,y in pairs:
  x,y=tuple(x),tuple(y)
  if x in P and P[x]!=y:raise ValueError('nonfunction')
  P[x]=y
  for i in range(len(x)+1):
   for j in range(i,len(x)+1):G[x[:i],x[j:]][x[i:j]]=y
 E=defaultdict(list)
 for D in G.values():
  r=min(D,key=order);y=D[r]
  for L,z in D.items():
   if L!=r:E[L,r].append((y,z))
 return P,dict(E)
def seq(x):return uv(len(x))+b''.join(map(encstr,x))
def checkpoint(R,B):
 return b'DRS1'+uv(len(R))+b''.join(seq(L)+seq(r)+seq(u)+seq(v)for L,r,u,v in R)+uv(len(B))+b''.join(seq(x)+seq(y)for x,y in sorted(B.items()))
def program(R,P):
 B={}
 for x,y in P.items():
  n,tr=normal(x,R)
  if n not in P:return None
  B[n]=P[n]
  if expand(B[n],R,tr)!=y:return None
 return B
def decode(model,x):
 R,B=model;n,tr=normal(x,R)
 if n not in B:return None
 return expand(B[n],R,tr)
def fit(pairs,seconds):
 start=time.perf_counter();P,E=source_contraction_menu(pairs);A=tuple(sorted({t for y in P.values()for t in y}))
 candidates=[];generated=True
 for (L,r),V in E.items():
  if time.perf_counter()-start>=seconds:generated=False;break
  S=intersect(V)
  if S:
   for u,v in S:candidates.append((L,r,u,v))
 # Every offered rule from observed raw contrast. Greedy strict whole paid
 # descent, full semantic closure certificate, all TRAIN replay.
 R=();B=P;cost=len(checkpoint(R,B));initial=cost;attempts=0;rounds=[];complete=generated
 while time.perf_counter()-start<seconds:
  best=None
  for q in candidates:
   if time.perf_counter()-start>=seconds:complete=False;break
   if q in R:continue
   T=R+(q,);attempts+=1
   if not certify(A,T)['valid']:continue
   C=program(T,P)
   if C is None:continue
   w=checkpoint(T,C);n=len(w)
   if n>=cost:continue
   v=n,w,T,C
   if best is None or v[:2]<best[:2]:best=v
  if best is None:break
  cost,w,R,B=best;rounds.append(dict(wire=cost,rules=len(R),bases=len(B)))
  if not complete:break
 final_certificate=certify(A,R)
 if time.perf_counter()-start>=seconds:complete=False
 return (R,B),dict(initial=initial,wire=cost,rules=len(R),base=len(B),offered=len(candidates),attempts=attempts,rounds=rounds,complete_local=complete,seconds=time.perf_counter()-start,certificate=final_certificate)
def control():
 from itertools import product
 def target(x):return ('X',)+('A',)*x.count('a')+('Y',)+('B',)*x.count('b')
 X=[x for n in range(4)for x in product(('a','b'),repeat=n)]
 P=[(x,target(x))for x in X];G,r=fit(P,30)
 assert all(decode(G,x)==y for x,y in P)
 z=tuple('abbbaababbaab')
 r['unseen_exact']=decode(G,z)==target(z);r['learned_rules']=G[0]
 # Genuine non-commutation must be rejected on an explicit raw string.
 bad=((('a',),(),('X',),('Y',)),(('b',),(),('Y',),('Z',)))
 c=certify(tuple('XYZ'),bad);assert not c['valid'];r['bad']=c
 # Source-overlap nonconfluence with both shortlex contracts.
 bad=((('a','b'),('a',),('X',),('X',)),(('b','c'),('b',),('X',),('X',)))
 q=certify(tuple('X'),bad);assert not q['valid'];r['source_bad']=q
 return r
if __name__=='__main__':
 import json;print(json.dumps(control()))

def read(data):
 from affine_address_template import readuv,readstr
 if data[:4]!=b'DRS1':raise ValueError('magic')
 def rs(i):
  n,i=readuv(data,i);x=[]
  for _ in range(n):w,i=readstr(data,i);x.append(w)
  return tuple(x),i
 n,i=readuv(data,4);R=[]
 for _ in range(n):
  a,i=rs(i);b,i=rs(i);u,i=rs(i);v,i=rs(i);R.append((a,b,u,v))
 n,i=readuv(data,i);B={}
 for _ in range(n):x,i=rs(i);y,i=rs(i);B[x]=y
 if i!=len(data):raise ValueError('trailing data')
 return tuple(R),B
