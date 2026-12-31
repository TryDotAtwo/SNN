"""Exact prefix-only compilation of learned hard positional selectors.

Where information is insufficient, return UNRESOLVED, not a fabricated answer.
The full-input original evaluator remains the semantic fallback.
"""
from collections import deque
from latent_hard_selector import spelling,position
UNRESOLVED=object()

class Index:
 def __init__(self,atoms):
  # Counts follow the actually admitted selector ranks, never a hand-set cap.
  self.depth={};self.first_depth={};self.dyn=0;self.dyn_first=0
  self.recent={};self.first={};self.i=0
  for a in atoms:
   if a[0]==0:continue
   s=a[2]
   if s[0]==2:
    _,w,m,r=s
    if m in (0,3):self.depth[w]=max(self.depth.get(w,0),r+1)
    if m==2:self.first_depth[w]=max(self.first_depth.get(w,0),r+1)
   elif s[0]==3:
    _,m,r=s
    if m in (0,3):self.dyn=max(self.dyn,r+1)
    if m==2:self.dyn_first=max(self.dyn_first,r+1)
 def push(self,w):
  d=max(self.dyn,self.depth.get(w,0));f=max(self.dyn_first,self.first_depth.get(w,0))
  if d:self.recent.setdefault(w,deque(maxlen=d)).append(self.i)
  if f:
   L=self.first.setdefault(w,[])
   if len(L)<f:L.append(self.i)
  self.i+=1
 def query(self,s,w=None,terminal=False):
  i=self.i;k=s[0]
  if k<=1:
   j=i+s[1]if k==0 else s[1]
   if j<0:return None
   if j<i or(j==i and not terminal):return j
   return None if terminal else UNRESOLVED
  if k==2:_,u,m,r=s
  else:
   _,m,r=s
   if terminal:return None
   u=w
  L=self.recent.get(u,())
  if m==0:return L[-r-1]if r<len(L)else None
  if m==1:return None if terminal else UNRESOLVED
  if m==2:
   F=self.first.get(u,())
   if r<len(F):return F[r]
   if not terminal and u==w and len(F)==r:return i
   return None if terminal else UNRESOLVED
  if m==3:
   # The prefix candidate at rank r stays there against any possible
   # subsequent position iff its distance is <= 1 (ties prefer earlier);
   # at EOF the prefix is the whole source.
   C=list(reversed(L))
   if not terminal and u==w:C.insert(0,i)
   if r>=len(C):return None if terminal else UNRESOLVED
   j=C[r]
   return j if terminal or i-j<=1 else UNRESOLVED
  raise ValueError(m)
 def emit(self,atoms,grid,w=None,terminal=False):
  out=[]
  for a in atoms:
   if a[0]==0:out.append(a[1]);continue
   _,f,s=a;j=self.query(s,w,terminal)
   if j is UNRESOLVED:return UNRESOLVED
   if j is None:return None
   k,b=grid[f];out.append(spelling(f,k*j+b))
  return tuple(out)
 def retained(self):
  return sum(map(len,self.recent.values()))+sum(map(len,self.first.values()))

def transduce_stream(model,x):
 I,E,F,grid=model
 # F also contributes its required ranks.
 idx=Index(a for T in [*(T for e in E for _,T in e.values()),*(T for T in F if T is not None)]for a in T)
 q=0;y=list(I);peak=0
 for w in x:
  if w not in E[q]:return None,peak
  q,T=E[q][w];z=idx.emit(T,grid,w)
  if z is None or z is UNRESOLVED:return z,peak
  y.extend(z);idx.push(w);peak=max(peak,idx.retained())
 if F[q] is None:return None,peak
 z=idx.emit(F[q],grid,terminal=True)
 return (z if z is None or z is UNRESOLVED else tuple(y+list(z))),peak

def decode_adaptive(model,x):
 from selector_onward_transducer import decode
 # Fallback requires a replayable full source; pure streaming uses the separate API.
 if iter(x) is x:x=tuple(x)
 y,peak=transduce_stream(model,x)
 if y is UNRESOLVED:return decode(*model,x),'full_input_fallback',peak
 return y,'prefix_index',peak

def control():
 import itertools,time
 from selector_onward_transducer import fit,decode,wire,read
 def target(x):
  y=[];s=0
  for i,w in enumerate(x):
   if w=='b':s^=1
   elif w=='q':
    if s:y.extend(('role1','p'+str(i),'extra'))
    else:y.extend(('role0','p'+str(max(j for j in range(i)if x[j]=='a'))))
  return tuple(y)
 P=[(x,target(x))for n in range(4)for z in itertools.product(('a','b','q'),repeat=n)for x in [('a',)+z]]
 G,r=fit(iter(P),30,True);assert wire(*read(wire(*G)))==wire(*G)
 X=tuple('a'+'bqaaqbq'*1000)
 start=time.perf_counter();y,mode,peak=decode_adaptive(G,X);ts=time.perf_counter()-start
 start=time.perf_counter();z=decode(*G,X);tf=time.perf_counter()-start
 assert y==z==target(X)
 # Exhaustive small-source prefix semantics: every resolved query is exact.
 selectors=[(k,j)for k in (0,1)for j in (range(-4,5)if k==0 else range(5))]
 selectors += [(2,w,m,r)for w in 'ab'for m in range(4)for r in range(3)]
 selectors += [(3,m,r)for m in range(4)for r in range(3)]
 atoms=[(1,('p',''),s)for s in selectors]
 checked=unknown=0
 for n in range(7):
  for x in itertools.product('ab',repeat=n):
   idx=Index(atoms)
   for i in range(n+1):
    for s in selectors:
     q=idx.query(s,x[i]if i<n else None,i==n)
     if q is UNRESOLVED:unknown+=1;continue
     assert q==position(s,x,i),(x,i,s,q,position(s,x,i));checked+=1
    if i<n:idx.push(x[i])
 return dict(source_length=len(X),output_length=len(y),model_wire=r['wire'],mode=mode,peak_retained_positions=peak,prefix_seconds=ts,full_seconds=tf,exact_checked=checked,unresolved=unknown)
if __name__=='__main__':
 import json;print(json.dumps(control()))
