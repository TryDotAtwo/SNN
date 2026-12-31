"""Evaluator-only all-length structural conformance of frozen native FST.
No corpus, training, model edits, supplied oracle inside the model, or test labels.
Exact Fraction probabilities and integer counts. Native orientation mode, not
full raw LM greedy or MAP. Canonical nonnegative integer decimal operands.
"""
from collections import defaultdict,deque
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import json,time,sys,itertools
from learned_native_fst import Native,ABC,AI,N,PP,PAD,EOS

I=tuple(range(10));L=tuple(range(1,10));Z=(None,)
# phase0 no output yet,1 one zero,2 last output digit nonzero,
# phase3 at least two output digits with last 0,4 already emitted EOS.
START=(0,0,0)
ABI=[('plus','learned_native_fst.bin','71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f',7),
     ('minus','learned_native_fst2.bin','01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4',15)]

class Compiler:
 def __init__(self,model,op,mode):
  self.model=model;self.op=op;self.mode=mode
  assert model.orientation&7==7 and not model.orientation&16
  assert op=='plus' and not model.orientation&8 or op=='minus'
 @lru_cache(None)
 def law(self,s,a,b):
  x=PAD if a is None else 48+a;y=PAD if b is None else 48+b
  d,p=self.model.cell(s,AI[x]*N+AI[y])
  if self.mode:
   k=max(range(N),key=lambda i:(p[i],-i))
   p=tuple(F(i==k) for i in range(N))
  return d,p
 def oracle(self,c,a,b):
  a=0 if a is None else a;b=0 if b is None else b
  v=a+b+c if self.op=='plus' else a-b-c
  return (v%10,(v//10 if self.op=='plus' else int(v<0)))
 @lru_cache(None)
 def step(self,state,a,b):
  c,s,k=state;d,carry=self.oracle(c,a,b)
  if k==4:return (((carry,-1,4),F(1)),) if d==0 else ()
  u,p=self.law(s,a,b)
  out=[];j=2 if d else (1 if k==0 else 3)
  if p[d]:out.append(((carry,u,j),p[d]))
  # Terminate instead of emitting first omitted zero. A later nonzero
  # rejects the speculative termination; no duplicate accepting paths.
  if d==0 and k in (1,2) and p[AI[EOS]]:
   out.append(((carry,-1,4),p[AI[EOS]]))
  return tuple(out)
 @lru_cache(None)
 def finish(self,state):
  c,s,k=state
  if self.op=='minus' and c:return F(0) # negative reference excluded
  if self.op=='plus' and c:
   if k==4:return F(0)
   u,p=self.law(s,None,None);_,q=self.law(u,None,None)
   return p[c]*q[AI[EOS]]
  if k==4:return F(1)
  if k in (1,2):return self.law(s,None,None)[1][AI[EOS]]
  return F(0)
 @lru_cache(None)
 def column(self,state,as_,bs_):
  out=defaultdict(F)
  for a in as_:
   for b in bs_:
    for v,w in self.step(state,a,b):out[v]+=w
  return tuple(sorted((v,w) for v,w in out.items() if w))
 def advance(self,u,as_,bs_):
  v=defaultdict(F)
  for st,z in u.items():
   for dst,w in self.column(st,as_,bs_):v[dst]+=z*w
  return dict(v)
 def columns(self,n,m):
  assert n>=1 and m>=1
  if self.op=='minus' and n<m:return None
  if n==m:
   return [(I,I)]*(n-1)+[(I,I) if n==1 else (L,L)]
  if n>m:
   return [(I,I)]*(m-1)+[(I,I if m==1 else L)]+[(I,Z)]*(n-m-1)+[(L,Z)]
  return [(I,I)]*(n-1)+[(I if n==1 else L,I)]+[(Z,I)]*(m-n-1)+[(Z,L)]
 def count(self,n,m):
  K=10 if n==1 else 9*10**(n-1);J=10 if m==1 else 9*10**(m-1)
  if self.op=='minus' and n<m:return 0
  return K*(K+1)//2 if self.op=='minus' and n==m else K*J
 def total(self,n,m):
  cc=self.columns(n,m)
  if cc is None:return F(0)
  u={START:F(1)}
  for a,b in cc:u=self.advance(u,a,b)
  return sum((w*self.finish(st) for st,w in u.items()),F(0))
 def exact_pair(self,x,y):
  a=tuple(map(int,str(x)[::-1]));b=tuple(map(int,str(y)[::-1]))
  if self.op=='minus' and x<y:return F(0)
  u={START:F(1)}
  for t in range(max(len(a),len(b))):
   u=self.advance(u,(a[t] if t<len(a) else None,),(b[t] if t<len(b) else None,))
  return sum((w*self.finish(st) for st,w in u.items()),F(0))
 def leak(self):
  # Exact finite interior (both unconstrained digits) closure.
  U={START};todo=deque([START])
  while todo:
   s=todo.popleft()
   for v,w in self.column(s,I,I):
    if v not in U:U.add(v);todo.append(v)
  # kappa_r=max row sum of (C/100)^r on this reachable state set.
  cur={s:F(1) for s in U};rows=[]
  for r in range(1,len(U)+1):
   cur={s:sum((w*cur[v] for v,w in self.column(s,I,I)),F(0))/100 for s in U}
   k=max(cur.values());rows.append(k)
   if k<1:return dict(states=len(U),r=r,kappa=str(k),kappa_float=float(k),upper='kappa^floor((min(n,m)-1)/r); factor <=2 for same-width subtraction')
  return dict(states=len(U),r=None,kappa='1',note='no strict row-survival contraction proved by this test')
 def export(self):
  # Exact column-count matrices for all cases. Build closure on any allowed
  # post-padded columns, an overapproximating finite state set; input-language
  # masks in columns() determine legal pairs and widths.
  kinds={'both':(I,I),'both_MSD':(L,L),'b_MSD':(I,L),'a_MSD':(L,I),
         'a_tail':(I,Z),'a_tail_MSD':(L,Z),'b_tail':(Z,I),'b_tail_MSD':(Z,L)}
  U={START};todo=deque([START])
  while todo:
   s=todo.popleft()
   for a,b in kinds.values():
    for v,w in self.column(s,a,b):
     if v not in U:U.add(v);todo.append(v)
  U=sorted(U);ix={s:i for i,s in enumerate(U)}
  return dict(states=U,initial=ix[START],finish=[str(self.finish(s)) for s in U],
      sparse_matrices={key:[[ix[s],ix[v],str(w)] for s in U for v,w in self.column(s,a,b)] for key,(a,b) in kinds.items()})

def go():
 t=time.perf_counter();out={}
 # Fixed finite boundary fixtures only, no corpus or RNG: one-digit domains
 # exhaustive; plus representative literal width/zero/carry/borrow controls.
 for op,path,h,o in ABI:
  wire=Path(path).read_bytes();assert sha256(wire).hexdigest()==h
  P=Native.load(wire);assert P.orientation==o;assert P.op==(b'+' if op=='plus' else b'-')
  C=Compiler(P,op,True);R=Compiler(P,op,False);fixtures=[]
  for x in range(10):
   for y in range(10):
    if op=='plus' or x>=y:fixtures.append((x,y))
  fixtures += [(x,y) for x,y in [(10,0),(10,9),(11,9),(99,1),(100,99),(1000,999),(999,999),(101,101),(109,200),(0,100),(1,999),(12345,901),(777,77)] if op=='plus' or x>=y]
  bad=None
  for x,y in fixtures:
   a,b=str(x).encode(),str(y).encode();z=str(x+y if op=='plus' else x-y).encode()
   q=P.likelihood(a,b,z);m=P.greedy(a,b);hit=int(m==z)
   assert R.exact_pair(x,y)==q,(op,x,y,q,R.exact_pair(x,y))
   assert C.exact_pair(x,y)==hit,(op,x,y,m,z)
   if not hit and bad is None:bad=dict(a=x,b=y,reference=z.decode(),mode=None if m is None else m.decode())
  assert C.total(1,1)==sum(C.exact_pair(x,y) for x,y in fixtures if x<10 and y<10)
  assert R.total(1,1)==sum(R.exact_pair(x,y) for x,y in fixtures if x<10 and y<10)
  # For display, exact equal-width prefix n=1..8 and two imbalance profiles.
  # The recurrence and matrices cover ALL widths; this is not sampled data.
  rows=[]
  for n,m in [(i,i) for i in range(1,9)]+[(2,1),(4,1),(8,1),(4,2),(8,4)]+([(1,2),(2,4),(4,8)] if op=='plus' else []):
   den=C.count(n,m);a=C.total(n,m);q=R.total(n,m);assert a.denominator==1 and 0<=a<=den and 0<=q<=den
   rows.append(dict(n=n,m=m,admissible_pairs=den,mode_correct=int(a),mode_fraction=float(a/den),
                    stochastic_success_sum=str(q),stochastic_mean=float(q/den)))
  out[op]=dict(wire_sha=h,bytes=len(wire),orientation=o,fixture_comparisons=len(fixtures),shortest_total_digit_witness=bad,
     rows=rows,mode_leak=C.leak(),stochastic_leak=R.leak(),mode_matrices=C.export(),stochastic_matrices=R.export())
 print(json.dumps(dict(scope='evaluator-only mathematical canonical integer domain, no corpus or training; equal counting not a world prior; native oriented cell-mode, not raw LM greedy',seconds=time.perf_counter()-t,operations=out),sort_keys=True))
if __name__=='__main__':go()
