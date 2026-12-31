"""Background-STOP-launched preselected native atom sequence.
Exact occurrence-list complete and prefix likelihood, no tuned gate and no
target-dependent launch. Positive-byte ratio path; direct exact fallback.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from qonly_chart import STOP,valid_row,norm
class Direct:
 def __init__(self,atoms,bg,initial=b''):
  self.atoms=tuple(map(bytes,atoms));assert all(self.atoms)
  self.bg=bg;self.initial=initial
 def step(self,h,state):
  B=valid_row(self.bg(self.initial+h));D=defaultdict(lambda:defaultdict(F));stop=F(0)
  k=len(self.atoms)
  for (j,i),m in state.items():
   if not m:continue
   if j==k:
    assert i==0;stop+=m*B[STOP]
    for x,p in B.items():
     if x!=STOP and p:D[x][(j,0)]+=m*p
   else:
    s=self.atoms[j];nxt=(j+1,0)if i+1==len(s)else(j,i+1)
    if i:D[s[i]][nxt]+=m
    else:
     D[s[0]][nxt]+=m*B[STOP]
     for x,p in B.items():
      if x!=STOP and p:D[x][(j,0)]+=m*p
  assert stop+sum((sum(z.values(),F(0))for z in D.values()),F(0))==sum(state.values(),F(0))
  return stop,D
 def event(self,raw,kind='stop'):
  z={(0,0):F(1)};h=b''
  for x in raw:
   _,D=self.step(h,z);z=D.get(x,{})
   if not z:return F(0)
   h+=bytes([x])
  if kind=='prefix':return sum(z.values(),F(0))
  assert kind=='stop';return self.step(h,z)[0]
 def next(self,raw):
  z={(0,0):F(1)};h=b''
  for x in raw:
   _,D=self.step(h,z);z=D.get(x,{});h+=bytes([x])
   if not z:return None
  stop,D=self.step(h,z);p=sum(z.values(),F(0))
  return {**{x:sum(v.values(),F(0))/p for x,v in D.items()},STOP:stop/p}
class Observer:
 """Shared raw observed prefix factors, reused across all candidate atoms.
 Local weight = B(STOP at launch)/B(actual native emitted bytes).
 """
 def __init__(self,raw,bg,initial=b''):
  self.raw=bytes(raw);self.bg=bg;self.initial=initial;self.rows=[valid_row(bg(initial+self.raw[:i]))for i in range(len(raw)+1)]
  self.b=[r.get(x,F(0))for x,r in zip(raw,self.rows)];self.t=[r[STOP]for r in self.rows];self.positive=all(self.b)
  self.cache={};self.suffix={};self.prefix=F(1)
  for b in self.b:self.prefix*=b
  self.base=self.prefix*self.t[-1]
 def local(self,i,j):
  p=self.t[i]
  for b in self.b[i:j]:p/=b
  return p
 def matches(self,s):
  s=bytes(s);assert s
  if s not in self.cache:
   D=[];p=self.raw.find(s)
   while p>=0:
    e=p+len(s);D.append((p,e,self.local(p,e)));p=self.raw.find(s,p+1)
   self.cache[s]=tuple(D)
  return self.cache[s]
 def partials(self,s):
  s=bytes(s);assert s
  if s not in self.suffix:
   D=[];n=len(self.raw)
   for i in range(max(0,n-len(s)+1),n):
    if s.startswith(self.raw[i:]):D.append((i,n,self.local(i,n)))
   self.suffix[s]=tuple(D)
  return self.suffix[s]
 @staticmethod
 def propagate(prev,matches):
  R=[];c=F(0);j=0
  # sorted endpoint list and start occurrence list, exact cumulative mass.
  for p,e,w in matches:
   while j<len(prev)and prev[j][0]<=p:c+=prev[j][1];j+=1
   x=w*c
   if x:R.append((e,x))
  return R
 def ratio(self,atoms,kind='stop'):
  assert self.positive and kind in('prefix','stop')
  z=[(0,F(1))];prefix=F(0)
  for s in atoms:
   if kind=='prefix':
    # All exactly completed previous atoms, current not launched by end.
    prefix+=sum((w for _,w in z),F(0))
    # Current launched but only a strict prefix is visible.
    prefix+=sum((w for _,w in self.propagate(z,self.partials(s))),F(0))
   z=self.propagate(z,self.matches(s))
   if not z:break
  final=sum((w for _,w in z),F(0))
  return final if kind=='stop'else prefix+final
 def event(self,atoms,kind='stop'):
  if not self.positive:return Direct(atoms,self.bg,self.initial).event(self.raw,kind)
  x=self.base if kind=='stop'else self.prefix
  return x*self.ratio(atoms,kind)
 def upper_ratio(self,atoms):
  # Ignore ordering/nonoverlap, multiply all occurrence weight sums.
  # Also proper whole output probability ≤1.
  assert self.positive
  p=F(1)
  for s in atoms:p*=sum((w for _,_,w in self.matches(s)),F(0))
  return min(p,1/self.base)
def selftest():
 import itertools
 abc=b'ab'
 def B(h):
  w={x:1+((x+(h[-1]if h else 0))%3)for x in abc};w[STOP]=2;return norm(w)
 def B0(h):return {ord('a'):F(3,4),STOP:F(1,4)}
 T=[(),(b'a',),(b'ab',),(b'bab',),(b'a',b'b'),(b'ab',b'ab'),(b'b',b'ab',b'a')]
 C=Counter()
 for bg in(B,B0):
  for n in range(5):
   for raw in (bytes(x)for x in itertools.product(abc,repeat=n)):
    O=Observer(raw,bg,b'Q')
    for a in T:
     D=Direct(a,bg,b'Q');p={}
     for k in('stop','prefix'):
      p[k]=O.event(a,k);assert p[k]==D.event(raw,k);C['exact_event']+=1
     assert p['prefix']==p['stop']+sum(Observer(raw+bytes([x]),bg,b'Q').event(a,'prefix')for x in abc);C['prefix_partition']+=1
     if O.positive:assert O.event(a,'stop')<=O.base*O.upper_ratio(a);C['support_upper']+=1
 return dict(C)
if __name__=='__main__':print(selftest())
