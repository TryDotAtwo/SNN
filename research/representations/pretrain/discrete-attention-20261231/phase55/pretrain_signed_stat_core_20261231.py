"""Exact finite-sample prefix-tree confidence and gauge-free structural
likelihood relaxations. Independent reset docs with declared truncation
horizon (STOP observed only before it); no independence of tree nodes."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from dataclasses import dataclass
from itertools import product
from math import prod,gcd
from functools import lru_cache
Z=F(0);O=F(1)
class Refuse(Exception):pass
def rising(x,n):return prod((x+j for j in range(n)),start=O)
def sat(C):
 n=sum(C)
 return prod((F(c,n)**c for c in C if c),start=O)
def power(p,C):
 return prod((x**n for x,n in zip(p,C)if n),start=O)
class PrefixStats:
 """counts row for every observed alive history shorter than horizon;
 outcomes alphabet then STOP. Missing history is empirical count0, NOT
 proved impossible. Tree-flow consistency for complete reset/truncated
 doc observations."""
 def __init__(self,A,H,counts):
  self.A=tuple(A);self.H=H;self.ids={a:i for i,a in enumerate(A)};self.m=len(A)+1
  if not A or len(self.ids)!=len(A)or type(H)!=int or H<1:raise ValueError("prefix ABI")
  self.C={tuple(h):tuple(C)for h,C in counts.items()}
  if any(len(h)>=H or any(a not in self.ids for a in h)or len(C)!=self.m or any(type(c)!=int or c<0 for c in C)for h,C in self.C.items()):raise ValueError("counts")
  self.C={h:C for h,C in self.C.items()if sum(C)}
  self.N=sum(self.C.get((),()))
  if not self.N:raise ValueError("positive sample")
  for h,C in self.C.items():
   if h and (h[:-1]not in self.C or self.C[h[:-1]][self.ids[h[-1]]]!=sum(C)):raise ValueError("prefix parent flow")
   if len(h)+1<H:
    for a,i in self.ids.items():
     if C[i]!=sum(self.C.get(h+(a,),())):raise ValueError("prefix child flow")
  self.hist=tuple(sorted(self.C,key=lambda h:(len(h),h)));self.log=Counter()
  self.saturated=prod((sat(self.C[h])for h in self.hist),start=O)
  # Independent KT row priors, integrated JOINT ordered projected
  # observation law; no independent-count assumption across histories.
  self.Q=prod((prod((rising(F(1,2),n)for n in C),start=O)/rising(F(self.m,2),sum(C))for C in self.C.values()),start=O)
  self.visits=sum(map(sum,self.C.values()))
  if not 0<self.Q<=self.saturated<=1:raise AssertionError("KT/saturation")
 @classmethod
 def observed(cls,A,H,docs):
  ids={a:i for i,a in enumerate(A)};m=len(A)+1;C=defaultdict(lambda:[0]*m)
  for doc,stop in docs:
   h=()
   if len(doc)>H or len(doc)<H and not stop:raise ValueError("declared horizon")
   for a in doc:
    C[h][ids[a]]+=1;h+=(a,)
   if len(h)<H:C[h][-1]+=1
  return cls(A,H,C)
 def confidence(self,delta):
  delta=F(delta)
  if not 0<delta<1:raise ValueError("confidence")
  return delta*self.Q
 def model(self,oracle):
  # oracle(w) = exact nonterminal raw prefix survival mass. STOP
  # implicit residual. Only actual observed row/child mass required.
  f=lru_cache(None)(lambda h:F(oracle(h)));z=O
  if f(())!=1:raise ValueError("prefix root")
  for h,C in self.C.items():
   p=f(h);child=tuple(f(h+(a,))for a in self.A);stop=p-sum(child,Z)
   if not 0<=p<=1 or stop<0 or any(x<0 for x in child):raise ValueError("proper prefix")
   if not p:return Z,f.cache_info().misses
   q=tuple(x/p for x in child+(stop,));z*=power(q,C)
  return z,f.cache_info().misses
 def conditional_interval(self,h,mask,delta,bisections):
  """Exact outward bracket of projection of JOINT LR confidence
  region onto conditional mass of a subset of one history row.
  Bound precision only caller work budget, not a denominator promise."""
  C=self.C[h];I=set(mask);n=sum(C);k=sum(C[i]for i in I)
  if not I:return Z,Z
  if I==set(range(self.m)):return O,O
  M=self.saturated/sat(C)*sat(tuple(C[i]for i in I))*sat(tuple(C[i]for i in range(self.m)if i not in I))
  t=self.confidence(delta)/M
  return binomial_box(n,k,t,bisections)
 def count(self,h):
  h=tuple(h)
  if len(h)>self.H:raise ValueError("unobserved depth")
  if len(h)<self.H:return sum(self.C.get(h,()))
  return self.C.get(h[:-1],(0,)*self.m)[self.ids[h[-1]]]
 def conditional_prefix(self,h,s,delta,bisections):
  # Joint likelihood projection onto f(h+s)/f(h) where history observed.
  h=tuple(h);s=tuple(s);n=self.count(h);k=self.count(h+s)
  if not n:raise ValueError("unobserved conditioning history")
  if not s:return O,O
  M=self.saturated/sat((k,n-k))
  return binomial_box(n,k,self.confidence(delta)/M,bisections)
 def prefix_interval(self,h,delta,bisections):
  """Exact projection interval of full prefix-tree confidence on
  survival f(h), via disjoint observable buckets along path and rest."""
  if not h:return (O,O)
  if len(h)>self.H or any(a not in self.ids for a in h):raise ValueError("prefix")
  # Tree entropy MLE inside event h and complement: grouping full
  # projected leaves is exact, compute their saturated factor without
  # enumerating unobserved leaves. Leaf empirical count multiset.
  n=self.N;C=[]
  for u,R in self.C.items():
   if R[-1]:C.append((u,R[-1],len(u)>=len(h)and u[:len(h)]==h))
   if len(u)+1==self.H:
    for a,i in self.ids.items():
     if R[i]:
      w=u+(a,);C.append((w,R[i],w[:len(h)]==h))
  k=sum(c for w,c,b in C if b)
  M=sat(tuple(c for w,c,b in C if b))*sat(tuple(c for w,c,b in C if not b))
  assert sat(tuple(c for w,c,b in C))==self.saturated
  return binomial_box(n,k,self.confidence(delta)/M,bisections)

def binomial_box(n,k,t,B):
 if not 0<=k<=n or type(n)!=int or n<1 or B<0:raise ValueError("binomial")
 t=F(t);p=F(k,n)
 def f(x):return x**k*(1-x)**(n-k)
 if t<=0:return Z,O
 if f(p)<t:raise ValueError("infeasible confidence")
 if not k:a=Z
 else:
  a=Z;b=p
  for _ in range(B):
   u=(a+b)/2
   if f(u)<t:a=u
   else:b=u
 if k==n:d=O
 else:
  c=p;d=O
  for _ in range(B):
   u=(c+d)/2
   if f(u)<t:d=u
   else:c=u
 return a,d

class UF:
 def __init__(self,n):self.P=list(range(n))
 def get(self,x):
  while self.P[x]!=x:self.P[x]=self.P[self.P[x]];x=self.P[x]
  return x
 def union(self,a,b):
  a=self.get(a);b=self.get(b)
  if a==b:return False
  self.P[max(a,b)]=min(a,b);return True

def history_classes(S,op,reset=(),equal=()):
 """Gauge-free state identities induced by shared deterministic update
 IDs, reset IDs and explicit equality hypotheses on observed histories.
 Includes any forced congruence on actual observed descendants. Unknown
 symbols can have distinct placeholder IDs; no inequality inferred."""
 R=set(reset);op=dict(op)
 if set(op)!=set(S.A):raise ValueError("operation map")
 I={h:i for i,h in enumerate(S.hist)};U=UF(len(I));keys={}
 for h,i in I.items():
  b=("initial",);x=()
  for a in h:
   j=op[a]
   if j in R:b=("reset",j);x=()
   else:x+=(j,)
  key=b,x
  if key in keys:U.union(i,keys[key])
  else:keys[key]=i
 for a,b in equal:
  if a in I and b in I:U.union(I[a],I[b])
 # Congruence closure over observed child transitions with same actual
 # operation IDs. Does not require positive unobserved child claims.
 changed=True;passes=0;checks=0
 while changed:
  changed=False;D={};passes+=1
  for h,i in I.items():
   if not h:continue
   k=U.get(I[h[:-1]]),op[h[-1]];checks+=1
   if k in D:changed|=U.union(i,D[k])
   else:D[k]=i
 G=defaultdict(list)
 for h,i in I.items():G[U.get(i)].append(h)
 return tuple(tuple(x)for x in G.values()),dict(congruence_passes=passes,congruence_edges=checks,history_groups=len(G))
def pooled_rows(S,G):
 return tuple(tuple(sum(S.C[h][j]for h in g)for j in range(S.m))for g in G)
def tied_upper(S,G,const=()):
 """Exact maximum over all proper prefix transition rows satisfying
 history equality and common constant-symbol probabilities. This
 RELAXES numeric signed/isometric model, so is an upper bound for it.
 Constant-mass tags optional; never assumed for generic affine update."""
 C=pooled_rows(S,G);I=set(const);J=tuple(j for j in range(S.m)if j not in I);K=tuple(sorted(I))
 if any(not 0<=i<S.m for i in I):raise ValueError("symbol index")
 if not I:return prod((sat(c)for c in C),start=O)
 M=tuple(sum(c[j]for c in C)for j in K)+(sum(c[j]for c in C for j in J),)
 return sat(M)*prod((sat(tuple(c[j]for j in J))for c in C),start=O)
def tie_rows(S,G,const=()):
 # Actual rational MLE witness within relaxation, includes zero counts.
 C=pooled_rows(S,G);I=set(const);J=tuple(j for j in range(S.m)if j not in I);N=sum(map(sum,C));M={i:F(sum(c[i]for c in C),N)for i in I};z=1-sum(M.values(),Z);O0=[]
 for C0 in C:
  n=sum(C0[j]for j in J);P=dict(M)
  if J:
   for j in J:P[j]=z*(F(C0[j],n)if n else F(1,len(J)))
  O0.append(tuple(P[j]for j in range(S.m)))
 return tuple(O0)
def max_code_bytes(U,inc):
 """Infinite precision/code search truncated only by actual incumbent
 paid full score and likelihood bound <=U. Return max allowed bytes
 for non-strict improvement (including equal tie)."""
 U,inc=F(U),F(inc)
 if inc<=0:raise ValueError("positive incumbent")
 if U<inc:return -1
 q=U/inc;a=q.numerator.bit_length()-q.denominator.bit_length()
 while F(2)**a>q:a-=1
 return a//8

class TiedDual:
 """Arbitrary equality sharing among conditional probability cells.
 Each row normalization retained. Weighted AM-GM exact rational upper
 with a dual row weighting lambda; no floating optimization trust."""
 def __init__(self,C,E):
  C=tuple(tuple(c)for c in C);E=tuple(tuple(e)for e in E)
  if len(C)!=len(E)or not C or any(len(c)!=len(e)or any(type(n)!=int or n<0 for n in c)for c,e in zip(C,E)):raise ValueError("rows")
  J=tuple(sorted(set(x for e in E for x in e)));I={j:i for i,j in enumerate(J)};self.A=tuple(tuple(e.count(j)for j in J)for e in E)
  self.c=tuple(sum(n for c,e in zip(C,E)for j0,n in zip(e,c)if j0==j)for j in J);self.N=sum(self.c);self.rows=tuple(map(sum,C));self.max0=prod((sat(c)for c in C),start=O)
  if not self.N:raise ValueError("positive visits")
 def s(self,w):
  if len(w)!=len(self.A)or any(x<0 for x in w)or sum(w,Z)!=1:raise ValueError("simplex dual")
  return tuple(sum((w[i]*row[j]for i,row in enumerate(self.A)),Z)for j in range(len(self.c)))
 def upper(self,w):
  s=self.s(w)
  if any(n and not x for n,x in zip(self.c,s)):return None
  u=prod((F(n,self.N)/x)**n for n,x in zip(self.c,s)if n)
  return min(u,self.max0)
 def optimize(self,steps,bisections):
  # Exact derivative along rational FW directions; finite resource
  # budget chosen caller. Any retained dual upper certified.
  w=tuple(F(1,len(self.A))for _ in self.A);best=self.upper(w);log=Counter()
  for _ in range(steps):
   s=self.s(w);g=tuple(sum((F(n)*a/x for a,n,x in zip(row,self.c,s)if n),Z)for row in self.A);j=max(range(len(g)),key=lambda i:(g[i],-i))
   if g[j]<=self.N:return w,best,dict(log,dual_optimum=True)
   def derivative(t):
    d=Z
    for a,n,x in zip(self.A[j],self.c,s):
     if n:
      p=(1-t)*x+t*a
      if not p:return None
      d+=n*(a-x)/p
    return d
   r=derivative(O)
   if r is not None and r>=0:l=h=O
   else:
    l=Z;h=O
    for i in range(bisections):
     t=(l+h)/2;z=derivative(t);log["derivative_calls"]+=1
     if z is not None and z>=0:l=t
     else:h=t
   found=None
   for t in (l,h):
    q=tuple((1-t)*a+t*int(i==j)for i,a in enumerate(w));u=self.upper(q)
    if u is not None and (found is None or u<found[0]):found=u,q
   if found is None or found[0]>=best:break
   best,w=found;log["accepts"]+=1
  return w,best,dict(log,dual_optimum=False)
