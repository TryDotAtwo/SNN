"""Exact actual-wire MDL DP for frozen phase bit context predictor.
Static KT likelihood (not prequential KT) + physical checkpoint cost.
Certified exact rational score comparator with log interval shortcut."""
from ctw_core import *
from math import comb
from time import perf_counter

def uv(n):
 if type(n)!=int or n<0:raise ValueError("uint")
 a=bytearray()
 while n>=128:a.append((n&127)|128);n>>=7
 a.append(n);return bytes(a)
def ul(n):return max(1,(n.bit_length()+6)//7)
def vi(s,i):
 p=i;v=0;k=0
 while i<len(s):
  a=s[i];i+=1;v|=(a&127)<<k
  if a<128:
   if uv(v)!=s[p:i]:raise ValueError("noncanonical varint")
   return v,i
  k+=7
 raise ValueError("truncated")
def edgecost(L):return ul(L)+(L-1+7)//8
def reduce_counts(c):
 from math import gcd
 a,b=2*c[0]+1,2*c[1]+1;g=gcd(a,b)
 return ( (a//g-1)//2,(b//g-1)//2 )
def nodecost(c):return 1+ul(c[0])+ul(c[1])
def termcost(c):return ul(c[0])+ul(c[1])
def ln_bracket(x,m):
 z=(x-1)/(x+1);a=sum((2*z**(2*i+1)/(2*i+1)for i in range(m)),Z);e=2*z**(2*m+1)/((2*m+1)*(1-z*z));return a,a+e
@lru_cache(None)
def log2int(n,b):
 e=n.bit_length()-1
 if n==(1<<e):return e<<b,e<<b
 x=F(n,1<<e);q=1<<b;m=1
 while True:
  a,c=ln_bracket(x,m);l,h=ln_bracket(F(2),m);u=F(e)+a/h;v=F(e)+c/l
  if (v-u)*q<=1:
   a=u*q;c=v*q
   return a.numerator//a.denominator,-((-c.numerator)//c.denominator)
  m+=1

@dataclass(frozen=True)
class Score:
 lo:int
 hi:int
 byte:int
 terms:tuple=()
 children:tuple=() # persistent expression DAG, no full bag copy per node
class Scorer:
 def __init__(self,N,price_bits=8):
  self.price=F(price_bits)
  if self.price<0:raise ValueError("code price")
  # Per observed bit ≤4 tick width from two integer log brackets.
  # Choose least power-of-2 grid making total uncertainty <1 code bit;
  # ambiguous comparison exact product fallback.
  self.b=max(1,(4*N).bit_length());self.Q=1<<self.b;self.log=Counter();self.zero=Score(0,0,0)
 def local(self,C,P,B=0):
  d=2*(P[0]+P[1]+1);a,b=log2int(d,self.b);n=0;m=0;T=[]
  for c,p in zip(C,P):
   if not c:continue
   x=2*p+1;l,h=log2int(x,self.b);n+=c*(a-h);m+=c*(b-l);T.extend(((x,c),(d,-c)))
  return Score(max(0,n),m,B,tuple(T))
 def combine(self,S,B=0):return Score(sum(x.lo for x in S),sum(x.hi for x in S),B+sum(x.byte for x in S),(),tuple(S))
 def bound(self,S):
  a=(self.price.numerator*S.byte*self.Q if self.price.denominator==1 else self.price*S.byte*self.Q);return S.lo+a,S.hi+a
 def compare(self,A,B):
  self.log["score_comparisons"]+=1
  a,b=self.bound(A);x,y=self.bound(B)
  if b<x:return 1
  if y<a:return -1
  # Exact power bag only for ambiguous candidates, including tied
  # static laws with different representation. Cancel shared factors.
  self.log["exact_fallback"]+=1;D=Counter();S=[(A,1),(B,-1)];D[2]+=self.price.numerator*(B.byte-A.byte)
  while S:
   u,v=S.pop()
   for n,e in u.terms:D[n]+=v*e*self.price.denominator;self.log["fallback_terms"]+=1
   for w in u.children:S.append((w,v))
  P=prod((n**e for n,e in D.items()if e>0),start=1);Q=prod((n**(-e)for n,e in D.items()if e<0),start=1)
  if P!=Q:return 1 if P>Q else -1
  return (B.byte>A.byte)-(B.byte<A.byte) # equal paid, smaller code
 def best(self,A):
  z=A[0]
  for q in A[1:]:
   if self.compare(q[0],z[0])>0:z=q
  return z
 def probability(self,S):
  D=Counter();Q=[S]
  while Q:
   x=Q.pop()
   for n,e in x.terms:D[n]+=e
   Q.extend(x.children)
  return F(prod((n**e for n,e in D.items()if e>0),start=1),prod((n**(-e)for n,e in D.items()if e<0),start=1))
@dataclass(frozen=True)
class Choice:
 score:Score
 idx:int
 terminal:bool=False
 children:tuple=() # (branch,child,edge length,optional packed label,choice)
 @property
 def leaf(self):return not self.terminal and not self.children

def view(A):
 # For rolling full trie compress actual unary chains too; SA is
 # already compressed. Only actual terminal/branch nodes remain; root
 # always explicit. For rolling labels packed once, not raw pointers.
 C={};Q=list(A.roots);order=[]
 while Q:
  j=Q.pop();order.append(j);R=[]
  for b in (0,1):
   k=A.child(j,b)
   if k<0:continue
   if A.tape is None:
    x=b;L=1
    while not sum(A.term(k)):
     U=tuple((i,A.child(k,i))for i in (0,1)if A.child(k,i)>=0)
     if len(U)!=1:break
     i,k=U[0];x|=i<<L;L+=1
   else:x=None;L=A.edge_length(j,k)
   R.append((b,k,L,x));Q.append(k)
  C[j]=tuple(R)
 return C,order

def fit_arena_full(A,*,allow_off=True):
 start=perf_counter();C,order=view(A);N=sum(sum(A.counts(j))for j in A.roots);S=Scorer(N);R={};L=Counter();leafs={}
 for j in reversed(order):
  c=A.counts(j);base=nodecost(c);leaf=Choice(S.local(c,c,base),j);leafs[j]=leaf
  # Each child can be unselected (fallback local), selected leaf
  # (shorten label to one bit exact law), or selected split (full
  # actual Patricia edge). Terminal can independently override.
  Q=[]
  t=A.term(j);v=S.local(t,c)
  Q.append(((v,None),)+(((S.local(t,t,termcost(t)),True),)if sum(t)else()))
  for b,k,n,x in C[j]:
   cc=A.counts(k);v=S.local(cc,c);l=leafs[k]
   D=[(v,None),(S.combine((l.score,),edgecost(1)),(b,k,1,b,l))]
   if R[k] is not None:
    r=R[k];D.append((S.combine((r.score,),edgecost(n)),(b,k,n,x,r)))
   Q.append(tuple(D))
  # All components independent; require at least one selected,
  # otherwise leaf. At most 2*3*3 choices; exact price.
  opts=[]
  for X in product(*Q):
   if not any(y is not None for s,y in X):continue
   z=S.combine(tuple(s for s,y in X),base);f=Choice(z,j,X[0][1]is True,tuple(y for s,y in X[1:]if y is not None));opts.append((z,f));L["split_combinations"]+=1
  R[j]=S.best(opts)[1]if opts else None
 roots=[]
 for j in A.roots:
  l=leafs[j];r=R[j];roots.append(l if r is None or S.compare(l.score,r.score)>=0 else r)
 sc=S.combine(tuple(x.score for x in roots),4);off=S.local((N,0),(0,0)) # uniform 1/2 per bit, zero code
 if allow_off and S.compare(off,sc)>=0:
  wire=b"";score=off
 else:wire=pack(A,tuple(roots));score=sc;assert len(wire)==sc.byte
 L.update(S.log);L.update(raw_bits=N,explicit_nodes=len(order),model_bytes=len(wire),loss_lower_ticks=score.lo,loss_upper_ticks=score.hi,tick_bits=S.b,seconds=perf_counter()-start,ctw_distinct_from_static=True)
 return wire,score,L,S

def pack(A,R,reduced=False):
 out=bytearray(b"CTP1"if reduced else b"CTM1");pr=reduce_counts if reduced else lambda x:x
 # Iterative prefix serialization. Selected labels copied into wire
 # only now, caller's raw tape is not a model dependency.
 Q=[("node",x)for x in reversed(R)]
 while Q:
  t,x=Q.pop()
  if t=="edge":
   b,j,k,L,key,v=x
   if key is None:key,L0=A.label(j,k,b,L);assert L==L0
   out+=uv(L)+(key>>1).to_bytes((L-1+7)//8,"little");Q.append(("node",v));continue
  c=pr(A.counts(x.idx));flags=(4 if x.terminal else 0)|sum(1<<b for b,k,n,y,z in x.children);out.append(flags);out+=uv(c[0])+uv(c[1])
  if x.terminal:
   t=pr(A.term(x.idx));out+=uv(t[0])+uv(t[1])
  for b,k,L,y,z in reversed(x.children):Q.append(("edge",(b,x.idx,k,L,y,z)))
 return bytes(out)

@dataclass(frozen=True)
class ModelNode:
 counts:tuple
 term:object
 children:tuple # tuple branch, packed label, length, child
class Model:
 def __init__(self,wire):
  self.wire=bytes(wire);self.roots=[];self.maxdepth=0
  if not wire:self.roots=tuple(ModelNode((0,0),None,())for _ in range(8));self.index();self.reset();return
  self.reduced=wire[:4]==b"CTP1"
  if wire[:4]not in(b"CTM1",b"CTP1"):raise ValueError("magic")
  # Iterative decode to avoid stack depth coupling with actual selected
  # tree. Each node frame records ordered pending branch flags.
  i=4
  def node(d):
   nonlocal i
   if i>=len(wire):raise ValueError("node")
   f=wire[i];i+=1
   if f>7:raise ValueError("flags")
   a,i=vi(wire,i);b,i=vi(wire,i);t=None
   if f&4:c,i=vi(wire,i);e,i=vi(wire,i);t=(c,e)
   if self.reduced:
    if reduce_counts((a,b))!=(a,b)or t is not None and reduce_counts(t)!=t:raise ValueError("noncanonical odds")
   elif t is not None and not sum(t):raise ValueError("empty terminal")
   self.maxdepth=max(self.maxdepth,d)
   return [(a,b),t,[k for k in (0,1)if f>>k&1],[],d,None]
  for _ in range(8):
   S=[node(0)]
   while S:
    x=S[-1]
    if x[2]:
     k=x[2].pop(0);n,i=vi(wire,i);L=(n-1+7)//8
     if not n or i+L>len(wire):raise ValueError("edge")
     Key=int.from_bytes(wire[i:i+L],"little");i+=L
     if Key>>max(0,n-1):raise ValueError("padding")
     y=node(x[4]+n);y[5]=(k,(Key<<1)|k,n);S.append(y)
    else:
     c,t,_,R,d,E=S.pop();z=ModelNode(c,t,tuple(R));q=list(t or (0,0))
     for b,k,n,v in R:
      if not v.children and v.term is None and n!=1:raise ValueError("noncanonical leaf edge")
      q[0]+=v.counts[0];q[1]+=v.counts[1]
     if not self.reduced and (q[0]>c[0]or q[1]>c[1]):raise ValueError("counts")
     if not S:self.roots.append(z)
     else:S[-1][3].append((*E,z))
  if i!=len(wire):raise ValueError("trailing")
  self.roots=tuple(self.roots);self.index();self.reset()
 def index(self):
  self.ids={};Q=list(reversed(self.roots))
  while Q:
   x=Q.pop();self.ids[id(x)]=len(self.ids)
   for b,k,L,z in reversed(x.children):Q.append(z)
 def reset(self):
  self.h=0;self.n=0;self.phase=0
 def route(self,h,n,p):
  z=self.roots[p];d=0
  while True:
   if n==d:return z,z.term is not None
   b=h>>d&1;v=next((x for x in z.children if x[0]==b),None)
   if v is None:return z,False
   _,key,L,z=v
   if n<d+L or ((h>>d)^key)&((1<<L)-1):return z,False
   d+=L
 def locate(self,h,n,p):
  z,t=self.route(h,n,p);return z.term if t else z.counts
 def context(self):
  z,t=self.route(self.h,self.n,self.phase);return 2*self.ids[id(z)]+int(t),z.term if t else z.counts
 def prob_n_d(self):
  i,c=self.context();return i,2*c[1]+1,2*(sum(c)+1)
 def snapshot(self):return (self.h,self.n,self.phase)
 def restore(self,x):self.h,self.n,self.phase=x
 def predict_bit(self,b=1):return kt_prob(self.locate(self.h,self.n,self.phase),b)
 def observe_bit(self,b):
  if b not in(0,1):raise ValueError("bit")
  self.h=((self.h<<1)|b)&((1<<self.maxdepth)-1);self.n=min(self.maxdepth+1,self.n+1);self.phase=(self.phase+1)%8
 def observe(self,x):
  for b in bits(bytes([x])):self.observe_bit(b)
 def vec(self):
  # Exact frozen 256-byte distribution with no mutation or future
  # observation. Known byte phase must be0.
  if self.phase:raise ValueError("byte phase")
  Q=[(self.h,self.n,0,O)]
  for p in range(8):
   R=[]
   for h,n,x,w in Q:
    c=self.locate(h,n,p)
    for b in (0,1):R.append((((h<<1)|b)&((1<<self.maxdepth)-1),min(self.maxdepth+1,n+1),(x<<1)|b,w*kt_prob(c,b)))
   Q=R
  return tuple(w for h,n,x,w in Q)
 def mask_mass(self,mask):
  if self.phase or type(mask)!=int or mask<0 or mask>>256:raise ValueError("byte mask/phase")
  if not mask:return Z
  Q=[(self.h,self.n,0,mask,O)];v=Z
  while Q:
   h,n,p,x,w=Q.pop();span=1<<(8-p)
   if x==(1<<span)-1:v+=w;continue
   if not x:continue
   c=self.locate(h,n,p);z=span//2;a=x&((1<<z)-1);b=x>>z
   for bit,k in ((0,a),(1,b)):
    if k:Q.append((((h<<1)|bit)&((1<<self.maxdepth)-1),min(self.maxdepth+1,n+1),p+1,k,w*kt_prob(c,bit)))
  return v
 def score(self,docs):
  # Exact static full data law grouped by actual local KT counts.
  C=defaultdict(lambda:[0,0])
  for d in docs:
   self.reset()
   for b in bits(d):
    c=self.locate(self.h,self.n,self.phase);C[c][b]+=1;self.observe_bit(b)
  N=sum(map(sum,C.values()));S=Scorer(N);q=S.combine(tuple(S.local(tuple(v),k)for k,v in C.items()))
  return q,S,dict(distinct_local_rows=len(C),raw_bits=N)

def compressed_children(A,j):
 R=[]
 for b in (0,1):
  k=A.child(j,b)
  if k<0:continue
  if A.tape is None:
   x=b;L=1
   while not sum(A.term(k)):
    U=tuple((i,A.child(k,i))for i in (0,1)if A.child(k,i)>=0)
    if len(U)!=1:break
    i,k=U[0];x|=i<<L;L+=1
  else:x=None;L=A.edge_length(j,k)
  R.append((b,k,L,x))
 return tuple(R)
def fit_arena(A,*,allow_off=True,price_bits=8,reduced=False):
 """Same exact menu optimum as exhaustive DP, independent local
 components and incoming leaf/split edge prices. Safe paid upper
 excludes subtree before its DP, no target-tuned count threshold."""
 start=perf_counter();N=sum(sum(A.counts(j))for j in A.roots);S=Scorer(N,price_bits);price=S.price;P=reduce_counts if reduced else lambda x:x;L=Counter();roots=[];R={}
 for root in A.roots:
  Q=[(root,None)]
  while Q:
   j,stage=Q.pop()
   if stage is None:
    c=A.counts(j);base=nodecost(P(c));leaf=Choice(S.local(c,P(c),base),j);t=A.term(j);C=compressed_children(A,j);L["visited_explicit_nodes"]+=1
    # No fitted model can gain > current subtree's raw NLL. Any
    # split pays at least one actual child-edge/node or terminal fee.
    min_extra=min(tuple(edgecost(1)+nodecost(P(A.counts(k)))for b,k,n,x in C)+((termcost(P(t)),)if sum(t)else())+(1<<60,))
    if not all(c)or leaf.score.hi<=price*min_extra*S.Q:
     R[j]=leaf,None;L["subtree_split_excluded"]+=1;continue
    info=[];ad=[]
    for b,k,n,x in C:
     c0=A.counts(k);u=S.local(c0,P(c))
     # Perfect remaining likelihood upper1 still cannot pay minimum
     # serialized child (shortened edge + root count/flag).
     yes=u.hi>price*(edgecost(1)+nodecost(P(c0)))*S.Q
     info.append((b,k,n,x,u,yes))
     if yes:ad.append(k)
     else:L["child_excluded"]+=1
    Q.append((j,(leaf,t,base,tuple(info))))
    for k in ad:Q.append((k,None))
   else:
    leaf,t,base,C=stage;c=A.counts(j);scores=[];kids=[];terminal=False
    a=S.local(t,P(c));T=(a,None)
    if sum(t):
     b=S.local(t,P(t),termcost(P(t)))
     if S.compare(b,a)>0:T=b,True
    scores.append(T[0]);terminal=T[1]is True
    for b,k,n,x,u,yes in C:
     D0=[(u,None)]
     if yes:
      l,r=R.pop(k);D0.append((S.combine((l.score,),edgecost(1)),(b,k,1,b,l)))
      if r is not None:D0.append((S.combine((r.score,),edgecost(n)),(b,k,n,x,r)))
     q,y=S.best(D0);scores.append(q)
     if y is not None:kids.append(y)
    r=None
    if terminal or kids:
     q=S.combine(tuple(scores),base)
     if S.compare(q,leaf.score)>0:r=Choice(q,j,terminal,tuple(kids));L["active_splits"]+=1
    R[j]=leaf,r
  l,r=R.pop(root);roots.append(l if r is None else r)
 sc=S.combine(tuple(x.score for x in roots),4);off=S.local((N,0),(0,0))
 if allow_off and S.compare(off,sc)>=0:wire=b"";score=off
 else:wire=pack(A,tuple(roots),reduced);score=sc;assert len(wire)==sc.byte
 L.update(S.log);R=dict(L);R.update(raw_bits=N,model_bytes=len(wire),loss_lower_ticks=score.lo,loss_upper_ticks=score.hi,tick_bits=S.b,seconds=perf_counter()-start,ctw_distinct_from_static=True,price_bits_per_byte=str(price),reduced_probability_rows=reduced)
 return wire,score,R,S
