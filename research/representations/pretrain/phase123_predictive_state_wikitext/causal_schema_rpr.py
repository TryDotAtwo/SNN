"""Exact causal recognition of learned literal record schemas in raw tapes.
No known query/answer boundaries. Optional native provider; literal fallback.
Offline indexing is a scorer/compiler, not information available to a generator.
"""
from bisect import bisect_left,bisect_right
from dataclasses import dataclass
from collections import defaultdict,Counter
from itertools import product
from fractions import Fraction as F

class Refused(Exception): pass
class Meter:
 def __init__(self,limits=None):
  self.count=Counter();self.limits=dict(limits or {})
 def add(self,k,n=1):
  assert n>=0
  v=self.count[k]+n
  if k in self.limits and v>self.limits[k]:raise Refused((k,v,self.limits[k]))
  self.count[k]=v

def starts(w,p):
 if not p:return range(len(w)+1)
 v=[];i=w.find(p)
 while i>=0:
  v.append(i);i=w.find(p,i+1)
 return v

class Occ:
 """Greedy nonoverlap occurrence chain. Every index/list may contain
 future positions in offline scorer; range queries restrict complete matches."""
 def __init__(self,w,p,meter=None):
  if not p:raise ValueError('nonempty pattern')
  self.p=p;self.width=len(p);self.s=starts(w,p);n=len(self.s);self.n=n
  self.meter=meter if meter is not None else Meter()
  self.meter.add('occurrences',n)
  self.linear=all(b-a>=self.width for a,b in zip(self.s,self.s[1:]))
  if not n:self.J=[];return
  nxt=[bisect_left(self.s,x+self.width,i+1)for i,x in enumerate(self.s)]
  self.J=[nxt];self.meter.add('jump_cells',n)
  while not self.linear and 1<<len(self.J)<n:
   old=self.J[-1];self.meter.add('jump_cells',n)
   self.J.append([old[j]if j<n else n for j in old])
 def range(self,l,r):
  assert 0<=l<=r
  self.meter.add('range_queries')
  z=bisect_left(self.s,l);h=r-self.width
  if z>=self.n or self.s[z]>h:return(0,self.n,self.n)
  if self.linear:
   j=bisect_right(self.s,h)-1;return(j-z+1,z,j)
  i=z;k=1
  for d,J in reversed(list(enumerate(self.J))):
   j=J[i]
   if j<self.n and self.s[j]<=h:i=j;k+=1<<d
  return k,z,i
 def kth(self,i,k):
  assert k>=0
  if self.linear:return min(i+k,self.n)
  while k and i<self.n:
   d=k.bit_length()-1
   if d>=len(self.J):return self.n
   i=self.J[d][i];k-=1<<d
  return i
 def split(self,w,l,r):
  n,i,last=self.range(l,r);v=[]
  for _ in range(n):
   z=self.s[i];v.append(w[l:z]);l=z+self.width;i=self.J[0][i]
  v.append(w[l:r]);return tuple(v)
 def field(self,w,l,r,n,first,i):
  # index i in 0..n: n delimiters make n+1 fields.
  assert 0<=i<=n
  if i:
   j=self.kth(first,i-1);l=self.s[j]+self.width
  if i<n:r=self.s[self.kth(first,i)]
  return w[l:r]

class SchemaIndex:
 def __init__(self,w,schema,meter=None,occ=None):
  self.w=bytes(w);self.M=schema;M=schema;self.meter=meter if meter is not None else Meter()
  self.occ={}if occ is None else occ
  self.H=starts(w,M.h);self.T=starts(w,M.t)
  self.meter.add('frame_occurrences',len(self.H)+len(self.T))
  self.S=self.get(M.s);self.D=self.get(M.d)
  self.bad=[]
  if self.S is not None:
   S=self.S;self.meter.add('bad_cells',S.n);self.bad=[0]*S.n
   if S.n:
    for i in range(S.n-1,-1,-1):
     j=S.J[0][i]
     if j<S.n:self.bad[i]=self.bad[j]+(not self.row_ok(S.s[i]+S.width,S.s[j]))
 def get(self,p):
  if not p:return None
  if p not in self.occ:self.occ[p]=Occ(self.w,p,self.meter)
  return self.occ[p]
 def row_ok(self,l,r):
  return (self.D.range(l,r)[0]if self.D else 0)==self.M.m-1
 def valid(self,a,b):
  w=self.w;M=self.M
  self.meter.add('frame_probes')
  if not(0<=a<b<=len(w))or b-a<len(M.h)+len(M.t)or not w.startswith(M.h,a,b)or not w.endswith(M.t,a,b):return False
  l=a+len(M.h);r=b-len(M.t)
  if not self.S:return self.row_ok(l,r)
  S=self.S;n,i,j=S.range(l,r)
  if not n:return self.row_ok(l,r)
  # middle intervals traversed exactly by greedy nonoverlap successor chain
  return self.row_ok(l,S.s[i])and self.bad[i]==self.bad[j]and self.row_ok(S.s[j]+S.width,r)
 def rows(self,a,b):
  # Caller must already have tested validity.
  M=self.M;w=self.w;l=a+len(M.h);r=b-len(M.t);R=[]
  if self.S:
   n,i,_=self.S.range(l,r)
   for _ in range(n):
    q=self.S.s[i];R.append((l,q));l=q+self.S.width;i=self.S.J[0][i]
  R.append((l,r));self.meter.add('materialized_rows',len(R))
  out=[]
  for l,r in R:
   self.meter.add('materialized_bytes',r-l)
   z=self.D.split(w,l,r)if self.D else(w[l:r],)
   assert len(z)==M.m
   out.append(z)
  return tuple(out)
 def endings(self,b,reverse=False):
  if not(0<b<=len(self.w)):return
  M=self.M
  if M.t and not self.w.endswith(M.t,0,b):return
  k=bisect_right(self.H,b-len(M.h)-len(M.t))
  for i in (range(k-1,-1,-1)if reverse else range(k)):
   a=self.H[i]
   if a<b and self.valid(a,b):yield (a,b)
 def all(self,cut):
  M=self.M
  for j in range(bisect_right(self.T,cut-len(M.t))):
   b=self.T[j]+len(M.t)
   yield from self.endings(b)

class GraphBank:
 """All valid prior intervals, queryable by decreasing or increasing cutoff.
 Lazy rows; caller may decline whole candidate if resource cap exceeded."""
 def __init__(self,I):
  self.I=I;self.j=0;self.V=[];self.ends=[];self.cache={};self.latest_cache={}
 def advance(self,cut):
  T=self.I.T;d=len(self.I.M.t)
  k=bisect_right(T,cut-d)
  while self.j<k:
   b=T[self.j]+d
   for a,b in self.I.endings(b):
    self.I.meter.add('graph_intervals')
    self.V.append((a,b));self.ends.append(b)
   self.j+=1
 def get(self,cut,mode=0):
  if mode==0:
   self.advance(cut);k=bisect_right(self.ends,cut);return self.V[:k]
  if mode not in(1,2,3):raise ValueError('mode')
  # Search by descending completed source end without constructing
  # expensive all-interval bank. 1=latest start, 2=all ties,
  # 3=earliest start. These are distinct declared source priors.
  key=(cut,mode)
  if key not in self.latest_cache:
   T=self.I.T;d=len(self.I.M.t);k=bisect_right(T,cut-d);v=[]
   for j in range(k-1,-1,-1):
    b=T[j]+d
    G=self.I.endings(b,mode==1)
    if mode==2:v=list(G)
    else:
     q=next(G,None)
     if q is not None:v=[q]
    if v:break
   self.I.meter.add('latest_cached_intervals',len(v))
   self.latest_cache[key]=v
  return self.latest_cache[key]
 def rows(self,a,b):
  z=(a,b)
  if z not in self.cache:self.cache[z]=self.I.rows(a,b)
  return self.cache[z]

@dataclass(frozen=True)
class Pattern:
 head:bytes
 delim:bytes
 selectors:tuple
 def __post_init__(self):
  if not self.delim or not self.selectors:raise ValueError('one or more completed field selectors')

class PrefixIndex:
 def __init__(self,w,P,meter=None,occ=None):
  self.w=bytes(w);self.P=P;self.H=starts(w,P.head);self.meter=meter if meter is not None else Meter()
  self.meter.add('query_head_occurrences',len(self.H))
  occ={}if occ is None else occ
  if P.delim not in occ:occ[P.delim]=Occ(w,P.delim,self.meter)
  self.D=occ[P.delim]
 def head_window(self,t,count):
  """Exact heads admitting exactly count greedy delimiters ending at t.
  kth greedy successor is monotone in first occurrence index, including
  overlapping patterns. Invert one monotone map by two binary searches."""
  P=self.P;D=self.D;h=len(P.head)
  if count<=0:raise ValueError('positive count')
  e=bisect_left(D.s,t-D.width)
  if e==D.n or D.s[e]+D.width!=t:return (0,0)
  def lower(strict):
   l=0;r=e+1
   while l<r:
    k=(l+r)//2;self.meter.add('window_probes')
    v=D.kth(k,count-1)
    if v<e or strict and v==e:l=k+1
    else:r=k
   return l
  if D.linear:
   i=e-count+1;j=i+1
   if i<0:return (0,0)
  else:i=lower(False);j=lower(True)
  if i==j:return (0,0)
  # first delimiter at index k iff preceding start < inner-start <= s[k]
  L=D.s[i-1]+1 if i else 0
  U=D.s[j-1]
  return bisect_left(self.H,L-h),bisect_right(self.H,U-h)
 def matches(self,t,count=0):
  P=self.P;D=self.D;w=self.w
  if not(0<t<=len(w))or not w.endswith(P.delim,0,t):return
  if count:
   lo,hi=self.head_window(t,count)
  else:lo=0;hi=bisect_right(self.H,t-len(P.head)-D.width)
  for j in range(lo,hi):
   a=self.H[j];l=a+len(P.head)
   self.meter.add('query_probes')
   if count:
    n=count;i=bisect_left(D.s,l)
   else:
    n,i,k=D.range(l,t)
    if not n or D.s[k]+D.width!=t:continue
   idx=tuple(s if s>=0 else n+s for s in P.selectors)
   if any(not 0<=s<n for s in idx):continue
   arg=tuple(D.field(w,l,t,n,i,s)for s in idx)
   self.meter.add('query_contexts')
   self.meter.add('argument_bytes',sum(map(len,arg)))
   yield a,arg,n

def put(n):
 if not isinstance(n,int)or n<0:raise ValueError('positive integer')
 z=bytearray()
 while n>=128:z.append(n%128+128);n//=128
 z.append(n);return bytes(z)
def get(z,p):
 a=0;k=0
 while p<len(z):
  b=z[p];p+=1;a+=(b%128)<<k;k+=7
  if b<128:return a,p
 raise ValueError('truncated')
def field(w):return put(len(w))+w
def readfield(w,p):
 n,p=get(w,p)
 if p+n>len(w):raise ValueError('truncated field')
 return w[p:p+n],p+n
def zig(k):return 2*k if k>=0 else -2*k-1
def zag(k):return k//2 if k%2==0 else -(k//2)-1

@dataclass(frozen=True)
class Rule:
 schema:int
 pattern:Pattern
 columns:tuple
 mode:int=0
 ticket:int=1
 count:int=0
 def __post_init__(self):
  if self.schema<0 or self.mode not in(0,1,2,3)or self.ticket<=0 or self.count<0 or not self.columns:raise ValueError('rule')

class Program:
 """RPR1 physical parser/role code. Schemas embedded or separately frozen
 (actual schema CP cost must still be charged once by enclosing model)."""
 def __init__(self,schemas,rules):
  self.schemas=tuple(schemas);self.rules=tuple(rules)
  for x in self.rules:
   if not 0<=x.schema<len(self.schemas)or any(not 0<=c<self.schemas[x.schema].m for c in x.columns):raise ValueError('schema/column')
 def pack(self):
  z=b'RPR1'+put(len(self.schemas))+b''.join(field(s.pack())for s in self.schemas)+put(len(self.rules))
  for x in self.rules:
   P=x.pattern
   z+=put(x.schema)+field(P.head)+field(P.delim)+put(len(P.selectors))+b''.join(put(zig(s))for s in P.selectors)
   z+=put(len(x.columns))+b''.join(put(s)for s in x.columns)+bytes([x.mode])+put(x.ticket)+put(x.count)
  return z
 @classmethod
 def read(cls,z,read_schema):
  if z[:4]!=b'RPR1':raise ValueError('header')
  n,p=get(z,4);S=[]
  for _ in range(n):v,p=readfield(z,p);S.append(read_schema(v))
  n,p=get(z,p);R=[]
  for _ in range(n):
   a,p=get(z,p);h,p=readfield(z,p);d,p=readfield(z,p);k,p=get(z,p);r=[]
   for _ in range(k):v,p=get(z,p);r.append(zag(v))
   k,p=get(z,p);c=[]
   for _ in range(k):v,p=get(z,p);c.append(v)
   if p>=len(z):raise ValueError('truncated mode')
   mode=z[p];ticket,p=get(z,p+1);count,p=get(z,p)
   R.append(Rule(a,Pattern(h,d,tuple(r)),tuple(c),mode,ticket,count))
  M=cls(S,R)
  if p!=len(z)or M.pack()!=z:raise ValueError('noncanonical')
  return M

@dataclass(frozen=True)
class Context:
 rule:int
 graph:tuple
 query_start:int
 nfields:int
 rows:tuple
 columns:tuple
 args:tuple

class Reader:
 """Scoring reader for a fixed raw tape. Causal context at t depends ONLY
 on raw[:t]; provider receives immutable observed prefix, not full tape.
 Within rule uniform over available contexts, across rules integer tickets.
 Provider(rows,columns,args,prefix,context)->law or None. A provider may
 depend on graph/query positions but must not inspect future data."""
 def __init__(self,w,program,provider,limits=None):
  self.w=bytes(w);self.program=program;self.provider=provider;self.meter=Meter(limits)
  occ={};self.B=[GraphBank(SchemaIndex(w,s,self.meter,occ))for s in program.schemas]
  self.P={}
  for r in program.rules:
   if r.pattern not in self.P:self.P[r.pattern]=PrefixIndex(w,r.pattern,self.meter,occ)
 def contexts(self,t):
  if not 0<=t<=len(self.w):raise ValueError('position')
  qcache={};C=defaultdict(list)
  for k,r in enumerate(self.program.rules):
   P=r.pattern;pk=(P,r.count)
   if pk not in qcache:qcache[pk]=tuple(self.P[P].matches(t,r.count))
   B=self.B[r.schema]
   for a,args,n in qcache[pk]:
    for g in B.get(a,r.mode):
     self.meter.add('candidate_contexts')
     C[k].append(Context(k,g,a,n,B.rows(*g),r.columns,args))
  return C
 def offers(self,t):
  A=[];total=0;prefix=self.w[:t]
  for k,C in self.contexts(t).items():
   L=[]
   for c in C:
    self.meter.add('provider_calls')
    v=self.provider(c.rows,c.columns,c.args,prefix,c)
    if v is not None:L.append((c,v))
   if L:
    z=self.program.rules[k].ticket
    total+=z;A.append((z,L))
  if not total:return ()
  return tuple((F(z,total*len(L)),v,c)for z,L in A for c,v in L)

def direct_contexts(w,M,t):
 """Slow prefix-only reference for all interval semantics and prior modes."""
 C=defaultdict(list)
 for k,r in enumerate(M.rules):
  s=M.schemas[r.schema];P=r.pattern
  for a in range(t):
   if not w.startswith(P.head,a,t):continue
   v=w[a+len(P.head):t].split(P.delim)
   if len(v)<2 or v[-1]!=b'':continue
   v=v[:-1];n=len(v)
   if r.count and n!=r.count:continue
   idx=[x if x>=0 else n+x for x in P.selectors]
   if any(not 0<=x<n for x in idx):continue
   G=[]
   for b in range(1,a+1):
    for l in range(b):
     R=s.split(w[l:b])
     if R is not None and all(isinstance(z,tuple)for z in R):G.append(((l,b),tuple(R)))
   if G and r.mode==1:G=G[-1:]
   if G and r.mode in(2,3):G=[x for x in G if x[0][1]==G[-1][0][1]]
   if G and r.mode==3:G=G[:1]
   if G:C[k].extend(Context(k,g,a,n,R,r.columns,tuple(v[i]for i in idx))for g,R in G)
 return C

