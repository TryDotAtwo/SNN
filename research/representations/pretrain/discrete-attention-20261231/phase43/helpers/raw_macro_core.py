"""Proper unsegmented raw stochastic macros with left-anchored latent
bindings, reusable exact observed-prefix hypergraph, and paid finite edits.
No source corpus is read. All programs are causal nonempty emitters.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import prod
from itertools import product
from functools import lru_cache
from dataclasses import dataclass
import heapq

# A positive polynomial in a shared geometric stop ticket r and complement:
# map (completed stops, continued draws) -> exact nonnegative coefficient.
# Constants also represent arbitrary exact fixed source laws.
class Poly:
 def __init__(self,c=0):
  if isinstance(c,dict):self.c={tuple(k):F(v)for k,v in c.items()if v}
  elif c:self.c={(0,0):F(c)}
  else:self.c={}
  if any(min(k)<0 or v<0 for k,v in self.c.items()):raise ValueError("positive factors")
 def __bool__(self):return bool(self.c)
 def __add__(self,o):
  if not isinstance(o,Poly):o=Poly(o)
  z=defaultdict(F,self.c)
  for k,v in o.c.items():z[k]+=v
  return Poly(z)
 def __mul__(self,o):
  if not isinstance(o,Poly):o=Poly(o)
  z=defaultdict(F)
  for (a,b),v in self.c.items():
   for (c,d),w in o.c.items():z[a+c,b+d]+=v*w
  return Poly(z)
 def scale(self,k):return Poly({a:v*k for a,v in self.c.items()})
 def value(self,r):return sum(v*r**a*(1-r)**b for (a,b),v in self.c.items())
 def moments(self,r):
  w=a=b=F(0)
  for (i,j),c in self.c.items():
   z=c*r**i*(1-r)**j;w+=z;a+=i*z;b+=j*z
  return w,a,b
 def upper(self,l,h):
  return sum(v*monoupper(a,b,l,h)for (a,b),v in self.c.items())
 def __eq__(self,o):return isinstance(o,Poly)and self.c==o.c
@lru_cache(maxsize=None)
def monoupper(a,b,l,h):
 if a+b==0:return F(1)
 r=max(l,min(h,F(a,a+b)))
 return r**a*(1-r)**b

class Geometric:
 """Nonempty independent-byte draw, terminating at r>0. Symbolic factors
 are exact complete and STRICT prefix (the latter only continued draws)."""
 def __init__(self,B):
  self.B={int(y):F(p)for y,p in B.items()if p}
  if sum(self.B.values())!=1 or min(self.B.values())<=0:raise ValueError("proper B")
  self._p={b"":F(1)};self.log=Counter()
 def spelling(self,x):
  if x not in self._p:
   self._p[x]=prod(self.B.get(y,0)for y in x);self.log["spelling_products"]+=len(x)
  return self._p[x]
 def exact(self,x):return Poly({(1,len(x)-1):self.spelling(x)})if x else Poly()
 def strict(self,x):return Poly({(0,len(x)):self.spelling(x)}) # for empty also1

class Finite:
 """General exact finite support source control or fallback. No normalize
 by training matches; combine duplicate output masses once."""
 def __init__(self,weights):
  self.w={bytes(x):F(p)for x,p in weights.items()if p}
  if any(not x or p<0 for x,p in self.w.items())or sum(self.w.values())!=1:raise ValueError("proper nonempty source")
 def exact(self,x):return Poly(self.w.get(x,0))
 def strict(self,x):return Poly(sum(w for z,w in self.w.items()if len(z)>len(x)and z.startswith(x)))

# Program op tuples: ("lit",bytes), ("ref",integer); first ref is binding.
# ("op", integer opcode, tuple of bound variable IDs) emits a deterministic
# total nonempty typed transform on previously bound values.
# Registry supplied by caller; one preinstalled demonstration reverse.
def reverse(x):return x[::-1]
DEFAULT={0:(1,reverse)}

def deps(op):
 if op[0]=="lit":return ()
 if op[0]=="ref":return (op[1],)
 return op[2]

class ResourceRefusal(Exception):pass

class Macro:
 def __init__(self,ops,sources,registry=DEFAULT,*,state_cap=None,work_cap=None):
  self.ops=tuple(ops);self.sources=tuple(sources);self.registry=registry
  if not self.ops:raise ValueError("empty program")
  self.first=[];seen=set()
  for op in self.ops:
   if op[0]=="lit":
    if not isinstance(op[1],bytes)or not op[1]:raise ValueError("empty literal")
    self.first.append(False)
   elif op[0]=="ref":
    v=op[1]
    if v not in seen:
     if v!=len(seen)or v>=len(self.sources):raise ValueError("canonical binding order")
     seen.add(v);self.first.append(True)
    else:self.first.append(False)
   elif op[0]=="op":
    if op[1]not in registry or len(op[2])!=registry[op[1]][0]or any(v not in seen for v in op[2]):raise ValueError("unbound/typed operation")
    self.first.append(False)
   else:raise ValueError("opcode")
  if len(seen)!=len(self.sources):raise ValueError("unused source")
  live=set();self.after=[]
  for op,first in zip(reversed(self.ops),reversed(self.first)):
   self.after.append(frozenset(live))
   if first:live.remove(op[1])if op[1]in live else None
   else:live.update(deps(op))
  self.after.reverse();self.state_cap=state_cap;self.work_cap=work_cap;self.log=Counter();self.memo={}
 def charge(self,key,n=1):
  self.log[key]+=n;self.log["work"]+=n
  if self.work_cap is not None and self.log["work"]>self.work_cap:raise ResourceRefusal("macro work cap")
 def scan(self,raw):
  """Return complete-output masses at all prefix endpoints, and strictly
  longer output mass matching all raw. Semiring values are positive Poly.
  No unknown future source spellings enumerated; no teacher segmentation.
  """
  raw=bytes(raw);T=len(raw);cur={(0,()):Poly(1)};strict=Poly()
  for op,first,live in zip(self.ops,self.first,self.after):
   nxt={}
   def emit(p,b,w):
    key=(p,tuple(sorted((i,x)for i,x in b.items()if i in live)))
    nxt[key]=nxt.get(key,Poly())+w
    if self.state_cap is not None and len(nxt)>self.state_cap:raise ResourceRefusal("macro chart state cap")
   for (p,bind),w in cur.items():
    self.charge("chart_states");b=dict(bind)
    if p==T:strict=strict+w;continue # all remaining operations emit >0
    if first:
     v=op[1];S=self.sources[v];rem=raw[p:]
     for e in range(p+1,T+1):
      x=raw[p:e];a=S.exact(x);self.charge("latent_length_branches")
      if a:emit(e,dict(b,**{})|{v:x},w*a)
     # Strictly longer than the observed REM; all unseen variables and
     # later total transforms integrate to one, not a stop pseudo-event.
     a=S.strict(rem);self.charge("strict_prefix_queries")
     if a:strict=strict+w*a
    else:
     if op[0]=="lit":z=op[1]
     elif op[0]=="ref":z=b[op[1]]
     else:z=bytes(self.registry[op[1]][1](*(b[i]for i in op[2])))
     if not z:raise ValueError("total nonempty operation contract")
     self.charge("raw_compare_bytes",min(len(z),T-p))
     if len(z)>T-p:
      if z.startswith(raw[p:]):strict=strict+w
     elif raw.startswith(z,p):emit(p+len(z),b,w)
   cur=nxt;self.log["peak_states"]=max(self.log["peak_states"],len(cur))
  complete={}
  for (p,b),w in cur.items():complete[p]=complete.get(p,Poly())+w
  if 0 in complete:raise AssertionError("nonempty")
  self.log["calls"]+=1;return complete,strict
 def both(self,x):
  x=bytes(x)
  if x not in self.memo:
   a,b=self.scan(x);self.memo[x]=(a.get(len(x),Poly()),b);self.log["memo_entries"]+=1
  return self.memo[x]
 def exact(self,x):return self.both(x)[0]
 def strict(self,x):return self.both(x)[1]
 def cylinder(self,x):a,b=self.both(x);return a+b
 def clear(self):self.memo.clear()

@dataclass(frozen=True)
class Lattice:
 """Exogenous raw prefix baseline p_t, one new macro branch replacing
 ALL boundary base launches, latent segment lengths marginalized."""
 n:int
 edges:tuple # by start, aggregated terminal complete/censor endpoint
 @classmethod
 def compile(cls,raw,ps,macro):
  raw=bytes(raw);n=len(raw);B=[F(1)]
  for p in ps:
   if not 0<F(p)<=1:raise ValueError("positive background")
   B.append(B[-1]*p)
  if len(B)!=n+1:raise ValueError("prefix")
  edges=[]
  for i in range(n):
   a,b=macro.scan(raw[i:]);m=defaultdict(Poly)
   for j,p in a.items():m[i+j]=m[i+j]+p
   if b:m[n]=m[n]+b
   edges.append(tuple((j,p.scale(B[i]/B[j]))for j,p in sorted(m.items())))
  return cls(n,tuple(edges))
 def evaluate(self,g,r,*,moments=False):
  # Ratios to the exact common background raw-cylinder likelihood.
  ev=[F(0)]*(self.n+1);ev[0]=F(1);p=[]
  for i,L in enumerate(self.edges):
   ev[i+1]+=ev[i]*(1-g);a=[]
   for j,P in L:
    z,u,v=P.moments(r)if moments else (P.value(r),0,0)
    ev[j]+=ev[i]*g*z;a.append((j,z,u,v))
   p.append(a)
  if not moments:return ev[-1]
  b=[F(0)]*(self.n+1);b[-1]=1
  for i in range(self.n-1,-1,-1):
   b[i]=(1-g)*b[i+1]+sum(g*z*b[j]for j,z,u,v in p[i])
  if b[0]!=ev[-1]or b[0]<=0:raise ValueError("nonpositive likelihood")
  C=[F(0)]*4
  for i,L in enumerate(p):
   C[0]+=ev[i]*(1-g)*b[i+1]
   for j,z,u,v in L:
    w=ev[i]*g*b[j];C[1]+=w*z;C[2]+=w*u;C[3]+=w*v
  return ev[-1],tuple(x/ev[-1]for x in C)
 def derivative_zero(self,r):
  return sum(P.value(r)for L in self.edges for j,P in L)-self.n
 def upper(self,glo,ghi,rlo,rhi):
  ev=[F(0)]*(self.n+1);ev[0]=F(1)
  for i,L in enumerate(self.edges):
   ev[i+1]+=ev[i]*(1-glo)
   for j,P in L:ev[j]+=ev[i]*ghi*P.upper(rlo,rhi)
  return ev[-1]

# General all-use birth on any finite positive-duration latent-state DAG.
# incumbent may include many variable-length productions. The union of
# candidate original state vertices must include counterfactual successors.
def union_birth(n,old,new,g,*,moments=False):
 """old,new: tuples of per-node (later target, raw event mass).
 They are observed-path submasses of proper causal rows, including censor.
 Each launch either old law or new law; nodes may include latent state.
 Sinks: node n ONLY (all true terminal/prefix accepting states can map there).
 Candidate additions to unreachable vertices allowed; no gold derivations."""
 if len(old)!=n or len(new)!=n:raise ValueError("graph")
 a=[F(0)]*(n+1);a[0]=1
 for i,(L,K)in enumerate(zip(old,new)):
  for j,p in L:
   if not i<j<=n or p<0:raise ValueError("positive duration edge")
   a[j]+=a[i]*(1-g)*p
  for j,p in K:
   if not i<j<=n or p<0:raise ValueError("positive duration edge")
   a[j]+=a[i]*g*p
 if not moments:return a[n]
 if a[n]<=0:raise ValueError("positive evidence required")
 b=[F(0)]*(n+1);b[n]=1
 for i in range(n-1,-1,-1):
  b[i]=(1-g)*sum(p*b[j]for j,p in old[i])+g*sum(p*b[j]for j,p in new[i])
 c=[F(0),F(0)]
 for i,(L,K)in enumerate(zip(old,new)):
  c[0]+=a[i]*(1-g)*sum(p*b[j]for j,p in L)
  c[1]+=a[i]*g*sum(p*b[j]for j,p in K)
 # derivative w.r.t common gate: a,b evaluated at same g.
 derivative=sum(a[i]*(sum(p*b[j]for j,p in new[i])-sum(p*b[j]for j,p in old[i]))for i in range(n))
 return a[n],tuple(x/a[n]for x in c),derivative

def raw_prefix(ps,macro,raw,g,r):
 """Unconditional raw cylinder probability, not canonical segmentation."""
 return prod(ps)*Lattice.compile(raw,ps,macro).evaluate(g,r)
