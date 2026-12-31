"""Proper weighted synchronous grammar. Exact input inside partition and
output intersection, arbitrary repeated/permuted/omitted variables. Source
only, no assumption of unique parse or full output-word enumeration.
"""
from phase75_sync_grammar import *
from math import prod

@dataclass(frozen=True)
class Node:
 total:int
 low:int
 high:int
 derivations:tuple # (rule_id, tuple child inputs)

class Inside:
 def __init__(self,rules,weights,memory,seconds):
  assert len(rules)==len(weights)and all(type(w)is int and w>0 for w in weights)
  self.rules=rules;self.weights=weights;self.memory=memory;self.deadline=perf_counter()+seconds;self.nodes={};self.counts={};self.prefixes={};self.bytes=0;self.calls=Counter();self.direct=defaultdict(list);self.macro=[];self.alphabet=set()
  for j,r in enumerate(rules):
   self.alphabet.update(c for v in r.X if isinstance(v,bytes)for c in v)
   if r.arity:self.macro.append(j)
   else:self.direct[b''.join(r.X)].append(j)
  self.minbase=min(map(len,self.direct),default=None);self.zero=Node(0,0,0,());self.macro=tuple(sorted(self.macro,key=lambda j:(-len(rules[j].anchor),rules[j].wire())))
  self.mins={j:tuple(sum(len(p)if isinstance(p,bytes)else self.minbase or 1 for p in rules[j].X[i:])for i in range(len(rules[j].X)+1))for j in self.macro}
 def check(self):
  if perf_counter()>=self.deadline or self.bytes>self.memory:raise ResourceLimit('inside resource')
 def store(self,D,k,v,size):
  self.bytes+=sys.getsizeof(k)+sys.getsizeof(v)+size;self.check();D[k]=v;return v
 def input_matches(self,x,r,m):
  def walk(k,p,C):
   self.check()
   if k==len(r.X):
    if p==len(x):yield C
    return
   z=r.X[k]
   if isinstance(z,bytes):
    if x.startswith(z,p):yield from walk(k+1,p+len(z),C)
    return
   lo=p+self.minbase;end=len(x)-m[k+1]
   if k+1==len(r.X):E=(len(x),)if lo<=len(x)<=end else ()
   elif isinstance(r.X[k+1],bytes):
    v=r.X[k+1];E=[];a=x.find(v,lo)
    while 0<=a<=end:E.append(a);a=x.find(v,a+1)
   else:E=range(lo,end+1)
   for a in E:
    if a-p>=len(x):continue
    q=x[p:a];n=self.node(q)
    if n.total:yield from walk(k+1,a,C+(q,))
  yield from walk(0,0,())
 def node(self,x):
  if x in self.nodes:return self.nodes[x]
  self.check();self.calls['input']+=1
  if self.minbase is None or len(x)<self.minbase or not set(x)<=self.alphabet:return self.store(self.nodes,x,self.zero,0)
  A=[(j,())for j in self.direct.get(x,())]
  for j in self.macro:
   r=self.rules[j];m=self.mins[j]
   if m[0]>len(x)or r.anchor not in x or (isinstance(r.X[0],bytes)and not x.startswith(r.X[0]))or(isinstance(r.X[-1],bytes)and not x.endswith(r.X[-1])):continue
   self.calls['macro_checks']+=1
   A.extend((j,C)for C in self.input_matches(x,r,m))
  if not A:return self.store(self.nodes,x,self.zero,0)
  Z=0;low=None;high=0
  for j,C in A:
   v=tuple(self.nodes[q]for q in C);r=self.rules[j];Z+=self.weights[j]*prod(z.total for z in v)
   a=sum(len(z)if isinstance(z,bytes)else v[z].low for z in r.Y);b=sum(len(z)if isinstance(z,bytes)else v[z].high for z in r.Y);low=a if low is None else min(low,a);high=max(high,b)
  self.calls['derivations']+=len(A);N=Node(Z,low,high,tuple(A));return self.store(self.nodes,x,N,sys.getsizeof(Z)+sys.getsizeof(N.derivations)+sum(sys.getsizeof(C)+sys.getsizeof((j,C))for j,C in A))
 def target_assignments(self,r,C,y,prefix):
  """Return exact assigned child words + at most one partial prefix child.
  Full words and final partial branch are disjoint by output length. Repeated
  variable uses share the same assignment, not independent child samples.
  """
  B=tuple(self.nodes[q]for q in C);n=len(y);A={};Y=r.Y
  def finish(partial=None):return tuple(sorted(A.items())),partial
  def walk(k,p):
   self.check();self.calls['output_match_steps']+=1
   if p==n and prefix:yield finish();return
   if k==len(Y):
    if p==n:yield finish()
    return
   q=Y[k]
   if isinstance(q,bytes):
    m=min(len(q),n-p)
    if y[p:p+m]!=q[:m]:return
    if m<len(q):
     if prefix:yield finish()
     return
    yield from walk(k+1,p+m);return
   if q in A:
    v=A[q];m=min(len(v),n-p)
    if y[p:p+m]!=v[:m]:return
    if m<len(v):
     if prefix:yield finish()
     return
    yield from walk(k+1,p+m);return
   b=B[q];rlen=n-p
   if prefix and b.high>=rlen and rlen>0:
    # All words at least the remaining prefix length are one disjoint
    # partial constraint; equality remains here, not the full-word branch.
    yield finish((q,y[p:]));upper=min(b.high,rlen-1)
   else:upper=min(b.high,rlen)
   lower=b.low
   if not prefix:
    rest=Y[k:];mult=rest.count(q);lo=hi=0
    for z in rest:
     if isinstance(z,bytes):lo+=len(z);hi+=len(z)
     elif z==q:continue
     elif z in A:lo+=len(A[z]);hi+=len(A[z])
     else:lo+=B[z].low;hi+=B[z].high
    lower=max(lower,-(-(rlen-hi)//mult));upper=min(upper,(rlen-lo)//mult)
   for m in range(lower,upper+1):
    v=y[p:p+m]
    if len(v)!=m:continue
    # Immediately prune impossible child exact output, avoiding Cartesian
    # enumeration of invalid downstream assignments.
    if not self.count(C[q],v):continue
    A[q]=v;yield from walk(k+1,p+m);del A[q]
  yield from walk(0,0)
 def intersect(self,x,y,prefix):
  D=self.prefixes if prefix else self.counts;k=x,y
  if k in D:return D[k]
  self.check();self.calls['prefix' if prefix else 'exact']+=1;N=self.node(x)
  if not N.total or len(y)>N.high or (not prefix and len(y)<N.low):return self.store(D,k,0,0)
  if prefix and not y:return N.total
  Z=0
  for j,C in N.derivations:
   r=self.rules[j]
   for E,P in self.target_assignments(r,C,y,prefix):
    a=dict(E);v=self.weights[j]
    for i,c in enumerate(C):
     if i in a:v*=self.count(c,a[i])
     elif P is not None and i==P[0]:v*=self.prefix(c,P[1])
     else:v*=self.nodes[c].total
     if not v:break
    Z+=v
  assert 0<=Z<=N.total,(x,y,Z,N.total);return self.store(D,k,Z,sys.getsizeof(Z))
 def count(self,x,y):return self.intersect(x,y,False)
 def prefix(self,x,y):return self.intersect(x,y,True)
 def stats(self):return dict(self.calls,input_nodes=len(self.nodes),exact_queries=len(self.counts),prefix_queries=len(self.prefixes),named_bytes=self.bytes)

@dataclass(frozen=True)
class WeightedModel:
 grammar:Model
 weights:tuple
 @property
 def base(self):return self.grammar.base
 @property
 def gate(self):return self.grammar.gate
 def wire(self):
  assert len(self.weights)==len(self.grammar.rules)and all(type(x)is int and x>0 for x in self.weights)and all(b'\n'not in v for r in self.grammar.decoded for v in r.Y if isinstance(v,bytes)) and self.grammar.marker==b'\n'
  u=all(w==1 for w in self.weights);return b'SYN2'+field(self.grammar.wire())+bytes([0 if u else 1])+(b''if u else b''.join(put(w)for w in self.weights))
 @classmethod
 def read(cls,z):
  assert z[:4]==b'SYN2';g,p=readfield(z,4);M=Model.read(g);u=z[p];p+=1;W=[]
  if u==0:W=[1]*len(M.rules)
  elif u==1:
   for _ in M.rules:w,p=get(z,p);W.append(w)
  else:raise ValueError('weight tag')
  R=cls(M,tuple(W));assert p==len(z)and R.wire()==z;return R
 def with_gate(self,a,b):return WeightedModel(Model(self.base,self.grammar.marker,self.grammar.rules,(a,b)),self.weights)
 def table(self,raw,memory,seconds,*,return_inside=False):
  P=Inside(self.grammar.decoded,self.weights,memory,seconds);A=[];unresolved=0;positive=0;qmass=F(0);match=0
  for i,c in captures(raw,ends(raw,self.grammar.marker),1,0,1):
   if i>=len(raw)or not c[0]:continue
   x=c[0]
   try:
    n=P.node(x);T=Counter()
    if not n.total:continue
    j=raw.find(b'\n',i)
    if j<0:
     v=P.prefix(x,raw[i:]);k=(len(raw)-i,1)
    elif j+1==len(raw):v=P.count(x,raw[i:j]);k=(len(raw)-i,1)
    elif raw[j+1]==10:v=P.count(x,raw[i:j]);k=(j+2-i,0)
    else:v=0;k=None
    if v:T[k]=F(v,n.total);positive+=1;qmass+=F(v,n.total)
    A.append((i,T));match+=bool(T)
   except (ResourceLimit,RecursionError):unresolved+=1
  O=dict(active=len(A),matched=match,positive=positive,matched_mass=float(qmass),unresolved=unresolved,**P.stats())
  return (ns_wire(A),O,P)if return_inside else (ns_wire(A),O)
