"""Positive symbolic stochastic word channels with exact regular input
operand mass, persistent aliases and marked all-use composition.
"""
from symbolic_vm import *
from regular_operand import Word
from dataclasses import dataclass

@dataclass(frozen=True)
class Layout:
 d:int # proven max reads per cursor for all direct source clients
 tail:bool
 ids:tuple
 lengthvar:object
@dataclass(frozen=True)
class Value:
 word:object # tuple symbolic byte/literal tokens, VWord, or None if not demanded
 source:object=None # original representative, NOT full raw output

class SourceBank:
 """Independent proper actual word draws, conditional on this bank.
 Aliases are repeated references to the SAME source factor/variables.
 Each source spec=(Word, read_bound d, tail_needed, parameter namespace).
 For correlated draws use MixtureBank or actual joint mass callback.
 """
 def __init__(self,specs,meter=None,cache_limit=0):
  self.specs=tuple(specs);self.meter=Meter()if meter is None else meter;self.cache_limit=cache_limit;self.cache={}
  if not isinstance(cache_limit,int)or cache_limit<0:raise ValueError("cache")
  L=[];D={};N={};i=0
  for M,d,t,key in self.specs:
   if not isinstance(M,Word)or not isinstance(d,int)or isinstance(d,bool)or d<0 or not isinstance(t,bool):raise ValueError("source spec")
   if key in N and N[key]!=M.cp:raise ValueError("shared source parameter mismatch")
   N[key]=M.cp
   n=(2*d+1 if t else d)if d else 0;ids=tuple(range(i,i+n));i+=n
   lv=None
   if d and not t:lv=i;i+=1;D[lv]=(1<<(d+1))-1
   L.append(Layout(d,t,ids,lv))
  self.layout=tuple(L);self.domains=D;self.variables=i
  # Every variable appearing in a GENERATED output is an actual read
  # source byte, never the fictive filler or unreachable long sentinel.
  self.colors={};support={}
  for (M,d,t,k),s in zip(self.specs,self.layout):
   if M.cp not in support:
    self.meter.charge("source_support_edges",len(M.E));support[M.cp]=sum(bit(c)for c in {c for x,c,y,p in M.E})
   self.meter.charge("source_variable_slots",len(s.ids))
   for j in s.ids:self.colors[j]=support[M.cp]
  self.layout_signature=self.layout
 def options(self,i):
  s=self.layout[i]
  return range(2*s.d+2)if s.d and s.tail else (None,)if s.d else (0,)
 def profiles(self):
  return product(*(self.options(i)for i in range(len(self.layout))))
 def values(self,profile):
  if len(profile)!=len(self.layout):raise ValueError("profile")
  V=[]
  for i,(s,l)in enumerate(zip(self.layout,profile)):
   if l==-1:w=None # not yet demanded; exact marginal of this factor is one
   elif not s.d:
    if l!=0:raise ValueError("empty profile")
    w=()
   elif s.tail:
    if not isinstance(l,int)or not 0<=l<=2*s.d+1:raise ValueError("tail profile")
    w=tuple(var(j)for j in s.ids[:l])
   else:
    if l is not None:raise ValueError("integrated length")
    w=VWord(tuple(var(j)for j in s.ids),s.lengthvar,s.d)
   V.append((i,Value(w,i)))
  return tuple(V)
 def mass(self,profile,D,credit=False):
  key=tuple(profile),tuple(D),bool(credit)
  if key in self.cache:self.meter.charge("source_cache_hits");return self.cache[key]
  self.values(profile) # validate exact declared representative profile
  R=dict(D);Z=[];N=[]
  if any(not 0<=i<self.variables or m<0 or m&~self.domains.get(i,FULL)for i,m in R.items()):raise ValueError("domain mask")
  for i,((M,d,t,name),s,l)in enumerate(zip(self.specs,self.layout,profile)):
   self.meter.charge("source_factor_queries")
   if l==-1:
    if any(j in R for j in s.ids)or s.lengthvar in R:raise ValueError("constraint on uninstantiated source")
    z=F(1);n={} # collapsed unused source, no source path sampled
   elif not d:z=F(1);n={}
   else:
    A=tuple(R.get(j,FULL)for j in s.ids)
    if not t:z,n=M.prefix_length(A,R.get(s.lengthvar,self.domains[s.lengthvar]),credit)
    elif l==2*d+1:z,n=M.long(A[:d],A[d+1:],A[d],credit)
    else:
     z,n=M.fixed(A[:l],False,credit);f=prod(F(m.bit_count(),256)for m in A[l:]);z*=f;n={k:v*f for k,v in n.items()if v*f}
   if not z:return F(0),{}
   Z.append(z);N.append({("source",name,k):v for k,v in n.items()})
  z=prod(Z,start=F(1));out=defaultdict(F)
  if credit:
   for p,n in zip(Z,N):
    for k,v in n.items():out[k]+=z/p*v
  T=z,dict(out)
  if self.cache_limit and len(self.cache)<self.cache_limit:
   self.meter.charge("source_cache_records");self.cache[key]=T
  return T

class MixtureBank:
 """Finite possibly shared latent type/source component. Conditional
 independence only inside each supplied component, actual mixture
 sampled once jointly for all source values."""
 def __init__(self,components,namespace=None):
  C=tuple((exact(w),B)for w,B in components)
  if not C or any(w<0 or not isinstance(B,SourceBank)for w,B in C)or sum(w for w,B in C)!=1:raise ValueError("mixture")
  self.C=tuple((i,w,B)for i,(w,B)in enumerate(C)if w);self.first=self.C[0][2];self.namespace=namespace
  if any(B.layout_signature!=self.first.layout_signature for i,w,B in self.C):raise ValueError("common representative layout")
  N={}
  for i,w,B in self.C:
   for M,d,t,k in B.specs:
    if k in N and N[k]!=M.cp:raise ValueError("mixture shared source parameter mismatch")
    N[k]=M.cp
  self.layout=self.first.layout;self.layout_signature=self.first.layout_signature;self.domains=self.first.domains;self.variables=self.first.variables
  self.colors={}
  for i,w,B in self.C:
   for j,m in B.colors.items():self.colors[j]=self.colors.get(j,0)|m
 def profiles(self):return self.first.profiles()
 def options(self,i):return self.first.options(i)
 def values(self,p):return self.first.values(p)
 def mass(self,p,D,credit=False):
  z=F(0);N=defaultdict(F)
  for i,w,B in self.C:
   q,C=B.mass(p,D,credit);z+=w*q
   if credit:
    for k,v in C.items():N[k]+=w*v
    if self.namespace is not None:N["mixture",self.namespace,i]+=w*q
  return z,dict(N)

class Runtime:
 def __init__(self,bank,meter=None,cache_limit=0):
  self.bank=bank;self.meter=Meter()if meter is None else meter;self.cache_limit=cache_limit
  if not isinstance(cache_limit,int)or cache_limit<0:raise ValueError("cache")
  self.channels={};self.live={};self.reads={};self.inst={};self.names={}
 def prepare(self,P,root,args):
  # Input-dependent budget allowed only on actual finite generated
  # word expressions/constant values, not truncated original source.
  H=P.base
  for c,v in zip(P.coeff,args):
   if c:
    if v.source is not None or isinstance(v.word,VWord):raise Refused("actual unbounded source length required for fuel")
    H+=c*len(v.word)
  if any(P.coeff):
   key=P.cp,H
   if key not in self.inst:
    self.meter.charge("program_inst_records");self.inst[key]=Program(P.K,P.R,P.b,H,(0,)*P.R,P.fallback,P.roots,P.rows)
   X=self.inst[key]
  else:X=P
  key=X.cp,root
  if key not in self.reads:
   self.meter.charge("read_cache_records");self.reads[key]=static_bound(X,root,self.meter)
  A,E=self.reads[key]
  for j,v in enumerate(args):
   if v.source is not None:
    s=self.bank.layout[v.source]
    if A[j]>s.d or A[j]and j in E and not s.tail:raise Refused("original source summary insufficient")
  return X
 def channel(self,P,root,args,D,namespace,credit):
  X=self.prepare(P,root,args)
  if credit:
   if namespace is None:raise ValueError("actual shared program parameter namespace required")
   if namespace in self.names and self.names[namespace]!=P.cp:raise ValueError("shared program mismatch")
   self.names[namespace]=P.cp
  reads=self.reads[X.cp,root][0]
  if any(v.word is None and reads[i]for i,v in enumerate(args)):raise AssertionError("uninstantiated read")
  # SEEK-only slot cannot affect emitted bytes, even if a prior client
  # demanded its integrated prefix representative.
  W=tuple(v.word if reads[i]else ()for i,v in enumerate(args));used=set()
  for w in W:
   if isinstance(w,VWord):used.add(w.length_var);w=w.symbols
   used.update(index(c)for c in w if c<0)
  inside=tuple((i,m)for i,m in D if i in used);outside=tuple((i,m)for i,m in D if i not in used)
  key=X.cp,root,W,inside,namespace if credit else None
  T=self.channels.get(key)
  if T is None:
   self.meter.charge("channel_graphs")
   if X.cp not in self.live:
    self.meter.charge("liveness_cache_records");self.live[X.cp]=liveness(X,self.meter)
   S=Symbolic(X,root,W,FULL,self.meter,self.bank.domains,self.live[X.cp],True,inside,("program",namespace)if credit else None)
   T=S.terms
   if self.cache_limit and len(self.channels)<self.cache_limit:self.meter.charge("channel_cache_records");self.channels[key]=T
  else:self.meter.charge("channel_cache_hits")
  return outside,T

def equal_cubes(D,pairs,colors,meter):
 """Exact disjoint unary-mask expansion of output byte equalities.
 Only actual emitted variable bytes are restricted to source support.
 Identical aliases need no assignment. Cross-source equality can be
 intrinsically hard; named cap refuses rather than treating as zero."""
 parent={};pin={}
 def find(x):
  if x not in parent:parent[x]=x
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 for a,b in pairs:
  meter.charge("equality_symbol_pairs")
  if a==b:continue
  if a>=0 and b>=0:return
  if b>=0:a,b=b,a
  if a>=0:
   j=index(b);find(j);pin[j]=pin.get(j,FULL)&bit(a)
  else:
   x,y=find(index(a)),find(index(b));parent[max(x,y)]=min(x,y)
 C=defaultdict(list)
 for j in tuple(parent):C[find(j)].append(j)
 R=dict(D);multi=[]
 for V in C.values():
  m=FULL
  for j in V:m&=R.get(j,FULL)&pin.get(j,FULL)&colors[j]
  if not m:return
  if len(V)==1 or m.bit_count()==1:
   for j in V:
    if m!=FULL:R[j]=m
  else:multi.append((tuple(V),m))
 # Cartesian product is lazy over genuinely different same-color
 # component choices, not over all source word spellings.
 for A in product(*(tuple(mask_values(m))for V,m in multi)):
  meter.charge("equality_assignments")
  S=R.copy()
  for (V,m),c in zip(multi,A):
   for j in V:S[j]=bit(c)
  yield tuple(sorted(S.items()))

class Flow:
 """Positive finite semantic derivation mixture conditioned on actual
 original source values. Each live handle is one sampled symbolic word;
 alias copies handle without re-sampling or multiplying producer credit.
 """
 def __init__(self,bank,credit=False,runtime=None,terms=None,lazy=True):
  self.bank=bank;self.credit=bool(credit);self.run=Runtime(bank)if runtime is None else runtime
  if self.run.bank is not bank:raise ValueError("runtime bank")
  self.meter=self.run.meter
  if terms is None:
   T={}
   for p in ((-1,)*len(bank.layout),)if lazy else bank.profiles():
    self.meter.charge("source_profiles");V=bank.values(p);self.meter.charge("flow_term_records")
    T[p,V,()]=Marked(F(1))if self.credit else F(1)
   self.terms=T
  else:self.terms=terms
 def new(self,T,merge=True):
  if merge:
   G=defaultdict(dict)
   for (p,V,D),c in T.items():G[p,V][D]=c
   Q=cube_merge(G,FULL,self.bank.domains,self.meter)
   T={(p,V,D):c for (p,V),R in Q.items()for D,c in R.items()if c}
  return Flow(self.bank,self.credit,self.run,T)
 def _add(self,T,k,c):
  if c:
   if k not in T:self.meter.charge("flow_term_records")
   T[k]+=c
 def call(self,P,root,args,out,namespace=None):
  if not isinstance(out,int)or isinstance(out,bool)or out<0 or len(args)!=P.R:raise ValueError("call interface")
  T=defaultdict(F)
  for (p,V,D),c in self.terms.items():
   self.meter.charge("flow_call_terms");A=dict(V);X=[]
   for h in args:
    if isinstance(h,int)and not isinstance(h,bool):X.append(A[h])
    elif isinstance(h,bytes)or h is None:X.append(Value(tuple(h or b"")))
    else:raise ValueError("argument")
   # Expand only original operands that this actual fixed-fuel channel
   # may read. Shared aliases bind the same profile and variables.
   prog=self.run.prepare(P,root,tuple(X));reads=self.run.reads[prog.cp,root][0]
   born=tuple(sorted({v.source for j,v in enumerate(X)if v.source is not None and v.word is None and reads[j]}))
   for opt in product(*(self.bank.options(i)for i in born)):
    if born:
     self.meter.charge("source_profile_births");p0=list(p)
     for i,l in zip(born,opt):p0[i]=l
     p0=tuple(p0);d=dict(self.bank.values(p0))
     A0={k:d[v.source]if v.source in born else v for k,v in A.items()}
     X0=tuple(d[v.source]if v.source in born else v for v in X)
    else:p0=p;A0=A.copy();X0=tuple(X)
    outside,Q=self.run.channel(P,root,X0,D,namespace,self.credit)
    for (inside,w),z in Q.items():
     m=tuple(sorted(outside+inside));A0[out]=Value(w);W=tuple(sorted(A0.items()))
     self._add(T,(p0,W,m),c*z)
  return self.new(T)
 def alias(self,source,out):
  if not isinstance(out,int)or isinstance(out,bool)or out<0:raise ValueError("handle")
  T=defaultdict(F)
  for (p,V,D),c in self.terms.items():
   A=dict(V);A[out]=A[source];self._add(T,(p,tuple(sorted(A.items())),D),c)
  return self.new(T)
 def drop(self,*ids):
  K=set(ids);T=defaultdict(F)
  for (p,V,D),c in self.terms.items():self._add(T,(p,tuple((k,v)for k,v in V if k not in K),D),c)
  return self.new(T)
 @staticmethod
 def mix(flows,weights,namespace=None):
  F0=tuple(flows);W=tuple(map(exact,weights))
  if not F0 or len(W)!=len(F0)or any(w<0 for w in W)or sum(W)!=1:raise ValueError("proper derivation mixture")
  A=F0[0];T=defaultdict(F)
  if any(f.bank is not A.bank or f.run is not A.run or f.credit!=A.credit for f in F0):raise ValueError("shared symbolic source/runtime")
  for j,(f,w)in enumerate(zip(F0,W)):
   if not w:continue
   for k,c in f.terms.items():
    z=c*w
    if A.credit and namespace is not None:z=z.mark(("derivation",namespace,j))
    A._add(T,k,z)
  return A.new(T)
 def event(self,events,credit=False,equalities=()):
  """Joint prefix/STOP output-mask intersection across any live
  GENERATED handles, optional pairs (h,k) demanding full word equality.
  No observing truncated original representative as full source spelling."""
  if credit and not self.credit:raise ValueError("marked flow required")
  E=[]
  for h,kind,masks in events:
   if kind not in ("stop","prefix"):raise ValueError("event")
   A=tuple(bit(c)for c in masks)if isinstance(masks,bytes)else tuple(masks)
   if any(not isinstance(m,int)or isinstance(m,bool)or m<0 or m&~FULL for m in A):raise ValueError("mask")
   E.append((h,kind,A))
  eq=tuple(equalities);z=F(0);N=defaultdict(F)
  for (p,V,D),c in self.terms.items():
   self.meter.charge("flow_event_terms");v=dict(V);R=D;ok=True
   for h,kind,A in E:
    w=v[h]
    if w.source is not None or isinstance(w.word,VWord):raise ValueError("not a generated full output word")
    w=w.word
    if len(w)<len(A)or kind=="stop"and len(w)!=len(A):ok=False;break
    for k,m in zip(w,A):
     if k>=0:
      if not bit(k)&m:ok=False;break
     else:
      R=constrain(R,index(k),m,FULL)
      if R is None:ok=False;break
    if not ok:break
   if not ok:continue
   pairs=[]
   for h,k in eq:
    x,y=v[h],v[k]
    if x.source is not None or y.source is not None or isinstance(x.word,VWord)or isinstance(y.word,VWord):raise ValueError("not generated full output words")
    if len(x.word)!=len(y.word):ok=False;break
    pairs.extend(zip(x.word,y.word))
   if not ok:continue
   for R0 in equal_cubes(R,pairs,self.bank.colors,self.meter)if eq else (R,):
    q,S=self.bank.mass(p,R0,credit)
    if not q:continue
    m=c.mass if self.credit else c;z+=m*q
    if credit:
     for k,a in c.counts:N[k]+=q*a
     for k,a in S.items():N[k]+=m*a
  if not credit:return z
  if not z:return z,{}
  return z,{k:v/z for k,v in N.items()if v}
 def mass(self,h,w,kind):return self.event(((h,kind,w),))
 def equal(self,h,k,credit=False):return self.event((),credit,((h,k),))

class GraphPlan:
 """Portable fixed acyclic stochastic call topology, no hidden raw data.
 Same program index ties weights, same source-model index ties word
 parameters, same operand handle shares one actual draw. Separate calls
 independently draw channel paths. Original source handles are 0..R-1;
 generated handle R+j is actual call j's result. Ordered output handles
 are generated full words. Finite mixture topology represented by Flow
 separately; not free in this codec.
 """
 def __init__(self,words,programs,inputs,calls,outputs):
  W=tuple(words);P=tuple(programs);I=tuple(tuple(x)for x in inputs);C=tuple((p,r,tuple(a))for p,r,a in calls);O=tuple(outputs)
  def uint(x):return isinstance(x,int)and not isinstance(x,bool)and x>=0
  if any(not isinstance(x,Word)for x in W)or any(not isinstance(x,Program)for x in P):raise ValueError("model bank")
  if len({x.cp for x in W})!=len(W)or len({x.cp for x in P})!=len(P):raise ValueError("duplicate bank code")
  for j,d,t in I:
   if not uint(j)or j>=len(W)or not uint(d)or not isinstance(t,bool):raise ValueError("source layout")
  R=len(I)
  for j,(p,r,A) in enumerate(C):
   if not uint(p)or p>=len(P)or not uint(r)or r>=len(P[p].roots)or len(A)!=P[p].R:raise ValueError("call")
   if any(not isinstance(x,bytes)and (not uint(x)or x>=R+j)for x in A):raise ValueError("acyclic handle")
  if not O or any(not uint(x)or not R<=x<R+len(C)for x in O):raise ValueError("generated outputs")
  self.words=W;self.programs=P;self.inputs=I;self.calls=C;self.outputs=O;self.cp=self.pack()
 def pack(self):
  return b"SCP1"+b"".join(map(u,map(len,(self.words,self.programs,self.inputs,self.calls,self.outputs))))+b"".join(blob(x.cp)for x in self.words+self.programs)+b"".join(u(i)+u(d)+u(int(t))for i,d,t in self.inputs)+b"".join(u(p)+u(r)+b"".join(u(1)+blob(a)if isinstance(a,bytes)else u(0)+u(a)for a in A)for p,r,A in self.calls)+b"".join(map(u,self.outputs))
 @classmethod
 def read(cls,b):
  if b[:4]!=b"SCP1":raise ValueError("magic")
  i=4
  def take():
   nonlocal i
   x,i=get(b,i);return x
  def takeblob():
   nonlocal i
   x,i=readblob(b,i);return x
  W,P,R,C,O=(take()for _ in range(5));Ws=tuple(Word.read(takeblob())for _ in range(W));Ps=tuple(Program.read(takeblob())for _ in range(P));I=[]
  for _ in range(R):
   j,d,t=take(),take(),take()
   if t not in (0,1):raise ValueError("layout tag")
   I.append((j,d,bool(t)))
  Q=[]
  for _ in range(C):
   p,r=take(),take();A=[]
   if p>=len(Ps):raise ValueError("program ID")
   for _ in range(Ps[p].R):
    t=take()
    if t not in (0,1):raise ValueError("call arg tag")
    A.append(takeblob()if t else take())
   Q.append((p,r,tuple(A)))
  G=cls(Ws,Ps,I,Q,tuple(take()for _ in range(O)))
  if i!=len(b)or G.pack()!=b:raise ValueError("canonical graph")
  return G
 def run(self,credit=False,meter=None,cache_limit=0,liveness=True):
  me=Meter()if meter is None else meter;R=len(self.inputs);N=len(self.calls)
  Ws=tuple(Word.read(W.cp,me)for W in self.words)
  B=SourceBank(tuple((Ws[i],d,t,i)for i,d,t in self.inputs),me,cache_limit)
  F0=Flow(B,credit,Runtime(B,me,cache_limit));active=set(self.outputs)
  # Pure proper unused calls integrate one: no fabricated training
  # counts for their marginalized paths. Graph bytes remain priced.
  use=set()
  if liveness:
   for j in range(N-1,-1,-1):
    if R+j in active:
     use.add(j);active.update(a for a in self.calls[j][2]if isinstance(a,int))
  else:use=set(range(N))
  last={a:N for a in self.outputs}
  for j in sorted(use):
   for a in self.calls[j][2]:
    if isinstance(a,int)and a not in self.outputs:last[a]=j
  if liveness:F0=F0.drop(*(a for a in range(R)if a not in last))
  endings=defaultdict(list)
  for a,j in last.items():endings[j].append(a)
  for j,(p,r,A) in enumerate(self.calls):
   if j not in use:continue
   me.charge("graph_calls");F0=F0.call(self.programs[p],r,A,R+j,p)
   if liveness:F0=F0.drop(*endings.get(j,()))
  return F0
