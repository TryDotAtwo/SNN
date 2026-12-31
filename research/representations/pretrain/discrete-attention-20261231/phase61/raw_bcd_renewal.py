"""RBC1: proper causal raw renewal with a latent lexical composition source.
No supplied relation words. Exact finite parser lattice, uniformly bracketed
per latent length, actual BCD wire, complete/censored raw prefix marginal.
Reference CPU, no corpus. Optional shared expression native law consumer.
"""
from fractions import Fraction as F
from dataclasses import dataclass,replace
from collections import Counter,defaultdict
from functools import reduce
from math import gcd,lcm,comb,prod
from time import perf_counter
import bcd_codec as bc
from binary_composition_learning import uv,readuv
from gcd_product_compare import compare
from certified_log_accumulation import canonical
from native_grouped_dictionary import DescriptorDAG,ND,ET,OB,NIL32,NIL64,NativeRefusal,GroupedNative,NativeLib,LawAdapter
import numpy as np

PRIOR,FIRST,LAST,MEAN,COMPOSE=range(5)
WHOLE,SUFFIX,DELIMITER=range(3)
@dataclass(frozen=True)
class Gate:
 trigger:bytes
 selector:int
 arg:object
 mode:int
 k:int
 v:int
 @property
 def g(self):return F(self.v,1<<self.k)
@dataclass(frozen=True)
class RBC:
 op:object # decoded bcd_codec.Model, symbols learned nonempty raw spellings
 lex:tuple # sorted (raw lexeme bytes, length-C nonnegative integer tickets)
 emit:tuple # per class sorted nonempty raw spelling/ticket pairs
 skip:int=1
 skip_rows:tuple=()
 gates:tuple=()

def default_emit(op):return tuple(((s,1),)for s in op.symbols)
def encbytes(x):return uv(len(x))+x
def emitrow(P):
 P=tuple(P)
 if not P or P!=tuple(sorted(P))or len({w for w,n in P})!=len(P)or any(type(w)!=bytes or not w or type(n)!=int or n<=0 for w,n in P):raise ValueError('proper spelling row')
 g=reduce(gcd,(n for w,n in P));return tuple((w,n//g)for w,n in P)
def gatecanon(q):
 if type(q.trigger)!=bytes or q.selector not in(WHOLE,SUFFIX,DELIMITER)or q.mode not in range(5)or type(q.k)!=int or type(q.v)!=int or q.k<1 or not 0<q.v<1<<q.k:raise ValueError('causal gate')
 if q.selector==WHOLE and q.arg is not None or q.selector==SUFFIX and (type(q.arg)!=int or q.arg<=0) or q.selector==DELIMITER and (type(q.arg)!=bytes or not q.arg):raise ValueError('selector')
 k=q.k;v=q.v
 while v%2==0:k-=1;v//=2
 return replace(q,k=k,v=v)
def validate(M):
 if M is None:return None
 C=len(M.op.symbols)
 if C<2 or len(M.emit)!=C or any(type(s)!=bytes or not s for s in M.op.symbols):raise ValueError('raw alphabet')
 O=bc.unpack(M.op.wire())
 E=tuple(emitrow(r)for r in M.emit)
 L=tuple(M.lex)
 if L!=tuple(sorted(L))or len({w for w,v in L})!=len(L)or any(type(w)!=bytes or not w or len(v)!=C or any(type(t)!=int or t<0 for t in v)or sum(v)<=0 for w,v in L):raise ValueError('learned raw lexicon')
 if type(M.skip)!=int or M.skip<=0 or any(type(b)!=int or not 0<=b<256 or type(t)!=int or t<=0 for b,t in M.skip_rows)or tuple(sorted(M.skip_rows))!=M.skip_rows or len({b for b,t in M.skip_rows})!=len(M.skip_rows):raise ValueError('positive skip')
 S=tuple((b,t)for b,t in M.skip_rows if t!=M.skip)
 G=tuple(sorted(map(gatecanon,M.gates),key=lambda g:g.trigger))
 if len({q.trigger for q in G})!=len(G):raise ValueError('gate key')
 return RBC(O,L,E,M.skip,S,G)
def pack(M):
 M=validate(M)
 if M is None or not M.gates:return b''
 w=bytearray(b'RBC1'+encbytes(M.op.wire()));C=len(M.op.symbols)
 for c,P in enumerate(M.emit):
  if P==((M.op.symbols[c],1),):w+=b'\0';continue
  w+=b'\1'+uv(len(P))
  for a,n in P:w+=encbytes(a)+uv(n)
 w+=uv(len(M.lex))
 for a,V in M.lex:
  A=tuple((c,n)for c,n in enumerate(V)if n);w+=encbytes(a)+uv(len(A))
  for c,n in A:w+=uv(c)+uv(n)
 w+=uv(M.skip)+uv(len(M.skip_rows))
 for x,t in M.skip_rows:w+=bytes([x])+uv(t)
 w+=uv(len(M.gates))
 for q in M.gates:
  w+=encbytes(q.trigger)+bytes([q.selector,q.mode])+uv(q.k)+uv(q.v)
  if q.selector==SUFFIX:w+=uv(q.arg)
  if q.selector==DELIMITER:w+=encbytes(q.arg)
 return bytes(w)
def unpack(w):
 if not w:return None
 if w[:4]!=b'RBC1':raise ValueError('RBC magic')
 i=4
 def u():
  nonlocal i
  a,i=readuv(w,i);return a
 def take(n):
  nonlocal i
  if n<0 or n>len(w)-i:raise ValueError('RBC truncated')
  a=w[i:i+n];i+=n;return a
 def b():return take(1)[0]
 def raw():return take(u())
 def count():
  n=u()
  if n>len(w):raise ValueError('record count')
  return n
 O=bc.unpack(raw());C=len(O.symbols);E=[];L=[]
 for c in range(C):
  tag=b()
  if tag==0:P=((O.symbols[c],1),)
  elif tag==1:P=tuple((raw(),u())for _ in range(count()))
  else:raise ValueError('emitter tag')
  E.append(P)
 for _ in range(count()):
  a=raw();V=[0]*C
  for _ in range(count()):
   c,n=u(),u()
   if c>=C or V[c]or not n:raise ValueError('lex ticket')
   V[c]=n
  L.append((a,tuple(V)))
 S=u();R=tuple((b(),u())for _ in range(count()));Q=[]
 for _ in range(count()):
  a=raw();sel=b();mode=b();k=u();v=u()
  p=u()if sel==SUFFIX else raw()if sel==DELIMITER else None
  Q.append(Gate(a,sel,p,mode,k,v))
 M=validate(RBC(O,tuple(L),tuple(E),S,R,tuple(Q)))
 if i!=len(w)or pack(M)!=w:raise ValueError('noncanonical RBC')
 return M

class Unresolved(RuntimeError):pass
class Budget:
 def __init__(self,deadline=None,work_cap=None):self.deadline=deadline;self.cap=work_cap;self.work=0
 def add(self,n=1):
  if n<0:raise ValueError('work')
  if self.cap is not None and self.work+n>self.cap or self.deadline is not None and perf_counter()>=self.deadline:raise Unresolved('parser/renewal resource')
  self.work+=n
def cat(l):
 if l<1:raise ValueError('nonempty tree')
 return comb(2*l-2,l-1)//l

class ExpressionBank(DescriptorDAG):
 """General positive shared expression DAG, no observed target classes.
 Subclass reuses exact scalar hash-cons. Arbitrary mixed token lengths.
 Optional native expression-only consumer (H=0 observations ABI).
 """
 def __init__(self,C,budget):
  self.C=C;self.keys=[];self.index={};self.W=[];self.roots={};self.words={};self.budget=budget
  self.check=lambda:budget.add(0);self.events=0;self.outcomes=()
 def intern(self,kind,T):
  j,g=super().intern(kind,T)
  if len(self.W)<len(self.keys):
   k,A=self.keys[-1]
   if k==0:W=sum(n for a,b,n in A)
   elif k==2:W=sum(n*self.W[a]for a,b,n in A)
   else:W=sum(n*self.W[a]*self.W[b]for a,b,n in A)
   self.W.append(W)
  return j,g
 def mixture(self,V):
  return self.intern(0,Counter({(c,NIL32):n for c,n in enumerate(V)if n}))
 def finalize(self):
  N=[];E=[]
  if len(self.keys)>=NIL32:raise NativeRefusal('raw expression node width')
  for k,A in self.keys:
   if any(n>NIL64 for a,b,n in A):raise NativeRefusal('raw expression multiplicity; exact reference')
   N.append((len(E),len(A),k,0));E.extend(A)
  self.nodes=np.array(N,dtype=ND);self.terms=np.array(E,dtype=ET);self.obs=np.empty(0,dtype=OB)
  self.stats=dict(unique_nodes=len(N),terms=len(E),roots=len(set(self.roots.values())),target_observations=0,
                  arrays_bytes=self.nodes.nbytes+self.terms.nbytes)
  return self
 def compile(self,M,x,mode):
  key=(mode,x)
  if key in self.roots:return self.roots[key]
  if mode==PRIOR or not x or not M.lex:
   r=self.leaf(self.C)[0];self.roots[key]=r;return r
  C=self.C;n=len(x);S=[1];sk=dict(M.skip_rows);step=[sk.get(b,M.skip)for b in x]
  for b in step:S.append(S[-1]*b)
  matches=[[]for _ in range(n)];Z=[0]*(n+1);Z[0]=1
  for i in range(n):
   self.budget.add(len(M.lex)+1);Z[i+1]+=Z[i]*step[i]
   for a,V in M.lex:
    if x.startswith(a,i):
     j=i+len(a);u=sum(V);matches[i].append((j,V,u));Z[j]+=Z[i]*u
  total=Z[n];assert total>0
  # Every raw segmentation has a unique sequence of nonoverlapping
  # lexical arcs, with skips before/between/after. Empty = base.
  if mode==FIRST or mode==LAST:
   R=[0]*(C+1);R[C]=S[n]
   W=[0]*(n+1);W[n]=1
   if mode==FIRST:
    for i in range(n-1,-1,-1):
     W[i]=step[i]*W[i+1]+sum(u*W[j]for j,V,u in matches[i])
    assert W[0]==total
   for i,A in enumerate(matches):
    for j,V,u in A:
     q=S[i]*W[j]if mode==FIRST else Z[i]*(S[n]//S[j])
     for y,v in enumerate(V):R[y]+=q*v
   assert sum(R)==total
   q,g=self.mixture(R)
  elif mode==MEAN:
   # Count-weighted label sum over every path at each latent length.
   D=[{}for _ in range(n+1)];D[0][0]=(1,[0]*C)
   def add(j,l,w,V):
    a,B=D[j].get(l,(0,[0]*C));D[j][l]=(a+w,[x+y for x,y in zip(B,V)])
   for i in range(n):
    for l,(a,V)in D[i].items():
     self.budget.add(1+len(matches[i]));add(i+1,l,a*step[i],[x*step[i]for x in V])
     for j,R,u in matches[i]:add(j,l+1,a*u,[x*u+a*y for x,y in zip(V,R)])
   assert sum(a for a,V in D[n].values())==total
   den=lcm(*(l for l in D[n]if l))if any(D[n])else 1
   R=[0]*(C+1);R[C]=D[n][0][0]*den
   for l,(a,V)in D[n].items():
    if l:
     assert sum(V)==l*a
     for y,v in enumerate(V):R[y]+=v*(den//l)
   assert sum(R)==den*total;q,g=self.mixture(R);total*=den
  elif mode==COMPOSE:
   # Effective labeled edge from PREVIOUS selected endpoint p to end j
   # of next lexeme, including all leading skips p..i. No epsilon
   # ambiguity in the binary composition tree over these labeled edges.
   A=defaultdict(lambda:[0]*C)
   for i,X in enumerate(matches):
    for j,V,u in X:
     for p in range(i+1):
      self.budget.add(C);w=S[i]//S[p];row=A[p,j]
      for c,v in enumerate(V):row[c]+=w*v
   D=defaultdict(dict)
   for (p,j),V in A.items():D[p,j][1]=self.mixture(V)
   # All binary brackets over variable latent token count, no arbitrary
   # max-depth/beam. Count index prevents Catalan length bias.
   for width in range(2,n+1):
    for p in range(n-width+1):
     j=p+width;T=defaultdict(list)
     self.budget.add(1)
     for k in range(p+1,j):
      for a,X in D.get((p,k),{}).items():
       for b,Y in D.get((k,j),{}).items():
        self.budget.add();T[a+b].append((X,Y,1))
     for l,V in T.items():D[p,j][l]=self.combine(1,V)
   L={l for j in range(1,n+1)for l in D.get((0,j),{})}
   den=lcm(*(cat(l)for l in L))if L else 1
   terms=[(self.leaf(C),S[n]*den)]
   for j in range(1,n+1):
    for l,V in D.get((0,j),{}).items():terms.append((V,(S[n]//S[j])*(den//cat(l))))
   q,g=self.combine(2,terms);total*=den
  else:raise ValueError('parser mode')
  if self.W[q]*g!=total:raise ArithmeticError('raw latent parse mass / uniform Catalan')
  self.roots[key]=q;return q
 def vectors(self,op):
  """Exact arbitrary Fraction reference, same generic positive DAG.
  Native shared integer chart can consume this expression bank when
  admitted; code/likelihood never depends on approximate parsing.
  """
  C=self.C;B=tuple(op.base);V=[];rules=tuple((divmod(p,C),tuple(op.law_id(p)))for p in sorted(set(op.inline)|set(op.refs)))
  for k,A in self.keys:
   self.budget.add(max(1,len(A))*C*(1+len(rules)if k==1 else 1))
   z=[F(0)]*C
   if k==0:
    for a,b,n in A:
     if a<C:z[a]+=n
     else:
      for y,v in enumerate(B):z[y]+=n*v
   elif k==2:
    for a,b,n in A:
     for y,v in enumerate(V[a]):z[y]+=n*v
   else:
    # Shared row-correction contraction over all ordered split terms.
    mass=sum(n*sum(V[a])*sum(V[b])for a,b,n in A)
    z=[mass*v for v in B]
    for (x,w),R in rules:
     h=sum(n*V[a][x]*V[b][w]for a,b,n in A)
     if h:
      for y,v in enumerate(R):z[y]+=h*(v-B[y])
   if min(z)<0 or sum(z)!=self.W[len(V)]:raise ArithmeticError('proper expression mass')
   V.append(tuple(z))
  return tuple(V)
 def evaluate(self,op):
  V=self.vectors(op)
  return {key:tuple(v/self.W[j]for v in V[j])for key,j in self.roots.items()}
 def expected_operations(self,op,root_counts):
  # Exact weighted inside/outside from raw-renewal posterior class mass,
  # not gold labels. Structural weights normalize arbitrary length sums.
  C=self.C;V=self.vectors(op);Q=[tuple(v/w for v in P)for P,w in zip(V,self.W)]
  A=[[F(0)]*C for _ in Q];R={}
  for (key,y),n in root_counts.items():
   j=self.roots[key]
   if n:
    if Q[j][y]<=0:raise ArithmeticError('positive posterior class support')
    A[j][y]+=n/Q[j][y]
  K=tuple(tuple(tuple(op.law(a,b))for b in range(C))for a in range(C))
  for j in range(len(Q)-1,-1,-1):
   self.budget.add();kind,T=self.keys[j];ell=A[j]
   if kind==0 or not any(ell):continue
   if kind==2:
    for a,b,m in T:
     w=F(m*self.W[a],self.W[j])
     for y,v in enumerate(ell):A[a][y]+=w*v
    continue
   P=[[sum(v*r for v,r in zip(ell,K[a][b]))for b in range(C)]for a in range(C)]
   for a,b,m in T:
    self.budget.add(C*C*C);w=F(m*self.W[a]*self.W[b],self.W[j])
    for x in range(C):
     for z in range(C):
      A[a][x]+=w*Q[b][z]*P[x][z];A[b][z]+=w*Q[a][x]*P[x][z]
      q=w*Q[a][x]*Q[b][z]
      if q:
       h=R.setdefault((x,z),[F(0)]*C)
       for y,v in enumerate(K[x][z]):h[y]+=q*ell[y]*v
  return {p:tuple(V)for p,V in R.items()}

def select_bounds(M,raw,t):
 # Longest exact causal suffix, highest priority. Invalid selected
 # source -> ordinary base (not silently another gate). Trigger excluded.
 for i,q in sorted(enumerate(M.gates),key=lambda x:(-len(x[1].trigger),x[1].trigger)):
  if not raw.endswith(q.trigger,0,t):continue
  h=t-len(q.trigger)
  if q.selector==WHOLE:a=0
  elif q.selector==SUFFIX:
   if h<q.arg:return None
   a=h-q.arg
  else:
   a=raw.rfind(q.arg,0,h)
   if a<0:return None
   a+=len(q.arg)
  return i,q.g,q.mode,a,h
 return None
def select(M,raw,t):
 r=select_bounds(M,raw,t)
 if r is None:return None
 i,g,mode,a,h=r;return i,g,(mode,b'' if mode==PRIOR else raw[a:h])
def spellings(M):
 return tuple(tuple((w,F(n,sum(t for s,t in P)))for w,n in P)for P in M.emit)
def emitter(P,Q):
 A=defaultdict(F)
 for q,R in zip(Q,P):
  for w,v in R:A[w]+=q*v
 if sum(A.values())!=1:raise ArithmeticError('proper native spelling')
 return dict(A)

@dataclass(frozen=True)
class RawDoc:
 raw:bytes
 base:tuple # exact positive actual observed byte conditionals from fixed base
 count:int=1
def docs_check(docs):
 D=tuple(docs)
 if any(type(d.raw)!=bytes or len(d.raw)!=len(d.base)or any(not 0<F(p)<1 for p in d.base)or type(d.count)!=int or d.count<=0 for d in D):raise ValueError('raw base ledger')
 return tuple(RawDoc(d.raw,tuple(map(F,d.base)),d.count)for d in D)

@dataclass(frozen=True)
class Offer:
 end:int
 censored:bool
 label:int
 spelling:bytes
 prior:F # emission ticket / actual consumed base product, parser mass separate
@dataclass(frozen=True)
class Activation:
 gate:object
 g:F
 key:object
 offers:tuple

class Prepared:
 """Immutable causal activations/observed support; changing ONLY op
 rows/base prior leaves this parser lattice valid (alphabet fixed).
 """
 def __init__(self,M,docs,budget):
  self.docs=docs_check(docs);self.budget=budget;self.M=M;self.bank=None;self.A=[];self.active=0;self.scored=0
  if M is None:return
  C=len(M.op.symbols);self.bank=ExpressionBank(C,budget);P=spellings(M)
  for d in self.docs:
   Z=[];raw=d.raw;n=len(raw)
   for t in range(n):
    budget.add(len(M.gates)+1);r=select_bounds(M,raw,t)
    if r is None:Z.append(Activation(None,F(0),None,()));continue
    i,g,mode,a,h=r;self.active+=1;O=[];D={}
    # Teacher support check: don't build parser if no matching native
    # cylinder, but still pay (1-g) on ordinary emission.
    for y,R in enumerate(P):
     for w,v in R:
      budget.add();k=min(len(w),n-t)
      if not raw.startswith(w[:k],t):continue
      end=t+k
      if k not in D:D[k]=F(1)/prod(d.base[t:end],start=F(1))
      O.append(Offer(end,k<len(w),y,w,v*D[k]))
    key=(mode,b'' if mode==PRIOR else raw[a:h])if O else None
    if O:self.bank.compile(M,key[1],key[0]);self.scored+=1
    Z.append(Activation(i,g,key,tuple(O)))
   self.A.append(tuple(Z))
 def compatible(self,M):
  if self.M is None or M is None:return self.M is M
  return (self.M.op.symbols,self.M.lex,self.M.emit,self.M.skip,self.M.skip_rows,self.M.gates)==(M.op.symbols,M.lex,M.emit,M.skip,M.skip_rows,M.gates)
 def score(self,M,posterior=False,law_consumer=None):
  if not self.compatible(M):raise ValueError('changed causal activation/lex/emit requires recompile')
  if M is None:return (F(1),)*len(self.docs),dict(status='base OFF')
  Q=self.bank.evaluate(M.op)if law_consumer is None else law_consumer(self.bank,M.op)
  if set(Q)!=set(self.bank.roots)or any(len(v)!=len(M.op.symbols)or min(v)<0 or sum(v)!=1 for v in Q.values()):raise ValueError('proper class law consumer')
  V=[];G=defaultdict(lambda:[F(0),F(0)]);E=Counter();W=Counter();ordinary=[]
  for d,A in zip(self.docs,self.A):
   n=len(A);B=[F(0)]*(n+1);B[n]=F(1);P=[]
   for a in A:
    P.append(tuple((o,a.g*Q[a.key][o.label]*o.prior)for o in a.offers))
   for t in range(n-1,-1,-1):
    self.budget.add(1+len(P[t]));a=A[t];B[t]=(1-a.g)*B[t+1]+sum(w*(1 if o.censored else B[o.end])for o,w in P[t])
   Z=B[0];assert Z>0;V.append(Z)
   if not posterior:continue
   alpha=[F(0)]*(n+1);alpha[0]=F(1);censored=F(0);coverage=F(0);base=[]
   for t,a in enumerate(A):
    self.budget.add(1+len(P[t]));w=alpha[t]*(1-a.g);alpha[t+1]+=w;z=w*B[t+1]/Z;coverage+=z;base.append(z)
    if a.gate is not None:G[a.gate][0]+=d.count*z
    for o,h in P[t]:
     k=alpha[t]*h
     if o.censored:censored+=k;p=k/Z
     else:alpha[o.end]+=k;p=k*B[o.end]/Z
     G[a.gate][1]+=d.count*p;E[a.key,o.label]+=d.count*p;W[o.label,o.spelling]+=d.count*p
     coverage+=p*(o.end-t)
   if alpha[n]+censored!=Z or coverage!=n:raise ArithmeticError('renewal complete/censored posterior')
   ordinary.append(tuple(base))
  st=dict(status='complete exact raw renewal',documents=len(self.docs),active_starts=self.active,parser_starts=self.scored,
     roots=len(set(self.bank.roots.values())),nodes=len(self.bank.keys),named_work=self.budget.work)
  if posterior:st.update(gate_counts=dict(G),class_counts=dict(E),spelling_counts=dict(W),ordinary_posterior=tuple(ordinary))
  return tuple(V),st

def factorbag(M,D,V):
 A=Counter({2:-8*len(pack(M))})
 for d,v in zip(D,V):A[v.numerator]+=d.count;A[v.denominator]-=d.count
 return canonical(A.items())
def paid(M,docs,budget=None,posterior=False,law_consumer=None):
 budget=Budget()if budget is None else budget;M=unpack(pack(M));P=Prepared(M,docs,budget)
 V,s=P.score(M,posterior,law_consumer);return factorbag(M,P.docs,V),s

class Decoder:
 """Proper all-byte causal renewal. Pending suffixes deterministic and
 merge by equal future raw suffix, independent of hidden source label.
 Base must implement reset(), vector()->all256 exact positive probabilities,
 observe(byte). No label/gold word supplied at generation.
 """
 def __init__(self,wire,base,work_cap=None):
  self.M=unpack(wire);self.B=base;self.cap=work_cap;self.reset()
 def reset(self):
  self.B.reset();self.raw=bytearray();self.b=F(1);self.pending={};self.cache=None
 def predict(self):
  if self.cache is not None:return self.cache[0]
  p=tuple(map(F,self.B.vector()))
  if len(p)!=256 or min(p)<=0 or sum(p)!=1:raise ValueError('proper positive raw base')
  start=F(0);S={}
  if self.M is not None:
   r=select(self.M,bytes(self.raw),len(self.raw))
   if r is not None:
    i,start,key=r;B=ExpressionBank(len(self.M.op.symbols),Budget(work_cap=self.cap));B.compile(self.M,key[1],key[0])
    S=emitter(spellings(self.M),B.evaluate(self.M.op)[key])
  ordinary=tuple(self.b*(1-start)*v for v in p);R=defaultdict(F,self.pending);q=list(ordinary)
  for w,v in S.items():R[w]+=self.b*start*v
  for w,v in R.items():q[w[0]]+=v
  if min(q)<=0 or sum(q)!=1:raise ArithmeticError('proper raw prediction')
  self.cache=(tuple(q),ordinary,R);return self.cache[0]
 def observe(self,y):
  if type(y)!=int or not 0<=y<256:raise ValueError('raw byte')
  p=self.predict()[y];_,o,R=self.cache;b=o[y];S=defaultdict(F)
  for w,v in R.items():
   if w[0]==y:
    if len(w)==1:b+=v
    else:S[w[1:]]+=v
  self.b=b/p;self.pending={w:v/p for w,v in S.items()if v};assert self.b+sum(self.pending.values())==1
  self.B.observe(y);self.raw.append(y);self.cache=None

def choose(inc,offers,docs,*,byte_cap,deadline=None,work_cap=None):
 """Strict full raw+wire coordinate/joint finite menu selection. All
 candidates portable decoded; no gold or approximation. Resource omissions
 unresolved. Reuse immutable lattice only when causal law same.
 """
 t=perf_counter();B=Budget(deadline,work_cap);D=docs_check(docs);inc=unpack(pack(inc))
 try:
  P=Prepared(inc,D,B);V,s=P.score(inc);best=factorbag(inc,D,V)
 except Unresolved:return inc,dict(status='unresolved incumbent score',scored=0,work=B.work,seconds=perf_counter()-t)
 n=0;updates=[];complete=True
 if len(pack(inc))>byte_cap:raise ValueError('incumbent cap')
 for C in offers:
  if deadline is not None and perf_counter()>=deadline:complete=False;break
  w=pack(C)
  if len(w)>byte_cap:continue
  X=unpack(w)
  try:
   Q=P if P.compatible(X)else Prepared(X,D,B)
   V,st=Q.score(X);f=factorbag(X,D,V);sg,_=compare(f,best,deadline)
  except Unresolved:complete=False;break
  n+=1
  if sg is None:complete=False;break
  if sg>0:
   # Actual decoded full observed raw score is already f; retain only
   # strict paid improvements, never use target-label class predictions.
   inc=X;best=f;P=Q;updates.append(dict(bytes=len(w),scored=n,law=st))
 if deadline is not None and perf_counter()>=deadline:complete=False
 return inc,dict(status='complete offered strict search'if complete else'unresolved offers/resources',scored=n,updates=updates,
    paid_factors=best,work=B.work,seconds=perf_counter()-t)

class NativeExpression:
 """Optional no-target expression-only native consumer.
 Runtime reference chart may change after any evaluated op law; this
 cache update is NOT a learned-model acceptance. Caller charges full
 preparation/replay/export. Wider unsupported route exact fallback.
 """
 def __init__(self,lib,memory,common_k=None,allow_exact=True):
  self.N=lib if isinstance(lib,NativeLib)else NativeLib(lib);self.memory=memory;self.common_k=common_k;self.allow_exact=allow_exact
  self.L=None;self.bank=None;self.opwire=None;self.stats=[]
 def close(self):
  if self.L is not None:self.L.close();self.L=None
 def __del__(self):
  try:self.close()
  except Exception:pass
 def width(self,op):
  d=sum(bc.reduced(op.base));k=0;C=len(op.symbols)
  for p in set(op.inline)|set(op.refs):
   for q in op.law_id(p):
    den=(q*d).denominator
    if den&(den-1):raise NativeRefusal('non-dyadic common factor')
    k=max(k,den.bit_length()-1)
  return k if self.common_k is None else max(k,self.common_k)
 def __call__(self,bank,op):
  if not bank.roots:return {}
  t=perf_counter()
  try:
   k=self.width(op);wire=op.wire()
   if self.L is None or self.bank is not bank or k>self.L.k or tuple(bc.reduced(op.base))!=self.L.B or op.symbols!=self.L.symbols:
    self.close();bank.finalize()
    A=LawAdapter(lambda m:m.wire(),bc.unpack,lambda m:(divmod(p,len(m.symbols))for p in sorted(set(m.inline)|set(m.refs))))
    self.L=GroupedNative(self.N,bank,op,common_k=k,memory=self.memory,
         deadline=bank.budget.deadline,adapter=A)
    ok,s=self.L.run(op,candidate=False,deadline=bank.budget.deadline)
    if not ok:raise NativeRefusal('native expression initial unresolved')
    self.bank=bank;self.opwire=wire;Q,e=self.L.laws()
   elif wire==self.opwire:
    Q,e=self.L.laws();s=dict(status='cached expression law')
   else:
    ok,s=self.L.run(op,candidate=True,deadline=bank.budget.deadline)
    if not ok:raise NativeRefusal('native expression all-use unresolved')
    Q,e=self.L.laws(True);self.L.commit();self.opwire=wire
   self.stats.append(dict(route='native exact unlabelled expressions',run=s,export=e,seconds=perf_counter()-t))
   return Q
  except (NativeRefusal,MemoryError):
   self.close()
   if not self.allow_exact:raise Unresolved('native expression route')
   Q=bank.evaluate(op);self.stats.append(dict(route='exact Fraction expression fallback',seconds=perf_counter()-t));return Q

def substring_bank(docs,byte_cap,deadline=None,record_cap=None):
 """Raw-only candidate atoms/anchors/lexemes. Every explicitly stored
 substring fits actual code cap; budget omissions honest. Ranking by
 repeated raw byte coverage per literal payload is proposal ONLY.
 """
 t=perf_counter();D=docs_check(docs);C=Counter();complete=True
 for d in D:
  for i in range(len(d.raw)):
   if deadline is not None and perf_counter()>=deadline:complete=False;break
   for j in range(i+1,min(len(d.raw),i+byte_cap)+1):
    w=d.raw[i:j]
    if w not in C and record_cap is not None and len(C)>=record_cap:complete=False;break
    C[w]+=d.count
   if not complete:break
  if not complete:break
 R=tuple(sorted(C,key=lambda w:(-F(C[w]*len(w),len(w)+len(uv(len(w)))),len(w),w)))
 return R,C,dict(status='complete raw candidate bank'if complete else'partial raw candidate bank',records=len(C),seconds=perf_counter()-t)
def causal_triggers(docs,atoms,byte_cap):
 # Training may inspect actual next raw substrings to PROPOSE gates.
 # Deployed gate itself sees only stored prior suffix. For a single
 # newborn gate, trigger with no matching native cylinder cannot help.
 H=Counter();end=defaultdict(int)
 for d in docs:
  for t in range(len(d.raw)):
   if not any(d.raw.startswith(w[:min(len(w),len(d.raw)-t)],t)for w in atoms):continue
   for l in range(min(byte_cap,t)+1):
    a=d.raw[t-l:t];H[a]+=d.count;end[a]=max(end[a],t-l)
 return tuple(sorted(H,key=lambda s:(-H[s],len(s),s))),end
def raw_library(docs,atoms):
 S=tuple(sorted(set(atoms)))
 if len(S)<2 or any(not w for w in S):raise ValueError('raw candidate alphabet')
 N=[1]*len(S)
 for d in docs:
  for t in range(len(d.raw)):
   for c,w in enumerate(S):
    if d.raw.startswith(w,t):N[c]+=d.count
 if min(N)<=1:raise ValueError('seed spelling must occur in raw evidence')
 B=tuple(F(n,sum(N))for n in N);op=bc.Model(S,B,(),{},{});C=len(S)
 L=tuple((w,tuple(int(y==c)for y in range(C)))for c,w in enumerate(S))
 return RBC(op,L,default_emit(op))
def seed_candidates(docs,atoms,gate_widths,byte_cap,*,modes=range(5),trigger_bytes=None,
                    include_delimiters=(),joint_ops=None,deadline=None):
 """One finite raw-derived architecture menu, not all possible grammars.
 Alphabet atoms from raw substring bank; trigger suffixes all support,
 selectors all available suffix lengths + whole + offered delimiters.
 Optional simultaneous operation births (not blocked by single moves).
 Widths are caller's offered low-bit grids, not assumed final arithmetic.
 """
 D=docs_check(docs);M=raw_library(D,atoms)
 T,H=causal_triggers(D,M.op.symbols,byte_cap if trigger_bytes is None else min(byte_cap,trigger_bytes))
 for a in T:
  sel=((WHOLE,None),)+tuple((SUFFIX,l)for l in range(1,H[a]+1))+tuple((DELIMITER,d)for d in include_delimiters)
  for s,v in sel:
   for k in gate_widths:
    for f in range(1,1<<k,2): # primitive dyadic positive <1
     for mode in modes:
      if deadline is not None and perf_counter()>=deadline:return
      X=replace(M,gates=(Gate(a,s,v,mode,k,f),));yield X
      if mode==COMPOSE and joint_ops is not None:
       for O in joint_ops(X.op):yield replace(X,op=O)
def gate_moves(M,counts,widths):
 for i,q in enumerate(M.gates):
  a,b=counts.get(i,(F(0),F(0)));n=a+b
  yield replace(M,gates=M.gates[:i]+M.gates[i+1:])
  if not n:continue
  for k in widths:
   D=1<<k;z=b*D/n;u=z.numerator//z.denominator
   for v in sorted({max(1,min(D-1,u)),max(1,min(D-1,u+1))}):
    G=M.gates[:i]+(replace(q,k=k,v=v),)+M.gates[i+1:];yield replace(M,gates=G)
def lexical_moves(M,atoms,tickets=(1,)):
 C=len(M.op.symbols);L=dict(M.lex)
 for w in atoms:
  if w in L:
   yield replace(M,lex=tuple(sorted((a,v)for a,v in L.items()if a!=w)))
  for y in range(C):
   for n in tickets:
    if type(n)!=int or n<=0:raise ValueError('offered positive lexical ticket')
    V=tuple(n*int(c==y)for c in range(C))
    if L.get(w)!=V:
     D=dict(L);D[w]=V;yield replace(M,lex=tuple(sorted(D.items())))
def operation_moves(M,counts,widths):
 """Shared semantics proposals from exact RAW posterior expected uses.
 Sparse/dense row menus; float rank only for joint proposal. Actual
 full raw+wire strict score accepts, no EM auxiliary treated as truth.
 """
 from math import log
 O=M.op;C=len(O.symbols);B=O.base;J=dict(O.inline);R=dict(O.refs)
 def changed(pair,q):
  p=pair[0]*C+pair[1];I=dict(J);A=dict(R);I.pop(p,None);A.pop(p,None)
  if q!=B:I[p]=q
  return bc.Model(O.symbols,B,O.entries,I,A)
 joint={};acts=[]
 for pair,E in sorted(counts.items()):
  n=sum(E)
  if not n:continue
  old=O.law(*pair);options={B,old}
  for k in widths:
   D=1<<k
   for y,e in enumerate(E):
    g=(e/n-B[y])/(1-B[y])
    if g<=0:continue
    z=g*D;u=z.numerator//z.denominator
    for v in {max(1,min(D-1,u)),max(1,min(D-1,u+1))}:
     options.add(bc.row_law(B,bc.SPK,k,(y,v)))
   if D>=C:
    # Positive proper ticket proposal by largest remainder to the
    # empirical expected proportions after reserving one each.
    t=[1]*C;V=[e*(D-C)/n for e in E]
    for i,v in enumerate(V):t[i]+=v.numerator//v.denominator
    left=D-sum(t)
    for i in sorted(range(C),key=lambda i:(-(V[i]-int(V[i])),i))[:left]:t[i]+=1
    options.add(tuple(F(v,D)for v in t))
  def aux(q):return sum(float(e/n)*(log(v.numerator)-log(v.denominator))for e,v in zip(E,q)if e)
  q=max(options,key=lambda q:(aux(q),tuple(q)))
  if q!=old:joint[pair]=q
  for r in sorted(options):
   if r!=old:acts.append(replace(M,op=changed(pair,r)))
 if joint:
  I=dict(J);A=dict(R)
  for (x,y),q in joint.items():
   p=x*C+y;I.pop(p,None);A.pop(p,None)
   if q!=B:I[p]=q
  yield replace(M,op=bc.Model(O.symbols,B,O.entries,I,A))
 yield from acts
def raw_fit(docs,atoms,*,byte_cap,gate_widths,op_widths,deadline,work_cap=None,
            trigger_bytes=None,lexical_atoms=(),lexical_tickets=(1,),joint_ops=None):
 """Finite offered raw-only learner. Start from OFF, try raw-derived
 joint seed/fixed law variants; then posterior-driven all-use operations,
 gate edits and lexical map edits. No externally assigned relation words.
 Strict actual paid acceptance, no claim exhaustive grammar optimum.
 """
 t=perf_counter();D=docs_check(docs);M,s=choose(None,seed_candidates(D,atoms,gate_widths,byte_cap,
   trigger_bytes=trigger_bytes,joint_ops=joint_ops,deadline=deadline),D,byte_cap=byte_cap,deadline=deadline,work_cap=work_cap)
 logs=[dict(stage='seed',**s)];used=s.get('work',0)
 while M is not None and perf_counter()<deadline and (work_cap is None or used<work_cap):
  rem=None if work_cap is None else work_cap-used;B=Budget(deadline,rem)
  try:
   P=Prepared(M,D,B);V,q=P.score(M,True);E=P.bank.expected_operations(M.op,q['class_counts'])
  except Unresolved:logs.append(dict(stage='posterior',status='unresolved'));used+=B.work;break
  used+=B.work
  from itertools import chain
  offers=chain(operation_moves(M,E,op_widths),gate_moves(M,q['gate_counts'],gate_widths),lexical_moves(M,lexical_atoms,lexical_tickets))
  X,z=choose(M,offers,D,byte_cap=byte_cap,deadline=deadline,work_cap=None if work_cap is None else max(0,work_cap-used))
  logs.append(dict(stage='raw posterior+coordinate/joint',expected_operation_mass=sum(sum(e)for e in E.values()),**z));used+=z.get('work',0)
  if pack(X)==pack(M):break
  M=X
 return M,dict(status='finite offered raw learner result',stages=logs,work=used,seconds=perf_counter()-t,wire_bytes=len(pack(M)))

def composition_reserve(M,x,budget):
 """Exact K-independent mass of empty/one-token paths and ≥2 route.
 No expensive compositional chart, no gold relationship labels.
 """
 C=len(M.op.symbols);n=len(x);sk=dict(M.skip_rows);step=[sk.get(b,M.skip)for b in x];S=[1]
 for b in step:S.append(S[-1]*b)
 Z=[0]*(n+1);Z[0]=1;R=[0]*C
 for i in range(n):
  budget.add(len(M.lex)+1);Z[i+1]+=Z[i]*step[i]
  for w,V in M.lex:
   if x.startswith(w,i):
    j=i+len(w);Z[j]+=Z[i]*sum(V);q=S[i]*(S[n]//S[j])
    for y,v in enumerate(V):R[y]+=q*v
 total=Z[n];one=sum(R);empty=S[n];two=total-one-empty
 if two<0:raise ArithmeticError('latent length partition')
 u=tuple((empty*b+r)/total for b,r in zip(M.op.base,R));beta=F(two,total)
 assert sum(u)+beta==1;return u,beta

def oracle_composition_bound(M,docs,budget=None):
 """Whole raw likelihood upper over ALL proper composition row laws
 with FIXED lexical/parser/gate/spellings/base. For each observed complete
 or strict censored native event independently maximize unknown ≥2
 class remainder. Positive renewal DP upper, not executable oracle.
 Actual minimum wire = no learned BCD rows for fixed other fields.
 """
 t=perf_counter();M=unpack(pack(M));D=docs_check(docs);B=Budget()if budget is None else budget
 if M is None:return (),dict(status='OFF')
 C=len(M.op.symbols);P=spellings(M);memo={};bank=ExpressionBank(C,B);V=[];active=matching=multitoken=0;betas=F(0)
 for d in D:
  raw=d.raw;n=len(raw);A=[]
  for t0 in range(n):
   B.add(len(M.gates)+1);r=select_bounds(M,raw,t0)
   if r is None:A.append((F(0),()));continue
   gi,g,mode,a,h=r;active+=d.count;H={}
   # All complete/censored spellings with same observed event aggregated
   # BEFORE class maximum (especially strict final prefix cylinder).
   for y,R in enumerate(P):
    for w,p in R:
     B.add();k=min(len(w),n-t0)
     if raw.startswith(w[:k],t0):
      v=H.setdefault((t0+k,k<len(w)),[F(0)]*C);v[y]+=p
   O=[]
   if H:
    matching+=d.count;key=(mode,b''if mode==PRIOR else raw[a:h])
    if key not in memo:
     if mode==COMPOSE:memo[key]=composition_reserve(M,key[1],B)
     else:
      bank.compile(M,key[1],mode);memo[key]=(bank.evaluate(M.op)[key],F(0))
    u,beta=memo[key];betas+=d.count*beta;multitoken+=d.count*int(bool(beta))
    for (end,censored),R in H.items():
     hi=sum(x*y for x,y in zip(u,R))+beta*max(R)
     if hi>1:raise ArithmeticError('event mass upper')
     O.append((end,censored,g*hi/prod(d.base[t0:end],start=F(1))))
   A.append((g,tuple(O)))
  Q=[F(0)]*(n+1);Q[n]=F(1)
  for i in range(n-1,-1,-1):
   g,R=A[i];Q[i]=(1-g)*Q[i+1]+sum(w*(1 if c else Q[end])for end,c,w in R)
  V.append(Q[0])
 O=bc.Model(M.op.symbols,M.op.base,(),{},{});minwire=len(pack(replace(M,op=O)))
 R=Counter({2:-8*minwire})
 for d,v in zip(D,V):R[v.numerator]+=d.count;R[v.denominator]-=d.count
 return canonical(R.items()),dict(status='complete oracle upper for fixed parser/gate/base',active=active,matching=matching,multitoken=multitoken,
   total_prior_beta=str(betas),minwire_bytes=minwire,distinct_sources=len(memo),work=B.work,seconds=perf_counter()-t)

