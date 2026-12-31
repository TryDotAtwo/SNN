"""SPX1: sparse stochastic shared-action extension of actual PST1.

Reference only. No training data or detector supplied here. Raw documents
have externally declared lengths/resets, exactly as the parent PST1.
Hidden-state types are finite disjoint layouts; the actual row support
is the (possibly cross-type) transition contract. Not a claim of a
minimal CP or a hard Python allocation cap.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from math import gcd
from functools import reduce
from bisect import bisect_right
from hashlib import sha256
from copy import copy
from predictive_state_operations import Model as PST, ticks as pst_ticks, ExactFrozen, Refused

def ticks(x,b):
 # Existing directed ln2 lower at b=0/1 is zero. Compute at the
 # minimum valid underlying precision and rescale BOTH endpoints out.
 if type(b)is not int or b<0:raise ValueError("tick precision")
 n=max(2,b);a,z=pst_ticks(x,n);d=1<<(n-b)
 return a//d,-(-z//d)

def uv(x):
 if type(x)is not int or x<0: raise ValueError("unsigned integer")
 b=bytearray()
 while x>=128:b.append(128|(x&127));x>>=7
 b.append(x);return bytes(b)
def blob(w):return uv(len(w))+w
class Code:
 def __init__(self,w):self.w=bytes(w);self.i=0
 def raw(self,n):
  if n<0 or self.i+n>len(self.w):raise ValueError("truncated code")
  s=self.w[self.i:self.i+n];self.i+=n;return s
 def u(self):
  i=self.i;v=0;k=0
  while True:
   c=self.raw(1)[0];v|=(c&127)<<k;k+=7
   if c<128:break
  if uv(v)!=self.w[i:self.i]:raise ValueError("canonical ULEB")
  return v
 def b(self):return self.raw(self.u())
 def done(self):
  if self.i!=len(self.w):raise ValueError("trailing bytes")

def lcm(a,b):return (a//gcd(a,b))*b
def ceil(x):
 x=F(x);return -(-x.numerator//x.denominator)
def int_rows(a,K):
 A=tuple(sorted(a))
 if not A or len({i for i,w in A})!=len(A) or any(type(i)is not int or not 0<=i<K or type(w)is not int or w<=0 for i,w in A):raise ValueError("positive sparse tickets")
 d=reduce(gcd,(w for i,w in A));return tuple((i,w//d)for i,w in A)
def make_tickets(a,K):
 A=tuple((i,F(w))for i,w in a if w)
 if any(w<=0 for i,w in A):raise ValueError("positive mass")
 d=reduce(lcm,(w.denominator for i,w in A),1)
 return int_rows(((i,w.numerator*(d//w.denominator))for i,w in A),K)
def fmt_sparse(A):return uv(len(A))+b"".join(uv(i)+uv(w)for i,w in A)
def read_sparse(R):return tuple((R.u(),R.u())for _ in range(R.u()))
def primitive(A):
 z=sum(w for i,w in A);return tuple((i,F(w,z))for i,w in A)
def maxbits(Q):
 return max((max(x.numerator.bit_length(),x.denominator.bit_length())for x in map(F,Q)),default=0)

@dataclass(frozen=True)
class Layout:
 sizes:tuple
 def __post_init__(self):
  S=tuple(self.sizes)
  if not S or any(type(n)is not int or n<=0 for n in S):raise ValueError("finite type widths")
  object.__setattr__(self,"sizes",S)
  o=[0]
  for n in S:o.append(o[-1]+n)
  object.__setattr__(self,"off",tuple(o))
 @property
 def K(self):return self.off[-1]
 def typed(self,i):
  if not 0<=i<self.K:raise ValueError("state id")
  t=bisect_right(self.off,i)-1;return t,i-self.off[t]
 def flat(self,t,i):
  if not 0<=t<len(self.sizes)or not 0<=i<self.sizes[t]:raise ValueError("typed state id")
  return self.off[t]+i
 def belief_wire(self,A):
  A=int_rows(A,self.K);D=dict(A)
  if len(A)==1:return b"\0"+uv(A[0][0])
  offers=[b"\1"+fmt_sparse(A)]
  dense_size=1+self.K-len(A)+sum(len(uv(w))for i,w in A)
  if dense_size<=len(offers[0]):offers.append(b"\2"+b"".join(uv(D.get(i,0))for i in range(self.K)))
  G=defaultdict(list)
  for i,w in A:
   t,j=self.typed(i);G[t].append((j,w))
  W=bytearray(b"\3"+uv(len(G)))
  for t,R in sorted(G.items()):
   R=tuple(R);P=dict(R)
   # Tickets remain in ONE global gauge: never independently renormalize a type.
   s=b"\0"+fmt_sparse(R);n=1+self.sizes[t]-len(R)+sum(len(uv(w))for i,w in R)
   if n<=len(s):
    d=b"\1"+b"".join(uv(P.get(i,0))for i in range(self.sizes[t]))
    s=min((s,d),key=lambda w:(len(w),w))
   W+=uv(t)+blob(s)
  offers.append(bytes(W));return min(offers,key=lambda w:(len(w),w))
 def belief_read(self,w):
  R=Code(w);m=R.raw(1)[0]
  if m==0:A=((R.u(),1),)
  elif m==1:A=read_sparse(R)
  elif m==2:A=tuple((i,v)for i in range(self.K)if (v:=R.u()))
  elif m==3:
   P=[]
   for _ in range(R.u()):
    t=R.u();B=Code(R.b());k=B.raw(1)[0]
    if not 0<=t<len(self.sizes):raise ValueError("type group")
    if k==0:S=read_sparse(B)
    elif k==1:S=tuple((i,v)for i in range(self.sizes[t])if (v:=B.u()))
    else:raise ValueError("type layout")
    B.done();P.extend((self.flat(t,i),v)for i,v in S)
   A=tuple(P)
  else:raise ValueError("belief layout")
  R.done();A=int_rows(A,self.K)
  if self.belief_wire(A)!=w:raise ValueError("noncanonical belief")
  return A

class Model:
 """Each override is (shared map index, old state index, tickets).
 Transition draws are fresh at every actual occurrence, conditioned on
 current hidden state and emitted raw byte. Absent override is PST1 map.
 """
 def __init__(self,inc,over=(),sizes=None):
  if not isinstance(inc,PST):raise TypeError("actual PST1")
  self.inc=inc;self.base=inc.base;self.K=inc.K;self.layout=Layout((self.K,)if sizes is None else tuple(sizes))
  if self.layout.K!=self.K:raise ValueError("typed dimensions")
  D={}
  for a,s,A in over:
   if type(a)is not int or type(s)is not int or not 0<=a<len(inc.ops)or not 0<=s<self.K or (a,s)in D:raise ValueError("shared action row")
   D[a,s]=int_rows(A,self.K)
  self.over={k:A for k,A in D.items()if A!=((inc.ops[k[0]][k[1]],1),)}
 @classmethod
 def wrap(cls,Q):return Q if isinstance(Q,cls) else cls(Q)
 def action_id(self,l,c):
  k=self.inc.key(l,c);return self.inc.dispatch.get(self.inc.owner(k),self.inc.default)
 def row(self,a,s):return self.over.get((a,s),((self.inc.ops[a][s],1),))
 def edit(self,a,s,A):
  if not 0<=a<len(self.inc.ops)or not 0<=s<self.K:raise ValueError("shared action row")
  D=dict(self.over);D[a,s]=A
  return Model(self.inc,((x,y,Z)for (x,y),Z in D.items()),self.layout.sizes)
 def clone(self,u,ratio):
  """Neutral split of every incoming transition to u. Explicit ratio;
  source clone inherits complete emission and outgoing behavior. New
  type group is a paid layout description, not an observed label.
  """
  r=F(ratio)
  if not 0<=u<self.K or not 0<=r<=1:raise ValueError("neutral clone")
  inc=self.inc.clone(u);over=[]
  for a in range(len(self.inc.ops)):
   for t in range(self.K+1):
    s=u if t==self.K else t;D=defaultdict(F)
    for j,w in self.row(a,s):
     if j==u:D[j]+=w*(1-r);D[self.K]+=w*r
     else:D[j]+=w
    Z=make_tickets(D.items(),self.K+1)
    if Z!=((inc.ops[a][t],1),):over.append((a,t,Z))
  return Model(inc,over,self.layout.sizes+(1,))
 def deterministic(self):
  if not self.over:return self.inc
  if any(len(A)!=1 for A in self.over.values()):return None
  O=[];ids=[]
  for a in range(len(self.inc.ops)):
   f=tuple(self.row(a,s)[0][0]for s in range(self.K))
   if f not in O:O.append(f)
   ids.append(O.index(f))
  return PST(self.inc.base,self.inc.rows,tuple(O),ids[self.inc.default],tuple((g,ids[a])for g,a in self.inc.dispatch.items()),self.inc.mode)
 def wire(self):
  W=self.inc.wire()
  if not self.over and self.layout.sizes==(self.K,):return W
  out=bytearray(b"SPX1"+blob(W)+uv(len(self.layout.sizes))+b"".join(map(uv,self.layout.sizes))+uv(len(self.over)))
  for (a,s),A in sorted(self.over.items()):out+=uv(a)+uv(s)+fmt_sparse(A)
  # Typed grouping is actual optional layout; it is not an output label.
  # Deterministic collapse is behavior-equivalent, selectable separately
  # if the caller does not need the type layout for later offered edits.
  return bytes(out)
 @classmethod
 def read(cls,w):
  if not w.startswith(b"SPX1"):return cls(PST.read(w))
  R=Code(w);R.raw(4);inc=PST.read(R.b());S=tuple(R.u()for _ in range(R.u()));A=tuple((R.u(),R.u(),read_sparse(R))for _ in range(R.u()));R.done();M=cls(inc,A,S)
  if M.wire()!=w:raise ValueError("canonical SPX1")
  return M
 def representation_menu(self):
  """Actual same-law physical offers; future edit/state-layout identity
  differs after deterministic collapse. Do not treat that as neutral
  structural parameterization for all future edits.
  """
  A=[self.wire()];D=self.deterministic()
  if D is not None:A.append(D.wire())
  return tuple(sorted(set(A),key=lambda w:(len(w),w)))
 def reset(self):return ((0,1),)
 def emit(self,P):
  """Exact sparse mixture, independent of 256-way base evaluation."""
  b=F(0);D=defaultdict(F)
  for s,q in primitive(P):
   R=self.inc.rows[s];b+=q*F(R.base,R.total)
   for y,w in R.extra:D[y]+=q*F(w,R.total)
  assert b+sum(D.values())==1
  return b,tuple(sorted(D.items()))
 def probability(self,P,p,y):
  return sum((q*self.inc.rows[s].prob(p,y)for s,q in primitive(P)),F(0))
 def transfer(self,P,l,c,p,overlap=False,work=None):
  p=F(p)
  if not 0<p<=1 or type(c)is not int or not 0<=c<256:raise ValueError("actual positive base atom")
  a=self.action_id(l,c);D=defaultdict(F);rows=[];n=0;limb=0
  for s,q in primitive(P):
   r=q*self.inc.rows[s].prob(p,c);A=self.row(a,s);z=sum(w for j,w in A)
   if work is not None:work.charge(len(A)+1,len(P)+len(D)+len(A),"spx_sparse_transfer")
   for j,w in A:D[j]+=r*F(w,z);n+=1;limb=max(limb,maxbits((D[j],)))
   if overlap:rows.append((r,A,z))
  m=sum(D.values())
  if not 0<m<=1:raise ValueError("proper byte mass")
  d=F(0)
  # Common source overlap of normalized conditional ancestor laws,
  # exact in O(visited nonzero edges), no pairwise dense comparison.
  if len(D)==1:d=F(1)
  elif overlap:
   for r,A,z in rows:
    if work is not None:work.charge(len(A),len(P)+len(D)+len(A),"spx_common_ancestor")
    if len(A)==len(D):d+=r*min(F(w,z)/D[j]for j,w in A)
  if not 0<=d<=1:raise ArithmeticError("overlap")
  Q=make_tickets(D.items(),self.K)
  limb=max(limb,max((w.bit_length()for i,w in Q),default=0),maxbits((m,d)))
  return Transfer(m,Q,d,n,limb)

@dataclass(frozen=True)
class Transfer:
 prob:F
 post:tuple
 overlap:F
 edges:int
 limb:int

def spread(A,B):
 """Projective ratio of two positive masses on identical support."""
 a=dict(primitive(A));b=dict(primitive(B))
 if a.keys()!=b.keys():raise ValueError("same positive support")
 r=[a[i]/b[i]for i in a];return max(r)/min(r)
def propagated(R,d):
 R=F(R);d=F(d)
 if R<1 or not 0<=d<=1:raise ValueError("ratio/overlap")
 return 1+(1-d)*(R-1)
def stable_round_factor(d,epsilon):
 d=F(d);e=F(epsilon)
 if not 0<d<=1 or e<=0:raise ValueError("uniform stability contract")
 return d*e/(1+(1-d)*e)
def uniform_stability(M,work=None):
 """Verify a sufficient all-action uniform guarantee. Positive common
 destination supports may differ BETWEEN actions, not among source
 rows of the SAME action. Failing certificate is not impossibility:
 actual sparse local overlap still available.
 """
 M=Model.wrap(M);d=m=F(1)
 for a in range(len(M.inc.ops)):
  lo={};hi={}
  for s in range(M.K):
   A=M.row(a,s);Q=dict(primitive(A))
   if work is not None:work.charge(len(A),len(lo)+len(hi)+len(Q),"spx_uniform_certificate")
   if s==0:lo=dict(Q);hi=dict(Q)
   elif Q.keys()!=lo.keys():return None
   else:
    for j,p in Q.items():lo[j]=min(lo[j],p);hi[j]=max(hi[j],p)
  m=min(m,min(lo.values()));d=min(d,min(lo[j]/hi[j]for j in lo))
 return d,m
def uniform_grid(M,epsilon,work=None):
 M=Model.wrap(M);C=uniform_stability(M,work)
 if C is None:return None
 d,m=C;c=stable_round_factor(d,epsilon);need=max(1,ceil(1/(m*c)));G=1<<(need-1).bit_length()
 return d,m,G,G.bit_length(),(G+M.K).bit_length()

def round_grid(A,K,allow):
 """Construct one certifiably positive grid offer. No nearest-grid
 guess/pruning, no minimum-bit optimum claim. Exact evaluated spread
 can be smaller than the sufficient bound.
 """
 allow=F(allow)
 if allow<1:raise ValueError("rounding multiplier")
 if allow==1:return A,F(1),0
 Q=primitive(A);floor=min(q for i,q in Q);need=max(1,ceil(1/(floor*(allow-1))));m=1<<(need-1).bit_length()
 B=int_rows(((i,ceil(m*q))for i,q in Q),K);r=spread(A,B)
 if r>allow:raise ArithmeticError("ceil-grid bound")
 return B,r,m

@dataclass(frozen=True)
class State:
 tickets:tuple
 R:F=F(1)
 def __post_init__(self):
  if self.R<1:raise ValueError("projective ratio bound")
def fracwire(x):
 x=F(x);return uv(x.numerator)+uv(x.denominator)
def optwire(x):return uv(0 if x is None else x+1)
def optread(R):
 x=R.u();return None if x==0 else x-1
def seed_digest():return sha256(b"SPX1-history").digest()
def next_digest(d,c):return sha256(d+bytes([c])).digest()
def digest_prefix(raw):
 d=seed_digest()
 for c in raw:d=next_digest(d,c)
 return d
def state_wire(L,S,contract):
 """Actual portable belief+radius payload; history, base, model, and
 cumulative loss ledger are separate paid state (see Reader.wire).
 Fixed radius cap has one-byte representation, exact fraction otherwise.
 """
 R=F(S.R);cap=F(contract)
 if not 1<=R<=cap:raise ValueError("state contract")
 r=b"\0"if R==1 else (b"\1"if R==cap else b"\2"+fracwire(R))
 return r+blob(L.belief_wire(S.tickets))
def state_read(L,w,contract):
 R=Code(w);t=R.raw(1)[0]
 d=F(1)if t==0 else F(contract)if t==1 else F(R.u(),R.u())if t==2 else None
 if d is None:raise ValueError("state radius")
 S=State(L.belief_read(R.b()),d);R.done()
 if state_wire(L,S,contract)!=w:raise ValueError("noncanonical state")
 return S
@dataclass(frozen=True)
class Plan:
 prob:F
 post:State
 loss_ticks:int
 limb:int
 routes:tuple

def choose_post(M,A,oldR,radius,size,max_payload,max_limb,prefer):
 """Shared exact-vs-grid selection for live observer and source Tape.
 Size is actual named wire from the enclosing state ABI.
 """
 radius=F(radius);r=propagated(oldR,A.overlap);Q=A.post;candidates=[];audit=[]
 def add(name,P,s):
  if s>radius:return
  for R in set((s,radius)):
   if s==1 and R!=1:continue
   T=State(P,R);w=size(T);limb=max(A.limb,maxbits((R,)),max(v.bit_length()for i,v in P))
   audit.append((name,w,limb,R))
   if max_payload is not None and w>max_payload:continue
   if max_limb is not None and limb>max_limb:continue
   k=(R,w,limb,name)if prefer=="exact"else(w,R,limb,name)
   candidates.append((k,T,limb,w,name))
 add("no-round",Q,r)
 if r<=radius and (not candidates or prefer=="wire")and r<radius:
  B,f,m=round_grid(Q,M.K,radius/r);add("ceil-grid",B,r*f)
 if not candidates:raise Refused("posterior/certificate payload or limb cap; retain state, exact replay/external route")
 k,T,limb,w,name=min(candidates,key=lambda a:a[0]);return T,limb,w,name,tuple(audit)

@dataclass(frozen=True)
class Snapshot:
 identity:bytes
 h:bytes
 n:int
 digest:bytes
 state:State
 loss:int

class Reader:
 """Deterministic exact/surrogate observer over one actual proper model.
 R is a bound between reference and deployed normalized hidden posterior.
 Cumulative absolute log2 ratio bound is a directed integer tick ledger.
 A finite byte/wall cap is refusal, not a modified conditional law.
 """
 def __init__(self,M,*,radius=1,loss_tick_bits=0,loss_cap=None,max_payload=None,max_limb=None,prefer="exact"):
  self.M=Model.wrap(M);self.B=ExactFrozen(self.M.base);self.radius=F(radius);self.model_digest=sha256(self.M.wire()).digest()
  if self.radius<1 or type(loss_tick_bits)is not int or loss_tick_bits<0 or any(x is not None and (type(x)is not int or x<0)for x in (loss_cap,max_payload,max_limb))or prefer not in ("exact","wire"):raise ValueError("declared resources/accuracy")
  self.bits=loss_tick_bits;self.loss_cap=loss_cap;self.max_payload=max_payload;self.max_limb=max_limb;self.prefer=prefer
  self.identity=sha256(self.model_digest+fracwire(self.radius)+uv(self.bits)+optwire(loss_cap)+optwire(max_payload)+optwire(max_limb)+bytes([prefer=="wire"])).digest()
  self.reset()
  if max_limb is not None and max_limb<1:raise Refused("initial belief limb cap")
  if self.max_payload is not None and len(self.wire())>self.max_payload:raise Refused("initial payload cap")
 def reset(self):
  self.h=b"";self.n=0;self.digest=seed_digest();self.S=State(self.M.reset());self.loss=0;self.last=None
 def _payload(self,h,n,S,loss):
  return (b"SPS1"+self.model_digest+blob(h)+uv(n)+fracwire(self.radius)+uv(self.bits)+uv(loss)
          +optwire(self.loss_cap)+optwire(self.max_payload)+optwire(self.max_limb)+bytes([self.prefer=="wire"])+blob(state_wire(self.M.layout,S,self.radius)))
 def wire(self):
  # Digest is provenance, not mathematical proof of the observed prefix.
  return self._payload(self.h,self.n,self.S,self.loss)+self.digest
 @classmethod
 def load(cls,M,w):
  R=Code(w)
  if R.raw(4)!=b"SPS1":raise ValueError("state tag")
  d=R.raw(32);h=R.b();n=R.u();radius=F(R.u(),R.u());bits=R.u();loss=R.u()
  cap,payload,limb=(optread(R)for _ in range(3));t=R.raw(1)[0]
  if t not in (0,1):raise ValueError("reader preference")
  Q=cls(M,radius=radius,loss_tick_bits=bits,loss_cap=cap,max_payload=payload,max_limb=limb,prefer="wire"if t else "exact")
  S=state_read(Q.M.layout,R.b(),radius);H=R.raw(32);R.done()
  if d!=Q.model_digest or len(h)!=min(n,Q.B.D)or cap is not None and loss>cap or payload is not None and len(w)>payload:raise ValueError("bound reader state")
  if n==0 and (S!=Q.S or H!=Q.digest or loss!=0):raise ValueError("BOS state")
  if limb is not None and max(maxbits((S.R,)),max(v.bit_length()for i,v in S.tickets))>limb:raise ValueError("snapshot limb cap")
  Q.h=h;Q.n=n;Q.S=S;Q.loss=loss;Q.digest=H
  if Q.wire()!=w:raise ValueError("canonical reader payload")
  return Q
 def freeze(self):
  return Snapshot(self.identity,self.h,self.n,self.digest,self.S,self.loss)
 def branch(self,H):
  """Trusted immutable in-process state handle from the same compiled
  model+policy. Model/base shared read-only semantic, caches may mutate
  only as same-law implementation detail. No state wire replay here.
  """
  if not isinstance(H,Snapshot)or H.identity!=self.identity:raise ValueError("compiled state interface")
  Q=copy(self);Q.h=H.h;Q.n=H.n;Q.digest=H.digest;Q.S=H.state;Q.loss=H.loss;Q.last=None
  return Q
 def pure_law(self,H):
  return self.branch(H).law()
 def pure_advance(self,H,c,work=None):
  Q=self.branch(H);v=Q.observe(c,work)
  return Q.freeze(),v
 def _h(self,c):
  D=self.B.D;return (self.h+bytes([c]))[-D:]if D else b""
 def law(self):
  b,A=self.M.emit(self.S.tickets);D=dict(A);V=self.B.weights(self.B.leaf(self.h))
  if len(V)!=256 or sum(V)!=1:raise ValueError("proper frozen byte base")
  return tuple(b*p+D.get(c,0)for c,p in enumerate(V))
 def greedy(self):
  p=self.law();return min(range(256),key=lambda c:(-p[c],c))
 def reference_greedy(self):
  """Exact reference greedy certificate, or None. All event-pairs
  share the same projective spread, so one factor R, not R squared.
  """
  p=self.law();c=min(range(256),key=lambda y:(-p[y],y))
  if self.S.R==1 or p[c]>self.S.R*max(p[y]for y in range(256)if y!=c):return c
  return None
 def plan(self,c,work=None):
  if type(c)is not int or not 0<=c<256:raise ValueError("byte")
  loss=self.loss+ticks(self.S.R,self.bits)[1]
  if self.loss_cap is not None and loss>self.loss_cap:raise Refused("cumulative reference-law loss budget; exact replay required")
  l=self.B.leaf(self.h);p=self.B.probability(l,c)
  A=self.M.transfer(self.S.tickets,l,c,p,self.S.R>1,work)
  h=self._h(c)
  size=lambda T:len(self._payload(h,self.n+1,T,loss))+32
  T,limb,w,name,audit=choose_post(self.M,A,self.S.R,self.radius,size,self.max_payload,self.max_limb,self.prefer)
  return Plan(A.prob,T,loss,limb,audit)
 def observe(self,c,work=None):
  H=self._h(c);P=self.plan(c,work)
  self.h=H;self.n+=1;self.digest=next_digest(self.digest,c);self.S=P.post;self.loss=P.loss_ticks;self.last=P
  return P.prob
 def restore_exact(self,prefix,work=None):
  """Replay supplied actual raw prefix, only when identity provenance
  matches. No undo of already incurred path loss and no fake exact
  promotion from an approximate belief. Prefix storage/I/O/replay charged
  by caller; digest collision trust explicit.
  """
  prefix=bytes(prefix)
  if len(prefix)!=self.n or digest_prefix(prefix)!=self.digest:raise ValueError("actual replay prefix mismatch")
  h=b"";A=self.M.reset();peak=0
  for c in prefix:
   l=self.B.leaf(h);Z=self.M.transfer(A,l,c,self.B.probability(l,c),False,work);A=Z.post;peak=max(peak,Z.limb)
   D=self.B.D;h=(h+bytes([c]))[-D:]if D else b""
   if self.max_limb is not None and peak>self.max_limb:raise Refused("exact replay limb cap")
  if h!=self.h:raise ArithmeticError("public context replay")
  S=State(A);w=len(self._payload(h,self.n,S,self.loss))+32
  if self.max_payload is not None and w>self.max_payload:raise Refused("exact replay payload cap")
  self.S=S;self.last=None;return peak

def score(tape,old,new,bits,work):
 """Strong exact full chronological operator-edit authority; row
 normalization per use, support births included. Existing Tape public
 atoms and directed ticks are reused. No stochastic-path sampling.
 """
 A=Model.wrap(old);B=Model.wrap(new)
 if A.base!=B.base or A.base!=tape.base:raise ValueError("same actual frozen public tape")
 d0=A.deterministic();d1=B.deterministic()
 if type(bits)is not int or bits<0:raise ValueError("tick precision")
 if d0 is not None and d1 is not None:
  n=max(2,bits);lo,hi=tape.score(d0,d1,n,work);d=1<<(n-bits)
  return lo//d,-(-hi//d),None
 lo=hi=0;peak=0
 for D in tape.docs:
  p=A.reset();q=B.reset()
  for l,c in D:
   z=tape.P[l,c];U=A.transfer(p,l,c,z,False,work);V=B.transfer(q,l,c,z,False,work)
   a,b=ticks(V.prob/U.prob,bits);lo+=a;hi+=b;p=U.post;q=V.post
   peak=max(peak,U.limb,V.limb)
   work.charge(1,len(p)+len(q),"spx_direct_exact_score")
 return lo,hi,peak

def forward_backward(M,atoms,work=None):
 """One exact doc, atoms (leaf,observed byte,actual frozen p).
 All-use transition/observed-row counts, not an edit optimizer. Only
 positive reachable supports in this actual model. Candidate support
 births require fresh positive replay, never divide by old zero tickets.
 """
 M=Model.wrap(M);A=tuple(atoms);Fwd=[M.reset()];P=[];records=len(A)+len(Fwd[0])
 for l,c,z in A:
  T=M.transfer(Fwd[-1],l,c,z,False,work);records+=len(T.post)+1
  if work is not None:work.charge(0,records,"spx_retained_forward")
  Fwd.append(T.post);P.append(T.prob)
 B={i:F(1)for i,w in Fwd[-1]};C=defaultdict(F);E=defaultdict(F)
 for k in range(len(A)-1,-1,-1):
  l,c,z=A[k];a=M.action_id(l,c);D={}
  for s,q in primitive(Fwd[k]):
   e=M.inc.rows[s].prob(z,c);T=M.row(a,s);d=sum(w for j,w in T);v=F(0)
   if work is not None:work.charge(len(T),records+len(C)+len(E)+len(D)+len(B)+len(T),"spx_posterior_all_use")
   for j,w in T:
    x=e*F(w,d)*B[j]/P[k];v+=x;C[a,s,j]+=q*x
   D[s]=v;E[s,l,c]+=q*v
  B=D
  assert sum(q*B[s]for s,q in primitive(Fwd[k]))==1
 return dict(C),dict(E)

@dataclass(frozen=True)
class SourcePolicy:
 """Per-model named active posterior resource and relative radius. Source
 atoms/code/FNG/diagnostic accumulators are separately charged. The same
 approximation is not retrospectively an exact predictive state.
 """
 radius:F=F(1)
 max_payload:int|None=None
 max_limb:int|None=None
 prefer:str="exact"
 def __post_init__(self):
  r=F(self.radius);object.__setattr__(self,"radius",r)
  if r<1 or any(x is not None and (type(x)is not int or x<0)for x in (self.max_payload,self.max_limb))or self.prefer not in ("exact","wire"):raise ValueError("source posterior contract")
 def size(self,M,S):return len(state_wire(M.layout,S,self.radius))
 def initial(self,M):
  S=State(M.reset())
  if self.max_payload is not None and self.size(M,S)>self.max_payload or self.max_limb is not None and self.max_limb<1:raise Refused("source initial state cap")
  return S
 def after(self,M,A,S):
  size=lambda T:self.size(M,T)
  return choose_post(M,A,S.R,self.radius,size,self.max_payload,self.max_limb,self.prefer)

def event_range(P,R,values,work=None):
 """Sharp scalar event range over every p with projective spread<=R
 relative to actual q=P. Values must be the actual event masses for
 each source state. Finite sorted threshold scan, not a hidden sample.
 """
 R=F(R)
 if R<1:raise ValueError("projective ratio")
 A=[]
 for i,q in primitive(P):
  v=F(values[i])
  if not 0<=v<=1:raise ValueError("proper event")
  A.append((v,q))
 p=sum((v*q for v,q in A),F(0))
 if R==1 or all(v==A[0][0]for v,q in A):return p,p
 # Actual named sort comparison upper + two linear scans. Fraction limb
 # costs and all materialized value rows separately paid in the caller.
 if work is not None:work.charge(len(A)*(len(A).bit_length()+2),len(A),"spx_tight_readout")
 A.sort();lo=hi=p
 for C,sign in ((A,0),(reversed(A),1)):
  n=p;z=F(1)
  for v,q in C:
   w=(R-1)*q;n+=w*v;z+=w;r=n/z
   if sign:hi=max(hi,r)
   else:lo=min(lo,r)
 return lo,hi

def byte_range(M,S,p,c,work=None):
 v={i:M.inc.rows[i].prob(p,c)for i,w in S.tickets}
 if work is not None:work.charge(len(v),len(v),"spx_tight_emission")
 return event_range(S.tickets,S.R,v,work)

@dataclass(frozen=True)
class ControlledScore:
 raw_lo:int
 raw_hi:int
 surrogate_lo:int
 surrogate_hi:int
 error_upper:int
 bits:int
 bytes_scored:int
 peak_payload:tuple
 named_limb:tuple
 rounds:tuple
 tight_events:int
 # This is the actual reference CP likelihood ratio enclosure. Add the
 # actual full physical CP fee ONCE via raw_state_selector.
 def paid(self,old_wire,new_wire):
  fee=8*(len(new_wire)-len(old_wire))*(1<<self.bits)
  return self.raw_lo-fee,self.raw_hi-fee

def controlled_score(tape,old,new,bits,work,old_policy,new_policy,*,max_error=None,tight="auto"):
 """All-use candidate score with a common exact sparse transfer and
 declared belief approximation. Returns directed enclosure for the
 original two models, NOT mere surrogate NLL. Budget is total absolute
 log-ratio error in directed ticks. Auto buys tighter event-probability
 bounds only if the cheap spread bound would breach it. Explicit
 Refused means unresolved; caller may rescore exact with actual cost.
 """
 if type(bits)is not int or bits<0 or max_error is not None and (type(max_error)is not int or max_error<0)or tight not in ("auto","never","always"):raise ValueError("score precision")
 A=Model.wrap(old);B=Model.wrap(new);M=(A,B);P=(old_policy,new_policy)
 if A.base!=B.base or A.base!=tape.base:raise ValueError("same actual public tape")
 lo=hi=ql=qh=err=n=tight_n=0;peak=[0,0];limb=[0,0];rounds=[0,0]
 for D in tape.docs:
  S=[p.initial(m)for m,p in zip(M,P)]
  for j,(l,c) in enumerate(D):
   base=tape.P[l,c];last=j+1==len(D);a=[];nextS=[]
   for k in range(2):
    m=M[k];s=S[k];p=P[k];peak[k]=max(peak[k],p.size(m,s))
    if last:
     prob=m.probability(s.tickets,base,c);nextS.append(s)
     work.charge(len(s.tickets),sum(len(x.tickets)for x in S),"spx_terminal_emission")
     width=maxbits((prob,))
     if p.max_limb is not None and width>p.max_limb:raise Refused("terminal emission limb")
     limb[k]=max(limb[k],width)
    else:
     T=m.transfer(s.tickets,l,c,base,s.R>1,work);prob=T.prob
     # Candidate selected-update work done before committing local tape
     # state, so any refusal is unresolved, no partial-model score.
     Q,w,z,name,audit=p.after(m,T,s);nextS.append(Q);peak[k]=max(peak[k],z);limb[k]=max(limb[k],w);rounds[k]+=int(name=="ceil-grid")
    a.append(prob)
   ratio=a[1]/a[0];x,y=ticks(ratio,bits);ql+=x;qh+=y
   e=sum(ticks(s.R,bits)[1]for s in S);v=x-e;w=y+e
   if any(s.R>1 for s in S)and (tight=="always"or tight=="auto"and max_error is not None and err+e>max_error):
    a0,a1=byte_range(M[0],S[0],base,c,work);b0,b1=byte_range(M[1],S[1],base,c,work)
    if not a0>0 or not b0>0:raise ArithmeticError("positive raw reserve")
    lower=b0/a1;upper=b1/a0
    z=max(ticks(ratio/lower,bits)[1],ticks(upper/ratio,bits)[1])
    if z<e:e=z
    v=max(v,ticks(lower,bits)[0]);w=min(w,ticks(upper,bits)[1]);tight_n+=1
   if max_error is not None and err+e>max_error:raise Refused("whole reference score error; exact/tighter route required")
   if v>w:raise ArithmeticError("directed score enclosure")
   lo+=v;hi+=w;err+=e;n+=1;S=nextS
   work.charge(1,sum(len(s.tickets)for s in S),"spx_controlled_all_use")
 return ControlledScore(lo,hi,ql,qh,err,bits,n,tuple(peak),tuple(limb),tuple(rounds),tight_n)

