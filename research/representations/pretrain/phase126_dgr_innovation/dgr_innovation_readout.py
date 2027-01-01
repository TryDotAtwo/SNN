"""Proper DGR-relative innovation-memory probability operation.
Actual unchanged DGR1/DPR1 reader. No raw span emitter, no new
mixture gate. Integer finite-state memory, exact/exterior directed
exponential odds normalization. No data or hidden labels.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd,lcm
from time import perf_counter
from stochastic_pst import uv,blob,Code,ticks,Refused
from semantic_shared_renewal_io import Unresolved

def asrat(x):
 if isinstance(x,bool)or not isinstance(x,(int,F)):raise ValueError("actual exact rational")
 return F(x)
def check_docs(D):
 if type(D)is not tuple or any(type(x)is not bytes and not(isinstance(x,memoryview)and x.readonly and x.ndim==1 and x.format=="B")for x in D):raise ValueError("actual immutable reusable byte documents/views")
 return D
def zz(x):return uv(2*x if x>=0 else -2*x-1)
def unzz(R):
 x=R.u();return x//2 if x%2==0 else -(x//2)-1
def ceil(x):x=F(x);return -((-x.numerator)//x.denominator)
def floor(x):x=F(x);return x.numerator//x.denominator
def limited(x,limb):
 x=F(x)
 if limb is not None and max(x.numerator.bit_length(),x.denominator.bit_length())>limb:raise Refused("actual rational operation width")
 return x

def endpoint(m,e,scale,up=False):
 """Directed floor/ceil of actual native dyadic endpoint*multipler.
 No allocation of 2**huge negative exponent."""
 if type(m)is not int or type(e)is not int or m<0 or scale<1:raise ValueError("actual native scaled probability")
 a=m*scale
 if not a:return 0
 if e>=0:
  if a.bit_length()+e>scale.bit_length()+1:return scale # p<=1 caller contract
  return min(scale,a<<e)
 k=-e
 if k>=a.bit_length():return int(up)
 v=a>>k
 return min(scale,v+int(up and (v<<k)!=a))
def directed(pair,scale):
 (a,e),(b,f)=pair;l=endpoint(a,e,scale);h=endpoint(b,f,scale,True)
 if l>h:raise ArithmeticError("actual outward DGR interval")
 return l,h

class Query:
 """Use actual native DGR pre-byte conditional probabilities.
 Per-frame sparse union or actual full-law query route, not a
 selected-only baseline ledger. Caller actual remaining deadline.
 No full per-position 256 packet persisted.
 """
 def __init__(self,R,W,*,dense=None):
  self.R=R;self.W=W;self.dense=dense
 def seconds(self):
  t=self.W.end-perf_counter()
  if t<=0:raise Refused("actual DGR source deadline")
  return t
 def call(self,f,*a):
  try:return f(*a,self.seconds())
  except Unresolved as e:raise Refused(str(e))from e
 def pairs(self,Y):
  Y=tuple(sorted(set(Y)))
  if any(type(y)is not int or not 0<=y<256 for y in Y):raise ValueError("actual byte channels")
  whole=self.dense if self.dense is not None else len(Y)==256
  if not Y:return {}
  if whole:
   self.W.charge(256,256,"DGR_actual_full_row");P=self.call(self.R.weights);return {y:P[y]for y in Y}
  self.W.charge(len(Y),len(Y),"DGR_actual_sparse_row")
  return {y:self.call(self.R.probability,y)for y in Y}
 def exact(self,y):
  if self.R.route!="exact":raise Refused("actual exact DGR state/replay unavailable at quantization boundary")
  self.W.charge();p=asrat(self.call(self.R.exact_probability,y))
  if not 0<p<=1:raise ArithmeticError("actual positive DGR target")
  return p
 def reset(self):
  try:self.R.reset()
  except Unresolved as e:raise Refused(str(e))from e
 def update(self,y):
  self.W.charge();return self.call(self.R.observe,y)
 def quant(self,pairs,y,channels,M):
  """Integerized conditional innovation M*1[y]-floor(M B(channel)).
  Floor of TRUE probability, not midpoint/route-dependent rounding.
  Refuse if native enclosure ambiguous and actual exact route absent.
  """
  D={}
  for i,c in enumerate(channels):
   a,b=pairs[c];l=endpoint(*a,M);h=endpoint(*b,M)
   n=l if l==h else floor(M*self.exact(c))
   v=M*int(c==y)-n
   if v:D[i]=v
  return D

@dataclass(frozen=True)
class Readout:
 n:int
 m:int
 mode:str
 A:tuple
 B:tuple=()
 d:int=1
 def __post_init__(self):
  if type(self.n)is not int or type(self.m)is not int or min(self.n,self.m)<1 or self.mode not in ("direct","factor")or type(self.d)is not int or self.d<1:raise ValueError("actual readout structure")
  A=tuple(tuple(a)for a in self.A);B=tuple(tuple(a)for a in self.B)
  if self.mode=="direct":
   if len(A)!=self.n or any(len(a)!=self.m for a in A)or B or self.d!=1:raise ValueError("actual integer direct readout")
  else:
   k=len(B)
   if not k or len(A)!=self.n or any(len(a)!=k for a in A)or any(len(a)!=self.m for a in B):raise ValueError("actual factor shape")
  if any(type(x)is not int for R in (A,B)for a in R for x in a):raise ValueError("integer factors")
  if self.mode=="factor":
   for i in range(self.n):
    for j in range(self.m):
     if sum(A[i][k]*B[k][j]for k in range(len(B)))%self.d:raise ValueError("exact integer divided matrix")
  object.__setattr__(self,"A",A);object.__setattr__(self,"B",B)
  object.__setattr__(self,"sA",tuple(tuple((j,v)for j,v in enumerate(a)if v)for a in A))
  object.__setattr__(self,"sB",tuple(tuple((j,v)for j,v in enumerate(a)if v)for a in B))
 def matrix(self):
  if self.mode=="direct":return self.A
  return tuple(tuple(sum(a[k]*self.B[k][j]for k in range(len(a)))//self.d for j in range(self.m))for a in self.A)
 def run(self,x):
  if len(x)!=self.n:raise ValueError("actual state coordinates")
  def scatter(x,A,n):
   D=[0]*n
   for v,a in zip(x,A):
    if v:
     for j,w in a:D[j]+=v*w
   return tuple(D)
  if self.mode=="direct":return scatter(x,self.sA,self.m)
  z=scatter(x,self.sA,len(self.B));Y=scatter(z,self.sB,self.m)
  if any(y%self.d for y in Y):raise ArithmeticError("exact factor division")
  return tuple(y//self.d for y in Y)
 def wire(self):
  def matrix(A):
   z=bytearray()
   for a in A:
    J=tuple((i,v)for i,v in enumerate(a)if v);z+=uv(len(J))+b"".join(uv(i)+zz(v)for i,v in J)
   return bytes(z)
  return b"\0"+matrix(self.A)if self.mode=="direct"else b"\1"+uv(len(self.B))+uv(self.d)+matrix(self.A)+matrix(self.B)
 @classmethod
 def read(cls,R,n,m):
  def matrix(a,b):
   Q=[]
   for _ in range(a):
    D=[0]*b;seen=set()
    for _ in range(R.u()):
     i=R.u();v=unzz(R)
     if i>=b or i in seen or not v:raise ValueError("actual sparse integer entry")
     D[i]=v;seen.add(i)
    Q.append(tuple(D))
   return tuple(Q)
  t=R.raw(1)[0]
  if t==0:return cls(n,m,"direct",matrix(n,m))
  if t==1:
   k=R.u();d=R.u();return cls(n,m,"factor",matrix(n,k),matrix(k,m),d)
  raise ValueError("actual readout mode")
 def named_mult(self):
  return sum(x!=0 for a in self.A for x in a)+sum(x!=0 for a in self.B for x in a)

@dataclass(frozen=True)
class Filter:
 """Actual recurrence from causal lag-direction realization. Shift
 plus shared rational last-column operation; bounded integer
 state and exact floor/saturate are executable learned semantics.
 FIR zero-last-column is the exact finite-lag strong fallback.
 """
 inputs:tuple
 outputs:tuple
 M:int
 bits:int
 a:tuple
 d:int
 L:Readout
 def __post_init__(self):
  I=tuple(self.inputs);O=tuple(self.outputs);A=tuple(self.a)
  if not I or not O or tuple(sorted(set(I)))!=I or tuple(sorted(set(O)))!=O or any(type(y)is not int or not 0<=y<256 for y in I+O):raise ValueError("actual causal/output byte channels")
  if type(self.bits)is not int or self.bits<2 or type(self.M)is not int or not 1<=self.M<1<<(self.bits-1)or not A or any(type(v)is not int for v in A)or type(self.d)is not int or self.d<1:raise ValueError("actual finite integer arithmetic contract")
  if gcd(self.d,*map(abs,A))!=1:raise ValueError("primitive rational recurrence")
  if self.L.n!=len(I)*len(A)or self.L.m!=len(O):raise ValueError("actual readout dimensions")
  object.__setattr__(self,"inputs",I);object.__setattr__(self,"outputs",O);object.__setattr__(self,"a",A)
 @property
 def state_values(self):return len(self.inputs)*len(self.a)
 @property
 def state_payload(self):return (self.state_values*self.bits+7)//8
 @property
 def K(self):return (1<<(self.bits-1))-1
 def zero(self):return (0,)*self.state_values
 def pack_state(self,S):
  if len(S)!=self.state_values or any(type(x)is not int or not -self.K<=x<=self.K for x in S):raise ValueError("actual bounded state")
  b=self.bits;mask=(1<<b)-1;v=n=0;W=bytearray()
  for x in S:
   v|=(x&mask)<<n;n+=b
   while n>=8:W.append(v&255);v>>=8;n-=8
  if n:W.append(v)
  if len(W)!=self.state_payload:raise ArithmeticError("actual packed state bytes")
  return bytes(W)
 def unpack_state(self,w):
  if len(w)!=self.state_payload:raise ValueError("actual packed state")
  b=self.bits;mask=(1<<b)-1;v=n=j=0;S=[]
  for _ in range(self.state_values):
   while n<b:v|=w[j]<<n;j+=1;n+=8
   x=v&mask;v>>=b;n-=b;S.append(x-(1<<b)if x>=1<<(b-1)else x)
  S=tuple(S)
  if self.pack_state(S)!=w:raise ValueError("canonical packed state")
  return S
 def range_bound(self):
  D=self.L.matrix()
  # Output default exponent zero, valid even when every byte selected.
  A=tuple(tuple(row[j]for row in D)for j in range(len(self.outputs)))+((0,)*self.state_values,)
  return self.K*max(sum(abs(x-y)for x,y in zip(a,b))for a in A for b in A)
 def advance(self,S,x):
  m=len(self.inputs);r=len(self.a);d=self.d;K=self.K;Q=[]
  for j,a in enumerate(self.a):
   for i in range(m):
    v=x.get(i,0)if not j else S[(j-1)*m+i]
    v=(d*v+a*S[(r-1)*m+i])//d
    Q.append(max(-K,min(K,v)))
  return tuple(Q)
 def logits(self,S):
  return {y:g for y,g in zip(self.outputs,self.L.run(S))if g}
 def semantic(self):return (self.inputs,self.outputs,self.M,self.bits,self.a,self.d,self.L.matrix())
 def feature_wire(self):
  return blob(bytes(self.inputs))+uv(self.M)+uv(self.bits)+uv(len(self.a))+uv(self.d)+b"".join(map(zz,self.a))
 def wire(self):
  return blob(bytes(self.inputs))+blob(bytes(self.outputs))+uv(self.M)+uv(self.bits)+uv(len(self.a))+uv(self.d)+b"".join(map(zz,self.a))+blob(self.L.wire())
 @classmethod
 def read(cls,w):
  R=Code(w);I=tuple(R.b());O=tuple(R.b());M=R.u();b=R.u();r=R.u();d=R.u();a=tuple(unzz(R)for _ in range(r))
  S=Code(R.b());L=Readout.read(S,r*len(I),len(O));S.done();R.done();Q=cls(I,O,M,b,a,d,L)
  if Q.wire()!=w:raise ValueError("canonical causal filter")
  return Q

@dataclass(frozen=True)
class Model:
 base:bytes
 f:Filter
 rate:F
 def __post_init__(self):
  if type(self.base)is not bytes or not self.base.startswith((b"DGR1",b"DPR1"))or not isinstance(self.f,Filter)or asrat(self.rate)<=1:raise ValueError("actual DGR and active positive odds scale")
  object.__setattr__(self,"rate",asrat(self.rate))
 def wire(self):
  return b"IRP1"+blob(self.base)+blob(self.f.wire())+uv(self.rate.numerator)+uv(self.rate.denominator)
 @classmethod
 def read(cls,w):
  R=Code(w)
  if R.raw(4)!=b"IRP1":raise ValueError("actual innovation program")
  Q=cls(R.b(),Filter.read(R.b()),F(R.u(),R.u()));R.done()
  if Q.wire()!=w:raise ValueError("canonical whole innovation CP")
  return Q

def powers(rate,L,limb=None):
 rate=asrat(rate)
 if rate<=0:raise ValueError("positive actual odds scale")
 D={};A={}
 for y,g in L.items():
  if not g:continue
  if g not in A:
   if limb is not None:
    # Conservative raw exact power bit-width preadmission.
    if abs(g)*max(rate.numerator.bit_length(),rate.denominator.bit_length())+1>limb:raise Refused("actual exponential odds power width")
   A[g]=limited(rate**g,limb)
  D[y]=A[g]
 return D

def linear_interval(W,pairs,scale,default):
 """Sharp expectation under actual queried marginal boxes and
 whole old normalization, with unqueried complement one weight."""
 V=[];L=[];H=[]
 for y,w in W.items():
  l,h=directed(pairs[y],scale);V.append(w);L.append(l);H.append(h)
 if len(W)<256:
  V.append(default);L.append(max(0,scale-sum(H)));H.append(min(scale,scale-sum(L[:-1])))
 if not sum(L)<=scale<=sum(H):raise ArithmeticError("proper old query box")
 def extreme(reverse):
  z=scale-sum(L);a=sum(v*l for v,l in zip(V,L))
  for j in sorted(range(len(V)),key=lambda i:V[i],reverse=reverse):
   t=min(z,H[j]-L[j]);a+=t*V[j];z-=t
   if not z:break
  if z:raise ArithmeticError("proper box simplex")
  return F(a,scale)
 return extreme(False),extreme(True)

def norm_interval(W,pairs,scale):
 """Positive normalization Z=1+Σ(w_y−1)B_y, unchanged DGR
 outside explicit outputs. Exact box-simplex extremum."""
 lo,hi=linear_interval(W,pairs,scale,F(1))
 if not 0<lo<=hi:raise ArithmeticError("proper normalized odds interval")
 return lo,hi

class ExactReader:
 """Strong exact future-law observer: actual old DGR exact route
 plus actual bounded causal memory. No raw history retained here.
 Exact row/selected conditioning; interval scoring is NOT presented
 as exact sampling. Old replay/external resource failure is explicit.
 """
 def __init__(self,M,R,W,*,limb=None):
  if R.cp!=M.base or R.route!="exact":raise ValueError("actual exact DGR observer")
  self.M=M;self.Q=Query(R,W);self.limb=limb;self.reset()
 def reset(self):
  self.Q.reset();self.S=self.M.f.zero();self.P=None
 def prepare(self):
  if self.P is not None:return self.P
  f=self.M.f;w=powers(self.M.rate,f.logits(self.S),self.limb)
  a=tuple(self.Q.exact(y)for y in range(256))
  if any(x<=0 for x in a)or sum(a)!=1:raise ArithmeticError("actual proper positive DGR law")
  z=sum(p*w.get(y,1)for y,p in enumerate(a));v=tuple(limited(p*w.get(y,1)/z,self.limb)for y,p in enumerate(a))
  self.P=(v,a);return self.P
 def law(self):return self.prepare()[0]
 def weights(self):return self.law()
 def observe(self,y):
  if type(y)is not int or not 0<=y<256:raise ValueError("actual observed byte")
  f=self.M.f
  if self.P is None:
   w=powers(self.M.rate,f.logits(self.S),self.limb)
   a={c:self.Q.exact(c)for c in set(f.inputs)|set(w)|{y}}
   z=F(1)+sum(a[c]*(t-1)for c,t in w.items());p=limited(a[y]*w.get(y,1)/z,self.limb)
  else:v,a=self.P;p=v[y]
  x={i:f.M*int(y==c)-floor(f.M*a[c])for i,c in enumerate(f.inputs)}
  S=f.advance(self.S,x)
  self.Q.update(y);self.S=S;self.P=None;return p
 def close(self):self.Q.R.close()

@dataclass(frozen=True)
class Score:
 source:object
 base:bytes
 cp:bytes
 bits:int
 lo:int
 hi:int
 fee:int
 complete:bool
 events:int
 reason:str

def score(M,R,docs,W,*,bits,prob_bits,limb=None,dense=None,source_upper=None):
 """Actual observed interval score of entire proper new CP, not a
 head-only local advantage. Old selected probability cancels in
 ratio, but new normalizer requires queried actual changed outputs.
 Exact quantization fallback before old commit.
 """
 if R.cp!=M.base or type(bits)is not int or bits<0 or type(prob_bits)is not int or prob_bits<0:raise ValueError("actual source/base precision")
 check_docs(docs)
 cp=M.wire();S=1<<prob_bits;fee=8*(len(cp)-len(M.base))*(1<<bits);Q=Query(R,W,dense=dense);lo=hi=n=0;f=M.f
 try:
  for raw in docs:
   Q.reset();v=f.zero()
   for y in raw:
    w=powers(M.rate,f.logits(v),limb);p=Q.pairs(set(f.inputs)|set(w));a,b=norm_interval(w,p,S);g=w.get(y,F(1))
    l=ticks(g/b,bits)[0];h=ticks(g/a,bits)[1];x=Q.quant(p,y,f.inputs,f.M);z=f.advance(v,x)
    Q.update(y);lo+=l;hi+=h;n+=1;v=z
 except (Refused,MemoryError,RecursionError)as e:
  # Safe full-source coarse remaining range from actual integer
  # filter bound (not a prefix score mislabeled full).
  U=f.range_bound()*ticks(M.rate,bits)[1]*(sum(map(len,docs))-n)
  a=lo-U-fee;b=hi+U-fee
  if source_upper is not None:b=min(b,source_upper-fee)
  return Score(docs,M.base,cp,bits,a,b,fee,False,n,str(e)or type(e).__name__)
 return Score(docs,M.base,cp,bits,lo-fee,hi-fee,fee,True,n,"whole directed exact-semantics DGR replay")

def gain_seed(S,V):
 """If actual directed derivative lower S>0 and Popoviciu
 curvature upper V>0, choose dyadic a<=min(1,S/(2V)).
 ln(1+a)>=a/2, <=a => positive raw gain lower S*a/4
 in nats. Full actual CP fee still decides.
 """
 S=asrat(S);V=asrat(V)
 if S<=0 or V<=0:return None
 x=min(F(1),S/(2*V));k=max(0,x.denominator.bit_length()-x.numerator.bit_length())
 while F(1,1<<k)>x:k+=1
 while k and F(1,1<<(k-1))<=x:k-=1
 a=F(1,1<<k)
 return F(1)+a,S*a/4
