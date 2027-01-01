"""Source-only acquisition of proper DGR-relative innovation memory.
Caller owns actual raw/FIT, CP, native shared library, hard AS and wall.
No full 256*N packet. FFT/float only orders finite candidate offers;
all accepted model scores independently decoded and integer-directed.
"""
from time import perf_counter
START=perf_counter()
import argparse,ctypes as C,json,math,os,resource,sys
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
from predictive_state_operations_cli import load_source,atomic,atomic_json,nowusage
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
from stochastic_pst import uv,blob,Code,ticks,Refused
from dgr_innovation_readout import Model,Filter,Readout,Query,ExactReader,limited,gain_seed,asrat,zz,unzz
from dgr_innovation_discovery import solve
from dgr_selected_ledger import Schedule,Query as SetQuery,export
from dgr_target_ledger import _frames,_head,_hard_cap,_remain
from semantic_shared_renewal_io import Unresolved
from dgr_online import NativeDGRReplay
from phase102_causal_provider import provider_read
from phase109_direct_provider import direct_read
from frozen_context_native import ExactFrozen

# Largest conservative power-of-two grid with two signed-int64 product
# guard bits. Each selected probability row is floor of TRUE endpoint.
B=30;Q=1<<B;I64=(1<<63)-1
R32=np.dtype([("lm","<u8"),("le","<i8"),("hm","<u8"),("he","<i8")])
def cceil(a,b):return -((-a)//b)
def _remain_safe(end):return max(0,end-perf_counter())
def positive_step(x):
 if x<=0:return F(0)
 k=max(0,x.denominator.bit_length()-x.numerator.bit_length())
 while F(1,1<<k)>x:k+=1
 while k and F(1,1<<(k-1))<=x:k-=1
 return F(1,1<<k)

class Work:
 def __init__(self,end,as_limit):
  self.end=end;self.as_limit=as_limit;self.n=0;self.cap=I64;self.peak_records=0
 def charge(self,n=1,records=0,tag=None):
  self.n+=n;self.peak_records=max(self.peak_records,records)
  if self.n>self.cap:raise Refused("actual named operation counter")
  _remain(self.end)
 def head(self,extra=0,_tag=None):
  _remain(self.end);return _head(self.as_limit,None,int(extra))[0]

def isum(x,bound):
 """int64 vector sum split at actual no-overflow length."""
 if not len(x)or bound==0:return 0
 if not 0<bound<=I64:raise Refused("exact vector accumulator width")
 z=max(1,I64//int(bound))
 return sum(int(x[i:i+z].sum(dtype=np.int64))for i in range(0,len(x),z))

def old_context_depth(cp):
 writer=direct_read(cp)[0]if cp.startswith(b"DGR1")else cp
 base,_,_=provider_read(writer)
 return max(map(len,ExactFrozen(base).contexts),default=0)

def source_plan(cp,raw,O,W,old_seconds,old_resident,prior_upper,goal,cp_cap):
 """Raw observed entropy order supplies a proposal nested support,
 not a statement about true DGR conditional expectations. Query
 extent chosen from same-source measured old traversal cost proxy,
 actual AS headroom and actual complete lag/score array extents."""
 N=len(raw);H=max((b-a for a,b in zip(O,O[1:])),default=0)-1
 if N==0 or H<1:return None,"no nonempty recurrent exposure"
 if prior_upper is not None and prior_upper<=goal+8:
  return None,"even one additional physical byte cannot pay"
 if cp_cap<=len(cp):return None,"no additional actual CP space"
 if not math.isfinite(old_seconds)or old_seconds<=0:return None,"no applicable measured complete old traversal cost"
 # One required actual old traversal, one allowance for independent
 # decoded array replay/analysis; each requested channel charged
 # one entire observed-target pass as a conservative planning proxy.
 # This is NOT a bound on future wall: hard watchdog authoritative.
 wall=math.floor(_remain(W.end)/old_seconds)-2
 head=W.head(8*N+2048);Y=np.frombuffer(raw,dtype=np.uint8)
 count_start=perf_counter();count=np.bincount(Y,minlength=256);count_seconds=perf_counter()-count_start
 # Binary entropy is monotone in min(n,N-n); actual source support.
 order=sorted((i for i in range(256)if count[i]),key=lambda i:(-min(int(count[i]),N-int(count[i])),i))
 # Strictly sparse offered query bank (full 256*N forbidden here).
 cap=min(255,len(order),max(0,wall))
 L=H+1;flen=1<<(max(1,2*L-1)-1).bit_length()
 def extent(k):
  # Phase maxima: sparse retained floor grids, old NLL prefix, raw
  # observer prior resident; complete q^2 H cross moments, q H energy,
  # in-doc FFT complex vectors and actual integer scoring scratch.
  packet=8*N*k;prefix=8*(N+1);mom=32*(k*k+k)*L
  fft=32*k*flen+32*flen
  scratch=8*L*(16*k+64)
  stream=32*k*L+14*L
  return packet+max(prefix+old_resident+stream,mom+fft+scratch)
 # Use actual necessary count-pass timing as a transparent operation
 # cost proxy. FFT transform work is named, not counted as measured
 # wall. Two input precisions, at most ten directions (4 controls +
 # 3 per precision), two candidate rates each, profile plus complete
 # decoded score for each, and possible independent acceptance replay.
 fft_units=sum((lambda f:f*f.bit_length())(1<<(max(1,2*(b-a)-1)-1).bit_length())for a,b in zip(O,O[1:])if b-a>=2)
 def elapsed_proxy(k):
  # q^2 inverse transforms, q forward spectra per precision; each
  # directed score has up to D Taylor products and other vector ops.
  fft=2*fft_units*(k*k+2*k)
  passes=10*(1+2+2);score=N*k*passes*(12+4*D)
  return (k+1)*old_seconds+count_seconds*(fft+score)/max(1,N)
 head=W.head()
 while cap and (extent(cap)>head or elapsed_proxy(cap)>_remain(W.end)):cap-=1
 if not cap:return None,"no admissible sparse query plan under observed costs/headroom"
 S=tuple(sorted(order[:cap]))
 return dict(channels=S,N=N,H=H,short=min(H,max(1,old_context_depth(cp))),named_forecast=extent(cap),
  old_pass_seconds=old_seconds,old_resident=old_resident,query_work=N*cap,query_wall_proxy=(cap+1)*old_seconds,total_wall_proxy=elapsed_proxy(cap),source_count_seconds=count_seconds,fft_named_units=fft_units,
  source_count_support=len(order),plan_scope="entropy-priority offered sparse channels; not excluded remaining channels"),"eligible full-cost finite offer"

@dataclass
class Tape:
 cp:bytes;raw:bytes;O:tuple;S:tuple;lo:object;hi:object;upper:int;bits:int;receipt:dict
 def __post_init__(self):
  if self.lo.shape!=self.hi.shape or self.lo.shape!=(len(self.S),len(self.raw)):raise ValueError("full sparse source extent")
  self.Y=np.frombuffer(self.raw,dtype=np.uint8);self.index={c:i for i,c in enumerate(self.S)}
  self.lo.flags.writeable=False;self.hi.flags.writeable=False
 def probability(self,c,a,b):
  i=self.index[c];l=self.lo[i,a:b].astype(np.int64);h=np.minimum(Q,self.hi[i,a:b].astype(np.int64)+1)
  return l,h
 def quant(self,c,a,b,M):
  if Q%M:raise ValueError("actual dyadic input grid")
  if M==1:return (self.Y[a:b]==c).astype(np.int64) # full-support DGR
  div=Q//M;i=self.index[c];l=self.lo[i,a:b]//div;h=self.hi[i,a:b]//div
  if not np.array_equal(l,h):raise Refused("unresolved true integer floor")
  return (self.Y[a:b]==c).astype(np.int64)*M-l.astype(np.int64)

def collect(lib,cp,raw,O,P,W,memory):
 """Exactly one actual old replay. No target packet retained;
 every target still actually validated by native source traversal."""
 N=len(raw);S=P["channels"];k=len(S);L=P["H"]+1
 W.head(8*N*k+10*L);lo=np.empty((k,N),dtype=np.uint32);hi=np.empty_like(lo)
 scratch=np.empty(L,dtype=np.int64);dead=np.empty(L,dtype=np.bool_);posmask=np.empty(L,dtype=np.bool_)
 # m!=0 endpoint has e<=0 by actual normalized probability. Clip
 # before arithmetic to avoid MIN_INT exponent overflow. For e+B>=0
 # true m*2^(e+B)<=Q, so uint64 left shift is exact.
 def endpoint(m,e,dst):
  n=len(m);s=scratch[:n];d=dead[:n];p=posmask[:n];u=s.view(np.uint64)
  np.greater(e,-B,out=p)
  # Valid nonzero native endpoint must have exponent <=0.
  np.greater(e,0,out=d)
  if bool(np.any(d & (m!=0))):raise ArithmeticError("actual probability exponent")
  # First right-shift branch, including exactly zero rounded tiny
  # values. Clipped exponents avoid signed MIN overflow.
  np.clip(e,-B-64,0,out=s);np.add(s,B,out=s);np.less_equal(s,-64,out=d)
  np.negative(s,out=s);np.clip(s,0,63,out=s);np.right_shift(m,u,out=u);np.copyto(u,np.uint64(0),where=d)
  np.copyto(dst,u,casting="unsafe")
  # Positive exponent shift fits true <=Q; calculate in the reusable
  # work vector and overwrite only the positive-shift branch.
  np.clip(e,-B,0,out=s);np.add(s,B,out=s);np.left_shift(m,u,out=u)
  # For unused negative-shift rows, u may overflow, but not read.
  np.copyto(dst,u,where=p,casting="unsafe")
  if bool((dst>Q).any()):raise ArithmeticError("actual probability endpoint")

 pos=0;calls=0
 def sink(e0,en,q0,qn,view,targets):
  nonlocal pos,calls
  if e0!=pos or q0!=e0*k or qn!=en*k or len(view)!=32*qn or len(targets):raise ArithmeticError("actual singleton packet extent")
  A=np.frombuffer(view,dtype=R32).reshape(en,k)
  for a in range(0,en,L):
   b=min(en,a+L);x=e0+a;z=e0+b
   for j in range(k):
    endpoint(A["lm"][a:b,j],A["le"][a:b,j],lo[j,x:z]);endpoint(A["hm"][a:b,j],A["he"][a:b,j],hi[j,x:z])
    if bool((lo[j,x:z]>hi[j,x:z]).any()):raise ArithmeticError("actual DGR interval")
   _remain(W.end)
  pos+=en;calls+=1
 # Scratch exists before native observer admission; subtract room for
 # bounded positive-shift subset temporaries (8+8+4+4 per row).
 cap=max(1,memory-8*N*k-10*L-4*L)
 sched=Schedule(raw,O,[SetQuery(masks=tuple(1<<c for c in S))],[(0,N,0)],cap,_remain(W.end),physical_limit=W.as_limit)
 if sched.plan_masks(0)!=tuple(1<<c for c in S):raise ArithmeticError("canonical selected byte order")
 # Request only one max-doc chunk, not N*256; callback scratch actual.
 res=export(lib,cp,raw,O,sched,cap,_remain(W.end),full_targets=False,selected_targets=False,prefix_bits=35,
  physical_limit=W.as_limit,sink=sink,stream_bytes=32*k*L)
 receipt=dict(res.receipt,consumer_q30_bytes=8*N*k,consumer_scratch_bytes=14*L,consumer_calls=calls)
 if not res.complete or pos!=N:res.close();raise Refused(("actual sparse packet incomplete",receipt))
 upper=res.raw_upper;res.close()
 return Tape(cp,raw,O,S,lo,hi,upper,35,receipt)

# Conventional exact proper correction. Static row or unrestricted
# previous-byte rows (including BOS), all omitted exponent fields 0.
@dataclass(frozen=True)
class Control:
 base:bytes;O:tuple;order:int;rows:tuple;rate:F
 def __post_init__(self):
  object.__setattr__(self,"rate",asrat(self.rate))
  if type(self.base)is not bytes or not self.base.startswith((b"DGR1",b"DPR1")):raise ValueError("actual control base")
  if self.order not in(0,1)or tuple(sorted(set(self.O)))!=self.O or not self.O or any(not 0<=y<256 for y in self.O)or self.rate<=1:raise ValueError("actual conventional correction")
  prev=-1
  for k,v in self.rows:
   if type(k)is not int or not prev<k<=(0 if self.order==0 else 256)or len(v)!=len(self.O)or not any(v)or any(type(g)is not int for g in v):raise ValueError("canonical correction rows")
   prev=k
 def wire(self):
  return b"ICP1"+blob(self.base)+blob(bytes(self.O))+bytes([self.order])+uv(len(self.rows))+b"".join(uv(k)+uv(sum(x!=0 for x in a))+b"".join(uv(j)+zz(x)for j,x in enumerate(a)if x)for k,a in self.rows)+uv(self.rate.numerator)+uv(self.rate.denominator)
 @classmethod
 def read(cls,w):
  R=Code(w)
  if R.raw(4)!=b"ICP1":raise ValueError("actual conventional CP")
  base=R.b();O=tuple(R.b());d=R.raw(1)[0];rows=[]
  for _ in range(R.u()):
   k=R.u();a=[0]*len(O);seen=set()
   for _ in range(R.u()):
    j=R.u();x=unzz(R)
    if j>=len(a)or j in seen or not x:raise ValueError("actual sparse control row")
    seen.add(j);a[j]=x
   rows.append((k,tuple(a)))
  r=F(R.u(),R.u());R.done();v=cls(base,O,d,tuple(rows),r)
  if v.wire()!=w:raise ValueError("canonical exact control")
  return v
 def withrate(self,r):return Control(self.base,self.O,self.order,self.rows,r)

class ControlExact:
 def __init__(self,M,R,W,limb=None):
  if R.route!="exact"or R.cp!=M.base:raise ValueError("actual exact DGR control")
  self.M=M;self.q=Query(R,W);self.limb=limb;self.D=dict(M.rows);self.reset()
 def reset(self):self.q.reset();self.s=256
 def logits(self):return dict(zip(self.M.O,self.D.get(self.s if self.M.order else 0,(0,)*len(self.M.O))))
 def law(self):
  from dgr_innovation_readout import powers
  a=tuple(self.q.exact(c)for c in range(256));w=powers(self.M.rate,self.logits(),self.limb);z=sum(p*w.get(c,1)for c,p in enumerate(a))
  if sum(a)!=1:raise ArithmeticError("actual old exact law")
  return tuple(limited(p*w.get(c,1)/z,self.limb)for c,p in enumerate(a))
 weights=law
 def observe(self,y):
  from dgr_innovation_readout import powers
  w=powers(self.M.rate,self.logits(),self.limb);a={c:self.q.exact(c)for c in set(w)|{y}};z=1+sum(a[c]*(v-1)for c,v in w.items());p=limited(a[y]*w.get(y,1)/z,self.limb);self.q.update(y);self.s=y;return p
 def close(self):self.q.R.close()

def read(w):
 return Control.read(w)if w.startswith(b"ICP1")else Model.read(w)
def open_exact(w,lib,memory,W,horizon,limb=None):
 """Strong exact raw generation/selected observer fallback; actual
 old exact route and limb/AS/refusal remain part of its price."""
 if w.startswith((b"DGR1",b"DPR1")):return NativeDGRReplay(lib,w,memory,_remain(W.end),horizon=horizon,route="exact")
 M=read(w);R=NativeDGRReplay(lib,M.base,memory,_remain(W.end),horizon=horizon,route="exact")
 try:return ControlExact(M,R,W,limb)if isinstance(M,Control)else ExactReader(M,R,W,limb=limb)
 except BaseException:R.close();raise

def controls(T,W):
 """Same actual selected alphabet; source diagonal-Newton proposal
 for all static and previous-byte conditional rows, actual one-byte
 signed coefficient plateau. Full nonlinear exact score later."""
 n=len(T.S);V=np.zeros((257,n));G=np.zeros_like(V)
 for a,b in zip(T.O,T.O[1:]):
  if a==b:continue
  W.charge((b-a)*n)
  z=np.empty(b-a,dtype=np.int64);z[0]=256;z[1:]=T.Y[a:b-1]
  for j,c in enumerate(T.S):
   l,h=T.probability(c,a,b);p=(l.astype(np.float64)+h)/(2*Q);o=T.Y[a:b]==c
   G[:,j]+=np.bincount(z,weights=o-p,minlength=257);V[:,j]+=np.bincount(z,weights=p*(1-p),minlength=257)
 for d,g,v in [(0,G.sum(axis=0,keepdims=True),V.sum(axis=0,keepdims=True)),(1,G,V)]:
  r=np.divide(g,v,out=np.zeros_like(g),where=v>0)
  mx=float(np.max(np.abs(r)))
  if not math.isfinite(mx)or mx==0:continue
  w=np.rint(r*(63/mx)).astype(np.int64);rows=tuple((i,tuple(map(int,row)))for i,row in enumerate(w)if row.any())
  tag="static-odds"if d==0 else"previous-byte-odds"
  if rows:yield (tag+"-newton",Control(T.cp,T.S,d,rows,F(2)))
  sign=np.sign(g).astype(np.int64);S=tuple((i,tuple(map(int,row)))for i,row in enumerate(sign)if row.any())
  if S and S!=rows:yield (tag+"-sign",Control(T.cp,T.S,d,S,F(2)))

def quant_precision(T):
 """Minimum dyadic proposal precision at which an observed lower
 endpoint witnesses nonzero forecast subtraction. Smaller grids
 with ambiguous true floors remain unresolved. Drop ambiguous
 channels, not events."""
 top=max(int(x.max())for x in T.lo);M=2
 while M<=Q and top<Q//M:M*=2
 if M>Q:return 1,()
 I=tuple(c for c in T.S if np.array_equal(T.lo[T.index[c]]//(Q//M),T.hi[T.index[c]]//(Q//M)))
 I=tuple(c for c in I if int(T.lo[T.index[c]].max())>=Q//M)
 return M,I

def moments(T,I,M,W):
 """All actual within-document lags via zero-padded FFT. This
 is approximate OFFER ordering only: never a source score, exact
 sign, rank/law identity, or exclusion. No arbitrary lag grid."""
 H=max(b-a for a,b in zip(T.O,T.O[1:]))-1;O=T.S
 m,n=len(I),len(O);W.head(8*(m*n+m)*(H+1))
 A=np.zeros((m,n,H+1));E=np.zeros((m,H+1))
 for a,b in zip(T.O,T.O[1:]):
  L=b-a
  if L<2:continue
  f=1<<(2*L-2).bit_length();W.head(32*(m+n+2)*f+16*L)
  X=[]
  for i,c in enumerate(I):
   x=T.quant(c,a,b,M).astype(np.float64);E[i,1:L]+=np.cumsum(x*x)[:L-1][::-1];X.append(np.fft.rfft(x,n=f))
  for j,c in enumerate(O):
   l,h=T.probability(c,a,b);r=(T.Y[a:b]==c)-(l.astype(np.float64)+h)/(2*Q);z=np.fft.rfft(r,n=f)
   for i,x in enumerate(X):
    A[i,j,:L]+=np.fft.irfft(x.conjugate()*z,n=f)[:L];W.charge(f)
  _remain(W.end)
 return A,E

def make_filter(I,O,M,a,d,D,W):
 bits=M.bit_length()+1;R=Readout(len(D),len(O),"direct",tuple(tuple(map(int,x))for x in D))
 return Filter(tuple(I),tuple(O),M,bits,tuple(a),d,R)

def offers(T,I,M,A,E,short,W,tag):
 """Complete available lag spectrum, compact offered directions.
 Full short-FIR Newton proxy; best long isolated lag by estimated
 gain less proved minimum per-lag wire cost; long-only leaky delay
 fitted to all remaining lag correlations. Unoffered alternatives
 explicitly unresolved. Data-derived scalar recurrence, not hidden
 process identification."""
 m,n,H1=A.shape;H=H1-1;h=min(short,H)
 W.head(32*m*n*max(1,h)+32*H1)
 if h:
  V=np.divide(A[:,:,1:h+1],E[:,None,1:h+1],out=np.zeros((m,n,h)),where=E[:,None,1:h+1]>0)
  mx=float(np.max(np.abs(V)))
  if math.isfinite(mx)and mx>0:
   D=np.rint(V.transpose(2,0,1).reshape(h*m,n)*(63/mx)).astype(np.int64)
   if D.any():yield tag+"-all-short-FIR",make_filter(I,T.S,M,(0,)*h,1,D,W)
 if h==H:return
 # Actual rank proxy from directional gain seed and mandatory r
 # coefficients + r readout row fields. Not a safe exclusion.
 # A single-input single-output FIR has at least two bytes per
 # lag (one coefficient and one sparse row-count). Safe affordability
 # screen of that explicit code, not a memory or law lower bound.
 maxlag=min(H,T.upper//(16*(1<<T.bits)))
 winner=None
 if maxlag>h:
  price=16*np.arange(h+1,maxlag+1,dtype=np.float64)
  for i in range(m):
   for j in range(n):
    x=A[i,j,h+1:maxlag+1];v=E[i,h+1:maxlag+1]
    R=np.divide(x*x,v,out=np.zeros_like(x),where=v>0)*(.5/math.log(2))-price
    k=int(np.argmax(R));z=float(R[k])
    if math.isfinite(z)and (winner is None or z>winner[0]):winner=(z,i,j,h+1+k)
    W.charge(len(R))
 if winner is not None:
  _,i,j,l=winner
  if A[i,j,l]!=0:
   D=np.zeros((l,1),dtype=np.int64);D[-1,0]=1 if A[i,j,l]>0 else -1
   yield tag+"-long-isolated-lag",make_filter((I[i],),(T.S[j],),M,(0,)*l,1,D,W)

 # Infer scalar leaky continuation per strongest aggregate
 # residual pair. Start after short horizon; no rate/orbit gate.
 winner=None
 for i in range(m):
  for j in range(n):
   x=A[i,j,h+1:];z=float(np.sum(np.abs(x)))
   if math.isfinite(z)and (winner is None or z>winner[0]):winner=(z,i,j)
   W.charge(len(x))
 if winner is None:return
 _,i,j=winner;x=A[i,j,h+1:]
 den=float(np.dot(x[:-1],x[:-1]));num=float(np.dot(x[:-1],x[1:]));rho=max(-1,min(1,num/den))if den else 0
 if not math.isfinite(rho)or not rho:return

 # Largest ULEB one-byte denominator; primitive signed numerator
 # may require a second byte, actual code prices it.
 q=F(rho).limit_denominator(127)
 if not q:return
 r=h+1
 if r>T.upper//(16*(1<<T.bits)):return
 D=np.zeros((r,1),dtype=np.int64)
 z=float(np.dot(x,np.power(float(q),np.arange(H-h,dtype=np.int64))))
 if not math.isfinite(z)or not z:return
 D[-1,0]=1 if z>0 else -1
 yield tag+"-long-leaky-recurrence",make_filter((I[i],),(T.S[j],),M,(0,)*(r-1)+(q.numerator,),q.denominator,D,W)

class Logits:
 """Decode actual model and independently replay full current-prefix
 state. Native sparse FIR / generic recurrence selected by actual
 operations; integer range/extent proof is admission, not truncation."""
 def __init__(self,T,M,lib,W):
  self.T=T;self.M=M;self.W=W
  if M.base!=T.cp:raise ValueError("actual immutable old CP")
  if isinstance(M,Control):
   self.O=M.O;self.table=np.zeros((257,len(M.O)),dtype=np.int64)
   for k,v in M.rows:self.table[k]=v
   self.maxabs=max((abs(x)for k,v in M.rows for x in v),default=0)
  else:
   f=M.f;self.O=f.outputs;n=len(self.O);D=f.L.matrix();E=[(i,j,v)for i,a in enumerate(D)for j,v in enumerate(a)if v]
   self.maxabs=f.K*max((sum(abs(a[j])for a in D)for j in range(n)),default=0)
   if f.d>I64 or any(abs(a)>I64 for a in f.a)or any(abs(v)>I64 for i,j,v in E)or self.maxabs>I64:raise Refused("actual feature accumulator width")
   self.f=f;self.c=np.array([T.index[c]for c in f.inputs],dtype=np.uint64);self.labels=np.array(f.inputs,dtype=np.uint8)
   self.a=np.array(f.a,dtype=np.int64);self.rows=np.array([i for i,j,v in E],dtype=np.uint64)
   self.cols=np.array([j for i,j,v in E],dtype=np.uint64);self.val=np.array([v for i,j,v in E],dtype=np.int64)
   self.native=lib.ir_logits;U=C.c_uint64;P=C.c_void_p
   self.native.argtypes=[P,U,P,P,U,U,P,P,U,U,U,U,P,U,P,P,P,U,U,P,C.c_double];self.native.restype=C.c_int
   self.W.head(8*f.state_values+8*len(f.inputs)+16*n)
  self.J=tuple(T.index[c]for c in self.O);self.target=np.full(256,-1,dtype=np.int64)
  for j,c in enumerate(self.O):self.target[c]=j
  self.range=2*self.maxabs
  # All score products/sums use the true normalized selected mass
  # bound sum rounded endpoints <=Q+num_outputs, with one signed
  # target subtraction and squared range.
  if self.maxabs and (2*self.maxabs*(Q+len(self.O)+1)>I64 or self.range**2>I64):raise Refused("actual directed score machine width")
 def doc(self,a,b):
  n=len(self.O);L=b-a
  self.W.head(8*L*(16*n+64)+8*(getattr(getattr(self,"f",None),"state_values",0)))
  self.W.charge(L*n)
  if isinstance(self.M,Control):
   if self.M.order==0:g=np.broadcast_to(self.table[0],(L,n))
   else:
    z=np.empty(L,dtype=np.int64);z[0]=256;z[1:]=self.T.Y[a:b-1];g=self.table[z]
  else:
   f=self.f;g=np.empty((L,n),dtype=np.int64);p=lambda x:C.c_void_p(x.ctypes.data)
   rc=self.native(p(self.T.Y[a:b]),L,p(self.T.lo),p(self.T.hi),len(self.T.raw),a,p(self.c),p(self.labels),len(f.inputs),f.M,len(f.a),f.K,p(self.a),f.d,p(self.rows),p(self.cols),p(self.val),len(self.val),n,p(g),_remain(self.W.end))
   if rc:raise Refused(("actual decoded feature replay refused",int(rc)))
  j=self.target[self.T.Y[a:b]];y=np.zeros(L,dtype=np.int64);k=np.flatnonzero(j>=0);y[k]=g[k,j[k]]
  return g,y

def pgrid(T,J,a,b,shift=0):
 L=b-a;scale=Q>>shift
 lo=np.empty((L,len(J)),dtype=np.int64);hi=np.empty_like(lo)
 for j,k in enumerate(J):
  lo[:,j]=T.lo[k,a:b]>>shift
  # Exact outward ceil from floor(upper) +1, then outward shift.
  u=np.minimum(Q,T.hi[k,a:b].astype(np.int64)+1)
  hi[:,j]=(u+(1<<shift)-1)>>shift
 if bool(np.any(lo>hi))or bool(np.any(lo.sum(axis=1)>scale)):raise ArithmeticError("actual normalized old probability box")
 return lo,hi

def directed_dot(g,l,h,scale,r):
 """Directed expectation numerator under actual whole normalized
 old row. Fast narrow-box sum only with proved ACTUAL endpoint mass
 width. Otherwise cap each nonnegative upper contribution at the
 actual row max coefficient*scale, using alternating columns.
 This saturating upper is valid for true p by total mass <=1."""
 if 2*r*(scale+g.shape[1]+1)>I64:raise Refused("actual dot machine width")
 if bool(np.all(h.sum(axis=1)<=scale+g.shape[1])):
  return (g*np.where(g>=0,l,h)).sum(axis=1),(g*np.where(g>=0,h,l)).sum(axis=1)
 p=np.maximum(g,0);n=np.maximum(-g,0)
 def upper(v):
  cap=v.max(axis=1)*scale;z=np.zeros(len(v),dtype=np.int64)
  for j in range(v.shape[1]):z=np.minimum(cap,z+v[:,j]*h[:,j])
  return z
 return (p*l).sum(axis=1)-upper(n),upper(p)-(n*l).sum(axis=1)

@dataclass(frozen=True)
class Profile:
 slo:F;shi:F;V:F;S:F;H:F;upper:int;upper_scope:str;range:int;events:int

def profile(T,M,lib,W):
 A=Logits(T,M,lib,W);r=A.maxabs;n=len(A.O);slo=shi=v=S=H=debit=0;N=0;dual=True
 # Largest actual nominal grid whose squared mean fits int64.
 fmax=math.isqrt(I64)//max(1,r);shift=max(0,B-(max(1,fmax).bit_length()-1));z=Q>>shift
 for a,b in zip(T.O,T.O[1:]):
  if a==b:continue
  g,y=A.doc(a,b);l,h=pgrid(T,A.J,a,b);L=b-a
  e0,e1=directed_dot(g,l,h,Q,r)
  slo+=isum(Q*y-e1,2*r*(Q+n));shi+=isum(Q*y-e0,2*r*(Q+n))
  m=np.minimum(0,g.min(axis=1));p=np.maximum(0,g.max(axis=1));v+=isum((p-m)**2,A.range**2)
  if dual:
   u,w=pgrid(T,A.J,a,b,shift);cl=z-w.sum(axis=1);cb=z-u.sum(axis=1)
   if bool(np.any(cl<=0)):dual=False
   else:
    mu=(u*g).sum(axis=1);H0=z*(u*g*g).sum(axis=1)-mu*mu
    if bool(np.any(H0<0)):raise ArithmeticError("actual integer nominal covariance")
    S+=isum(z*y-mu,2*z*r);H+=isum(H0,z*z*r*r)
    # b_i <= true B_i; only complement can contribute debit.
    gap=(cb-cl)*z;debit+=isum((gap+cl-1)//cl,z*z)
  N+=L;_remain(W.end)
 if N!=len(T.raw):raise ArithmeticError("complete profile")
 S0=F(S,z);H0=F(H,z*z);sc="actual complete raw NLL upper";U=T.upper
 if shi<=0:U=min(U,0);sc="exact nonpositive tangent for all positive rates"
 elif dual and (H0>0 and abs(S0/H0)*A.range<=1 or H0==0 and S0==0):
  u=F(3,2)*((S0*S0/H0 if H0 else 0)+F(debit,z))*(1<<T.bits)
  U=min(U,cceil(u.numerator,u.denominator));sc="positive variational all-real rate upper (fixed direction)"
 else:S0=H0=F(0)
 return Profile(F(slo,Q),F(shi,Q),F(v,4),S0,H0,U,sc,A.maxabs,N)

def weight_grid(r,g):
 """Positive outward repeated squaring, no huge exact r**g limb.
 Extra internal grid bits depend on actual exponent width. Exact
 enclosure, no claim fixed precision sufficient for every decision."""
 if g==0:return Q,Q
 x=abs(int(g));v=r if g>0 else 1/r;P=Q<<x.bit_length()
 l=v.numerator*P//v.denominator;h=cceil(v.numerator*P,v.denominator);a=b=P
 while x:
  if x&1:a=a*l//P;b=cceil(b*h,P)
  x>>=1
  if x:l=l*l//P;h=cceil(h*h,P)
 return max(Q//2,a*Q//P),min(2*Q,cceil(b*Q,P))
def weight_rows(r,g,W):
 v,J=np.unique(g,return_inverse=True);W.charge(len(v));a=[];b=[]
 for x in v:
  l,h=weight_grid(r,int(x))
  if not Q//2<=l<=h<=2*Q:raise ArithmeticError("actual finite odds enclosure")
  a.append(l);b.append(h)
 return np.array(a,dtype=np.int64)[J].reshape(g.shape),np.array(b,dtype=np.int64)[J].reshape(g.shape)

# ln(z/Q), |(z-Q)/(z+Q)|<=1/3. Choose smallest truncation
# with normalized natural log tail <1 integer tick.
D=0
while 3*Q>=3**(2*D+1):D+=1
def log_grid(z):
 if bool(np.any(z<Q//2))or bool(np.any(z>2*Q)):raise ArithmeticError("actual positive bounded score normalization")
 u=np.abs(z-Q)*Q;d=z+Q;l=u//d;h=(u+d-1)//d
 ll=l*l//Q;hh=(h*h+Q-1)//Q
 a=l.copy();b=h.copy();L=np.zeros_like(z);H=np.zeros_like(z)
 for j in range(D):
  k=2*j+1;L+=a//k;H+=(b+k-1)//k
  if j+1<D:a=a*ll//Q;b=(b*hh+Q-1)//Q
 L*=2;H=H*2+1
 return np.where(z>=Q,L,-H),np.where(z>=Q,H,-L)
ln2=tuple(int(v[0])for v in log_grid(np.array([2*Q],dtype=np.int64)))

def withrate(M,r):
 return M.withrate(r)if isinstance(M,Control)else Model(M.base,M.f,r)
def score(T,M,lib,W):
 """Complete directed exact-semantics raw score. Every old P bound
 from actual selected native replay, full denominator including
 complement, true quantized state; no FFT/float authority."""
 A=Logits(T,M,lib,W);r=A.maxabs;n=len(A.O)
 if M.rate-1>F(1,2*max(1,r)):raise Refused("actual directed bounded-log score route; exact reference fallback")
 N=G=lo=hi=0
 for a,b in zip(T.O,T.O[1:]):
  if a==b:continue
  g,y=A.doc(a,b);l,h=pgrid(T,A.J,a,b);w0,w1=weight_rows(M.rate,g,W)
  d0=w0-Q;d1=w1-Q
  x,_=directed_dot(d0,l,h,Q,Q)
  _,z=directed_dot(d1,l,h,Q,Q)
  # Known convex hull [1/2,2], true normalized old law.
  v=np.maximum(Q//2,Q+x//Q);u=np.minimum(2*Q,Q+(z+Q-1)//Q)
  if bool(np.any(v>u)):raise ArithmeticError("actual denominator enclosure")
  v0,_=log_grid(v);_,v1=log_grid(u)
  lo+=isum(v0,Q);hi+=isum(v1,Q);G+=isum(y,r);N+=b-a
  _remain(W.end)
 if N!=len(T.raw):raise ArithmeticError("actual complete replay")
 # Numerator log2 rate: exact rational directed ticks at additional
 # width to avoid accumulating |sum logits| rounding; denominator
 # natural logs converted by actual directed ln2.
 bits=T.bits;scale=1<<bits;extra=abs(G).bit_length()+1
 a,b=ticks(M.rate,bits+extra);a,b=(a*G,b*G)if G>=0 else (b*G,a*G)
 a=F(a,1<<extra);b=F(b,1<<extra)
 v0=min(F(lo*scale,d)for d in ln2);v1=max(F(hi*scale,d)for d in ln2)
 x=a-v1;z=b-v0;ll=x.numerator//x.denominator;hh=cceil(z.numerator,z.denominator)
 w=M.wire();fee=8*(len(w)-len(T.cp))*scale
 if ll>min(hh,T.upper):raise ArithmeticError("source score and actual NLL enclosure disagree")
 return dict(raw_lo=ll,raw_hi=min(hh,T.upper),paid_lo=ll-fee,paid_hi=min(hh,T.upper)-fee,fee=fee,bytes=len(w),events=N,
  state_bytes=(0 if M.order==0 else 2)if isinstance(M,Control)else M.f.state_payload,
  named_mult=(0 if isinstance(M,Control)else M.f.L.named_mult()),
  source_native_state_bytes=(0 if isinstance(M,Control)else 8*M.f.state_values+8*len(M.f.inputs)+16*len(M.f.outputs)),
  source_native_readout_terms=(0 if isinstance(M,Control)else len(A.val)),
  state_scope="portable logical packed state (native source arrays and exact Python fallback separately priced)",score_route="positive fixed grid integer directed complete decoded feature replay")

def rates(P,M):
 if P.shi<=0 or not P.range:return ()
 # Every source candidate in this route has |log odds|<=1/2 at
 # all possible bounded states, ensuring finite fixed-grid scoring.
 cap=F(1,2*P.range);D=set()
 z=gain_seed(P.slo,P.V)
 if z is not None:D.add(positive_step(min(cap,z[0]-1)))
 if P.S>0 and P.H>0:D.add(positive_step(min(cap,P.S/P.H)))
 if not D and P.shi>0 and P.V>0:D.add(positive_step(min(cap,P.shi/(2*P.V))))
 return tuple(1+x for x in sorted(D)if x>0)

def categorical_upper(T,W):
 """Optional strong conventional all-real previous-byte (and
 static subset) correction upper, independent of code/optimizer.
 Positive exact variational witness per actual context. Raw NLL
 fallback if no positive witness; no universal short-state claim."""
 n=len(T.S);N=len(T.raw);m=257
 zmax=math.isqrt(I64//(4*max(1,N)));shift=max(0,B-(max(1,zmax).bit_length()-1));z=Q>>shift
 W.head(8*m*(n*n+2*n));G=np.zeros((m,n),dtype=np.int64);C0=np.zeros_like(G);R=np.zeros((m,n,n),dtype=np.int64);debit=0
 for a,b in zip(T.O,T.O[1:]):
  if a==b:continue
  L=b-a;W.head(8*L*(2*n+8));ctx=np.empty(L,dtype=np.int64);ctx[0]=256;ctx[1:]=T.Y[a:b-1];u,h=pgrid(T,range(n),a,b,shift)
  cl=z-h.sum(axis=1);cb=z-u.sum(axis=1)
  if bool(np.any(cl<=0)):return None,"no positive complement lower on nominal grid"
  debit+=isum(((cb-cl)*z+cl-1)//cl,z*z)
  for j,c in enumerate(T.S):
   np.add.at(G[:,j],ctx,z*(T.Y[a:b]==c).astype(np.int64)-u[:,j]);np.add.at(C0[:,j],ctx,u[:,j])
   for k in range(j+1):
    np.add.at(R[:,j,k],ctx,u[:,j]*u[:,k]);W.charge(L)
  _remain(W.end)
 q=F(debit,z)
 for i in range(m):
  if not G[i].any():continue
  A=tuple(tuple((z*int(C0[i,j])if j==k else 0)-int(R[i,max(j,k),min(j,k)])for k in range(n))for j in range(n));v=tuple(int(g)*z for g in G[i])
  a=solve(zip(A,v),n,W)
  if a is None or max((F(0),)+a)-min((F(0),)+a)>1:return None,"all-real categorical positive witness unavailable"
  x=sum(F(int(g),z)*t for g,t in zip(G[i],a))
  if x<0:raise ArithmeticError("actual nominal positive covariance")
  q+=x
 u=F(3,2)*q*(1<<T.bits)
 return min(T.upper,cceil(u.numerator,u.denominator)),"all real odds for every actual previous-byte/BOS row on selected outputs, free code comparator"

def choose(T,lib,W,plan,cp_cap,progress=None):
 """Stage conventional controls first, then same sparse support
 raw short and noncopy memory proposals. No source result ever
 labelled complete search over other lags/rates/architectures."""
 out=[];winner=None;best=0;besthi=0;scale=1<<T.bits;deferred=[]
 cp_cap=min(cp_cap,len(T.cp)+T.upper//(8*scale))
 def one(tag,obj):
  nonlocal winner,best,besthi
  start=perf_counter()
  try:
   minfee=8*(len(obj.wire())-len(T.cp))*scale # placeholder rate2/1 shortest actual fields
   if len(obj.wire())>cp_cap or T.upper-minfee<=best:
    out.append(dict(tag=tag,reason="complete raw upper/actual minimum fee",upper=T.upper-minfee));return
   P=profile(T,obj,lib,W)
   upper=P.upper-minfee
   out.append(dict(tag=tag,reason="complete direction profile",all_rate_paid_upper=upper,upper_scope=P.upper_scope,profile_events=P.events,seconds=perf_counter()-start))
   if upper<=best:
    out.append(dict(tag=tag,reason=P.upper_scope,upper=upper,seconds=perf_counter()-start));return
   for rate in rates(P,obj):
    M=withrate(obj,rate);w=M.wire();fee=8*(len(w)-len(T.cp))*scale
    if len(w)>cp_cap or P.upper-fee<=best:continue
    row=score(T,M,lib,W);row.update(tag=tag,seconds=perf_counter()-start,all_rate_paid_upper=P.upper-minfee,upper_scope=P.upper_scope)
    out.append(row)
    if row["paid_lo"]>best:
     # Verification is a necessary independent computation only
     # for a candidate that could replace the verified incumbent.
     v=read(w)
     if v.wire()!=w:raise ArithmeticError("actual portable decoded CP")
     check=score(T,v,lib,W)
     a=max(row["paid_lo"],check["paid_lo"]);b=min(row["paid_hi"],check["paid_hi"])
     if a>b:raise ArithmeticError("independent complete source receipts disagree")
     if a>best:
      rr=dict(row,paid_lo=a,paid_hi=b,independent_replay=check)
      winner=(w,rr);best=a;besthi=b
      if progress is not None:progress(w,rr)
   if not rates(P,obj):deferred.append((tag,"no certified rate witness; all other rate choices unresolved"))
  except (Refused,Unresolved,MemoryError,OverflowError)as e:deferred.append((tag,str(e)or type(e).__name__))
 try:
  for tag,c in controls(T,W):one(tag,c)
  # Both raw-history and quantized innovation controls by the SAME
  # actual support, complete lag extent and physical cap.
  for tag,M,I in [("raw",1,T.S),("innovation",*quant_precision(T))]:
   if not I:deferred.append((tag,"no admitted nontrivial exact integer floor on queried support"));continue
   A,E=moments(T,I,M,W)
   for name,f in offers(T,I,M,A,E,plan["short"],W,tag):
    obj=Model(T.cp,f,F(2));one(name,obj)
   del A,E
 except (Refused,Unresolved,MemoryError,OverflowError)as e:deferred.append(("remaining source offers",str(e)or type(e).__name__))
 if winner:w,row=winner
 else:w=T.cp;row=None

 # Honest matched overall resource cap and actual physical code
 # Pareto, not an assertion of all short-memory optimality.
 viable=[r for r in out if "paid_lo"in r];pareto=[]
 for r in viable:
  if not any(s["bytes"]<=r["bytes"]and s["state_bytes"]<=r["state_bytes"]and s["paid_lo"]>r["paid_hi"]for s in viable):pareto.append(dict(tag=r["tag"],bytes=r["bytes"],state_bytes=r["state_bytes"],paid_lo=r["paid_lo"],paid_hi=r["paid_hi"]))
 short_upper=[r.get("all_rate_paid_upper",r.get("upper",r.get("paid_hi")))for r in out if ("short-FIR"in r["tag"] or "odds"in r["tag"])]
 short_upper=[x for x in short_upper if x is not None]
 short_deferred=any("short-FIR"in str(x[0])or "odds"in str(x[0])or x[0]=="remaining source offers"for x in deferred)
 categorical=None;categorical_scope="not decision-relevant or insufficient measured reserve"
 if row and "innovation-long-"in row["tag"]:
  # No further native traversal. Only if comparing a verified
  # innovation winner could change the scope of the decision.
  measured=max((r.get("seconds",0)for r in out if "odds"in r["tag"]),default=0)
  if measured and _remain_safe(W.end)>measured*len(T.S):
   try:categorical,categorical_scope=categorical_upper(T,W)
   except (Refused,Unresolved,MemoryError,OverflowError)as e:categorical_scope="categorical bound unresolved: "+str(e)
 comparison=dict(categorical_all_real_free_code_upper=categorical,categorical_scope=categorical_scope,strictly_above_all_real_categorical=bool(row and categorical is not None and row["paid_lo"]>categorical),strictly_above_all_profiled_short_direction_uppers=bool(row and "innovation-long-"in row["tag"] and short_upper and not short_deferred and row["paid_lo"]>max(short_upper)),
  short_profiled_upper=max(short_upper,default=None),scope="profiled fixed-direction upper only; all other short transitions/weights remain unresolved")
 return w,dict(selected=row,offers=out,unresolved=deferred,pareto=pareto,comparison=comparison,search_scope="finite entropy-priority sparse channels; full observed lag spectrum approximate ordering; all unoffered directions/support/rates unresolved",cp_cap=cp_cap)

def main():
 p=argparse.ArgumentParser();p.add_argument("--base",required=True);p.add_argument("--raw",required=True);p.add_argument("--meta","--metadata",dest="meta",required=True)
 p.add_argument("--lib",required=True);p.add_argument("--feature-lib",required=True);p.add_argument("--out",required=True);p.add_argument("--report",required=True)
 p.add_argument("--seconds",type=float,required=True);p.add_argument("--memory",type=int,required=True);p.add_argument("--old-pass-seconds",type=float)
 p.add_argument("--old-resident",type=int,default=0);p.add_argument("--prior-report");p.add_argument("--same-framing",action="store_true")
 p.add_argument("--cp-cap",type=int)
 a=p.parse_args();start=START;cap=_hard_cap(a.memory,None);W=Work(start+a.seconds,cap)
 cp=Path(a.base).read_bytes()
 if not cp.startswith((b"DGR1",b"DPR1")) or not math.isfinite(a.seconds)or a.seconds<=0 or a.old_resident<0 or a.cp_cap is not None and a.cp_cap<len(cp):raise ValueError("actual frozen DGR CP/resource contract")
 # Safe baseline preserved on an external watchdog interruption.
 atomic(a.out,cp);w=cp;verified=[];oldsha=sha256(cp).hexdigest();prior_upper=None;source=None
 report=dict(base_bytes=len(cp),old_cp_sha256=oldsha,bits=35)
 try:
  raw,O,source=load_source(SimpleNamespace(raw=a.raw,metadata=a.meta))
  source["offsets_sha256"]=sha256(b"".join(int(x).to_bytes(8,"little")for x in O)).hexdigest()
  report.update(source=source,source_bytes=len(raw),docs=len(O)-1)
  sec=a.old_pass_seconds;resident=a.old_resident
  if a.prior_report:
   j=json.loads(Path(a.prior_report).read_text());ss=j.get("source")or {}
   if j.get("old_cp_sha256")!=oldsha or any(ss.get(k)!=source[k]for k in ("sha256","bytes","docs")) or not (ss.get("offsets_sha256")==source["offsets_sha256"]or a.same_framing):raise ValueError("actual prior source, CP and framing binding")
   q=j.get("native_packet_receipt")or {}
   if q.get("complete")and q.get("prefix_complete"):
    sec=float(j.get("stages",{}).get("frozen_dgr_packet_seconds",q.get("full_seconds",0)))
    z=q.get("native")or {}
    resident=max(resident,*[int(z.get("resident_"+k,0))+int(z.get("base_named_"+k,0))for k in ("start","end")])
    f=j.get("fit")or {};u=f.get("global_safe_upper");b=f.get("bits")
    if type(u)is int and u>=0 and type(b)is int and b>=0:prior_upper=cceil(u,1<<b)
    report["prior_binding"]="complete matching frozen old source receipt (framing hash or explicit same-framing owner contract)"
  elif sec is not None:report["prior_binding"]="caller-provided applicable measured traversal cost; forecast only, no score exclusion"
  cp_cap=a.cp_cap if a.cp_cap is not None else sys.maxsize
  plan,reason=source_plan(cp,raw,O,W,0 if sec is None else sec,resident,prior_upper,0,cp_cap)
  report["admission"]=reason
  if plan:
   report["plan"]={k:v for k,v in plan.items()if k!="channels"};report["plan"]["channel_count"]=len(plan["channels"])
   T=collect(a.lib,cp,raw,O,plan,W,a.memory);report["selected_ledger"]=T.receipt;report["raw_upper_ticks"]=T.upper
   feature=C.CDLL(a.feature_lib)
   def progress(q,r):
    nonlocal w
    atomic(a.out,q);w=q;rr=dict(r,cp_sha256=sha256(q).hexdigest(),full_seconds=perf_counter()-start);verified.append(rr)
    atomic_json(a.report+".verified.json",dict(source=source,old_cp_sha256=oldsha,verified=rr,bits=T.bits))
   w,q=choose(T,feature,W,plan,cp_cap,progress);report.update(q)
 except (Refused,Unresolved,MemoryError,OverflowError,OSError)as e:report["refused"]=type(e).__name__+": "+str(e)
 report.update(cp_bytes=len(w),cp_sha256=sha256(w).hexdigest(),accepted=w!=cp,verified=verified,full_seconds_before_finalization=perf_counter()-start,wall_scope="outer watchdog/process receipt includes final atomic fsync and library compilation separately",wall_contract=a.seconds,physical_as_limit=cap,named_work=W.n,named_peak_records=W.peak_records,**nowusage())
 # Private caller CP only; report aggregate, no raw/query/target rows.
 atomic(a.out,w);atomic_json(a.report,report)
if __name__=="__main__":main()
