"""Native streaming observer for a proper finite-word semantic renewal law.
Positive directed masses certify exact greedy; exact rational replay is
fallback, explicit resource refusal rather than approximate hidden choice.
"""
import ctypes as C,struct,sys,math
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from bisect import bisect_left,bisect_right
from time import perf_counter
from semantic_shared_renewal_io import R,U,Z,structure,Unresolved
from semantic_prefix_cuts import enc,divr,cmp
from raw_lexical_odds import get
from raw_record_schema import readfield

class GenStats(C.Structure):
 _fields_=[(k,U)for k in ('bytes','queries','ambiguous','peak_pending','peak_native_bytes','peak_copy','S_payload','S_nodes','S_ring','S_index_queries','S_scan_queries','S_scan_bytes','S_updates','S_drops','ppm_used','ppm_dropped')]

def parse_base(z):
 assert z[:4]==b'AIPC';p=4;n,p=get(z,p);B=z[p:p+n];p+=n;K,p=get(z,p);a,p=get(z,p);b,p=get(z,p);assert p==len(z)and B[:4]==b'PPM2';d,v=get(B,4);cap,v=get(B,v);assert v==len(B);return d,cap,K,a,b

def packet(law):
 P=Counter()
 for w,p in law:
  assert isinstance(w,bytes)and w and F(p)>0;P[w]+=F(p)
 if P:assert sum(P.values())==1
 return b'NOL1'+struct.pack('<Q',len(P))+b''.join(struct.pack('<Q',len(w))+w+enc(p)for w,p in sorted(P.items()))

class OnlineGen:
 def __init__(self,lib,base,gate,horizon,memory):
  self.lib=C.CDLL(str(Path(lib).resolve()));self.h=None;self.lib.semgen_new.restype=Z;self.lib.semgen_new.argtypes=[Z,U,U,U,U,U,Z];self.lib.semgen_free.argtypes=[Z];self.lib.semgen_free.restype=None
  for k,a in [('semgen_launch',[Z,Z,U]),('semgen_weights',[Z,Z]),('semgen_greedy',[Z,Z]),('semgen_observe',[Z,C.c_uint,Z]),('semgen_mass',[Z,Z]),('semgen_stats',[Z,Z])]:f=getattr(self.lib,k);f.restype=C.c_int;f.argtypes=a
  rc=C.c_int();self.h=self.lib.semgen_new(C.c_char_p(base),len(base),*gate,horizon,memory,C.byref(rc));
  if not self.h:raise Unresolved(('native online prepare',rc.value))
 def call(self,k,*a):
  rc=getattr(self.lib,k)(self.h,*a)
  if rc:raise Unresolved((k,rc))
 def launch(self,law):z=packet(law);self.call('semgen_launch',C.c_char_p(z),len(z))
 def weights(self):a=(R*256)();self.call('semgen_weights',a);return tuple(v.pair()for v in a)
 def greedy(self):a=C.c_int();self.call('semgen_greedy',C.byref(a));return a.value
 def observe(self,c):a=R();self.call('semgen_observe',c,C.byref(a));return a.pair()
 def mass(self):a=(R*2)();self.call('semgen_mass',a);return tuple(x.pair()for x in a)
 def stats(self):a=GenStats();self.call('semgen_stats',C.byref(a));return structure(a)
 def close(self):
  if self.h:self.lib.semgen_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass

class ExactPPM:
 def __init__(self,d,cap):self.d=d;self.cap=cap//12;self.used=2;self.dropped=0;self.rows={b'':Counter()};self.named=sys.getsizeof(self.rows)+sys.getsizeof(self.rows[b''])
 def update(self,raw,c):
  for n in range(min(self.d,len(raw))+1):
   k=bytes(raw[len(raw)-n:])if n else b''
   if k not in self.rows:
    if self.used+2>self.cap:self.dropped+=1;break
    self.rows[k]=Counter();self.used+=2;self.named+=sys.getsizeof(k)+sys.getsizeof(self.rows[k])+2*C.sizeof(C.c_void_p)
   r=self.rows[k]
   if c in r:r[c]+=1
   elif self.used<self.cap:r[c]=1;self.used+=1;self.named+=2*sys.getsizeof(c)+2*C.sizeof(C.c_void_p)
   else:self.dropped+=1
 def vec(self,raw):
  A=set(range(256));p=F(1);Z=[F(0)]*256
  for n in range(min(self.d,len(raw)),-1,-1):
   k=bytes(raw[len(raw)-n:])if n else b'';r=self.rows.get(k,{})
   V={c:r[c]for c in A if c in r};d=len(V)
   if not d:continue
   den=sum(V.values())+(0 if d==len(A)else d)
   for c,v in V.items():Z[c]=p*F(v,den)
   if d==len(A):return Z
   p*=F(d,den);A-=V.keys()
  for c in A:Z[c]=p/len(A)
  assert sum(Z)==1;return Z

class ExactFilter:
 """Independent exact rational online reference, position-indexed donor
 snapshots (no future positions in COPY), semantic residual mass.
 Named payload and deadline gate on actual work; exact or unresolved.
 """
 def __init__(self,base,gate,memory,seconds):
  d,cap,K,a,b=parse_base(base);self.ppm=ExactPPM(d,cap);self.K=K;self.a=a;self.b=b;self.ga,self.gb=gate;self.raw=bytearray();self.pos={};self.copy={};self.pending=Counter();self.A=self.T=F(1);self.fresh=();self.memory=memory;self.deadline=perf_counter()+seconds;self.named=0
 def check(self):
  # Named key/end-position storage; actual Fraction limb and Python
  # overhead measured by process RSS separately. Deadline governs replay.
  V=(self.A,self.T,*self.copy.values(),*self.pending.values());limbs=sum(sys.getsizeof(v)+sys.getsizeof(v.numerator)+sys.getsizeof(v.denominator)for v in V);
  if perf_counter()>self.deadline or self.named+self.ppm.named+limbs>self.memory:raise Unresolved('exact replay resource refusal')
 def launch(self,law):self.fresh=tuple(law);assert not law or sum(F(p)for w,p in law)==1
 def old(self):return self.A if not self.fresh else self.A*F(self.ga,self.ga+self.gb)
 def branches(self):
  t=len(self.raw);v=self.old();lit=v if not t or not self.b else v*F(self.a,self.a+self.b);D=min(t,self.K)*t-min(t,self.K)*(min(t,self.K)-1)//2;new=F(0)if not D or not self.b else v*F(self.b,(self.a+self.b)*D);P=dict(self.copy)
  if new:P[0]=new
  W=Counter(self.pending)
  if self.fresh:
   z=self.A*F(self.gb,self.ga+self.gb)
   for w,p in self.fresh:W[w]+=z*F(p)
  return lit,P,W
 def counts(self,w,u):
  z=self.pos.get(w)
  if z is None:return 0,0
  e,s=z;n=bisect_left(e,u);k=self.K-len(w)+1;m=bisect_right(e,u-k,0,n);return n,m*k+(n-m)*u-(s[n]-s[m])
 def weights(self):
  self.check();l,P,W=self.branches();Z=[l*v for v in self.ppm.vec(self.raw)];t=len(self.raw)
  for age,z in P.items():
   p=bytes(self.raw[t-age:])if age else b''
   for c in range(256):
    a,b=self.counts(p+bytes([c]),t-age)
    if b:Z[c]+=z*b
  for w,v in W.items():Z[w[0]]+=v
  assert sum(Z)==self.T;return Z
 def observe(self,c):
  self.check();l,P,W=self.branches();z=self.ppm.vec(self.raw)[c]*l;a=t0=z;t=len(self.raw);Q={};N=Counter();q=bytes([c])
  for age,v in P.items():
   p=(bytes(self.raw[t-age:])if age else b'')+q;x,y=self.counts(p,t-age);a+=v*x;t0+=v*y
   if y>x:Q[age+1]=v
  for w,v in W.items():
   if w[0]!=c:continue
   t0+=v
   if len(w)==1:a+=v
   else:N[w[1:]]+=v
  assert 0<a<=t0;prob=t0/self.T;self.A=a;self.T=t0;self.copy=Q;self.pending=N;self.ppm.update(self.raw,c);self.raw.append(c)
  for n in range(1,min(len(self.raw),self.K)+1):
   w=bytes(self.raw[-n:]);v=self.pos.get(w)
   if v is None:v=([],[0]);self.pos[w]=v;self.named+=sys.getsizeof(w)+sys.getsizeof(v[0])+sys.getsizeof(v[1])
   e,s=v;e.append(t);s.append(s[-1]+t);self.named+=2*sys.getsizeof(t)+2*C.sizeof(C.c_void_p)
  self.fresh=();return prob

class FrameTracker:
 """Exact same causal marker/capture/native dispatch as frozen Frame/FCT1.
 No answer offsets/domain labels. Every external or generated byte treated
 alike; capture state persists through wrong model outputs.
 """
 def __init__(self,M):
  from phase74_context_router import ContextRoute
  from mixed_frame_phase73_model import arity
  from collections import deque
  self.M=M;self.F=M.frame if hasattr(M,'frame')else M;self.raw=bytearray();self.last=[0]*len(self.F.rules);self.H=[deque(maxlen=arity(self.F.decoded_modules[r.module]))for r in self.F.decoded_rules];self.law=();self.active=0;self.calls=0
 def append(self,c):
  from mixed_frame_phase73_model import native
  self.raw.append(c);i=len(self.raw);C0={};L={}
  for j,r in enumerate(self.F.decoded_rules):
   if not self.raw.endswith(r.marker):continue
   p=self.last[j];q=i-r.trim;self.last[j]=i;H=self.H[j]
   if q<p:H.clear();continue
   v=bytes(self.raw[p:q]);
   if not v:
    if r.mode==2:H.clear();continue
    if r.mode==1:continue
   H.append(v)
   if len(H)<H.maxlen:continue
   a=tuple(H);M=self.F.decoded_modules[r.module];self.calls+=1;l=native(M,a,r.app)
   if l is not None:C0[j]=a;L[j]=l
  if not L:self.law=();return
  A=tuple(sorted(L));w=self.M.weights(A,C0)if hasattr(self.M,'weights')else(1,)*len(A);d=sum(w);P=Counter()
  for j,p in zip(A,w):
   if p:
    for x,q in L[j]:P[x]+=F(p,d)*q
  assert sum(P.values())==1;self.active+=1;self.law=tuple(sorted(P.items()))
