"""Continuous raw prefix-cut consumer on retained native SIHandle.
Only observed tape cuts; alternative word continuation needs causal fork.
"""
import ctypes as C
from fractions import Fraction as F
from dataclasses import dataclass
from bisect import bisect_left
from math import gcd
from collections import defaultdict
import struct,hashlib
from time import perf_counter
from semantic_shared_renewal_batch import BatchPrepared
from semantic_shared_renewal_io import R,U,I,Z,structure,Unresolved
UI=C.c_uint32
class CutPrepStats(C.Structure):
 _fields_=[(k,U)for k in ("horizon","cuts","potential_pairs","strict_positive","aligned","direct_blocks","reverse_blocks","direct_tests","direct_byte_upper","reverse_byte_tests","reverse_onsets","named_peak","named_retained")]+[("seconds",C.c_double)]
class CutMass(C.Structure):
 _fields_=[(k,R)for k in ("complete","pending","total")]
class CutScoreStats(C.Structure):
 _fields_=[(k,U)for k in ("candidates","cuts","horizon","ports","old_complete","old_strict","semantic_complete","semantic_strict","inverse_steps","propagations","named_peak")]+[(k,C.c_double)for k in ("packet_seconds","score_seconds","total_seconds")]
assert tuple(map(C.sizeof,(CutPrepStats,CutMass,CutScoreStats)))==(112,96,112)

def exact(x):
 if type(x) not in (int,F):raise ValueError("exact rational mass")
 return F(x)
def ep(x,up):
 x=exact(x)
 if not x:return (0,0)
 if x<0:raise ValueError("nonnegative probability")
 n,d=x.numerator,x.denominator;e=n.bit_length()-d.bit_length()
 if (n<d<<e if e>=0 else n<<(-e)<d):e-=1
 s=63-e;a,b=(n<<s,d)if s>=0 else(n,d<<(-s));m,r=divmod(a,b)
 if up and r:m+=1
 if m>>64:m>>=1;s-=1
 if not -(1<<60)<=-s<=1<<60:raise Unresolved("prefix endpoint exponent")
 return m,-s
def enc(x):return struct.pack('<QqQq',*ep(x,False),*ep(x,True))
@dataclass(frozen=True)
class PrefixWire:
 wire:bytes
 source_sha256:str
 horizon:int
 strict_cuts:tuple|None

def table(raw,rows,*,cuts=None):
 """Exact rows (active onset, iterable(age,complete,strict)).
 Strict may omit unrequested cuts ONLY when declared cut list present.
 Active empty rows retained. Caller supplies proper full emitter law.
 """
 raw=bytes(raw);n=len(raw);rows=tuple(rows);Q=None if cuts is None else tuple(sorted(set(cuts)))
 if Q is not None and (not Q or any(type(t)!=int or not 0<=t<=n for t in Q)):raise ValueError("strict cut scope")
 z=bytearray(b'NPL1'+struct.pack('<QQQ',n,len(rows),0 if Q is None else len(Q)))
 if Q is not None:z+=b''.join(struct.pack('<I',t)for t in Q)
 prev=-1
 for i,T in rows:
  if type(i)!=int or not prev<i<n:raise ValueError("ordered active onsets")
  prev=i;terms=[];last=0
  for r,c,s in T:
   c,s=exact(c),exact(s)
   if type(r)!=int or not last<r<=n-i or min(c,s)<0 or c+s>1:raise ValueError("prefix masses/ages")
   last=r
   if c or s:terms.append(struct.pack('<I',r)+enc(c)+enc(s))
  z+=struct.pack('<QI',i,len(terms))+b''.join(terms)
 return PrefixWire(bytes(z),hashlib.sha256(raw).hexdigest(),n,Q)
def finite_rows(raw,launches,*,cuts=None,deadline=None,record_cap=None):
 """Launch laws already frozen from causal past; each (i, word/prob list).
 All matching prefix ages including later-divergent words.
 """
 raw=bytes(raw);Q=None if cuts is None else set(cuts);out=[];records=0
 for i,law in launches:
  if deadline is not None and perf_counter()>=deadline:raise Unresolved("prefix table deadline")
  if type(i)!=int or not 0<=i<len(raw):raise ValueError("onset")
  A=defaultdict(lambda:[F(0),F(0)]);total=F(0)
  for w,p in law:
   p=exact(p)
   if not isinstance(w,bytes)or not w or p<0:raise ValueError("nonempty proper emitter")
   total+=p
   if not p:continue
   for r in range(1,min(len(w),len(raw)-i)+1):
    if raw[i+r-1]!=w[r-1]:break
    if r==len(w):A[r][0]+=p
    elif Q is None or i+r in Q:A[r][1]+=p
  if total!=1:raise ValueError("proper finite law")
  T=tuple((r,*v)for r,v in sorted(A.items()));records+=len(T)
  if record_cap is not None and records>record_cap:raise Unresolved("prefix records")
  out.append((i,T))
 return tuple(out)

class PrefixBank:
 """Shared finite output trie; row weights in original word order."""
 def __init__(self,words):
  self.words=tuple(words)
  if not self.words or len(set(self.words))!=len(self.words)or any(not isinstance(w,bytes)or not w for w in self.words):raise ValueError("distinct nonempty words")
  self.order=tuple(sorted(range(len(self.words)),key=self.words.__getitem__))
  self.child=[{}];self.lo=[0];self.hi=[len(self.words)];self.term=[None]
  for j,k in enumerate(self.order):
   v=0
   for c in self.words[k]:
    u=self.child[v].get(c)
    if u is None:
     u=len(self.child);self.child[v][c]=u;self.child.append({});self.lo.append(j);self.hi.append(j+1);self.term.append(None)
    else:self.hi[u]=j+1
    v=u
   self.term[v]=j
 def row(self,q):
  q=tuple(map(exact,q))
  if len(q)!=len(self.words)or min(q)<0 or sum(q)!=1:raise ValueError("proper bank row")
  a=tuple(q[k]for k in self.order);p=[F(0)]
  for x in a:p.append(p[-1]+x)
  return a,tuple(p)
 def terms(self,raw,i,row,*,cuts=None):
  a,p=row;v=0;out=[];Q=None if cuts is None else set(cuts)
  for r in range(1,len(raw)-i+1):
   v=self.child[v].get(raw[i+r-1])
   if v is None:break
   total=p[self.hi[v]]-p[self.lo[v]]
   if not total:break
   c=F(0)if self.term[v]is None else a[self.term[v]];s=total-c
   if Q is not None and i+r not in Q:s=F(0)
   if c or s:out.append((r,c,s))
  return tuple(out)
def provider_rows(raw,launches,*,cuts=None,deadline=None,record_cap=None):
 """Generic exact immutable mass(prefix,kind) emitter. Strict prefix
 equals inclusive prefix mass minus exact complete mass.
 """
 Q=None if cuts is None else set(cuts);out=[];records=0
 for i,L in launches:
  if type(i)!=int or not 0<=i<len(raw)or exact(L.mass(b"","prefix"))!=1 or exact(L.mass(b"","stop"))!=0:raise ValueError("proper nonempty provider")
  T=[];prev=F(1)
  for r in range(1,len(raw)-i+1):
   if deadline is not None and perf_counter()>=deadline:raise Unresolved("provider prefix deadline")
   w=raw[i:i+r];p=exact(L.mass(w,"prefix"));c=exact(L.mass(w,"stop"))
   if not 0<=c<=p<=prev:raise ValueError("proper provider prefix")
   s=p-c;prev=s
   if c or s and (Q is None or i+r in Q):T.append((r,c,s if Q is None or i+r in Q else F(0)))
   if not s:break
  records+=len(T)
  if record_cap is not None and records>record_cap:raise Unresolved("provider prefix records")
  out.append((i,tuple(T)))
 return tuple(out)

def nsl_from_rows(n,rows):
 """Existing final SIO compatibility; requires final strict mass."""
 z=bytearray(b'NSL1'+struct.pack('<Q',len(rows)))
 for i,T in rows:
  a=[]
  for r,c,s in T:
   if c:a.append((r,0,c))
   if s and i+r==n:a.append((r,1,s))
  z+=struct.pack('<QI',i,len(a))
  for r,k,x in sorted(a):z+=struct.pack('<IB',r,k)+enc(x)
 return bytes(z)
def batch_packet(heads,candidates):
 W=[];at={};R0=[]
 for h,a,b in candidates:
  if not 0<=h<len(heads)or type(a)!=int or type(b)!=int or min(a,b)<0 or not 0<a+b<(1<<64):raise ValueError("candidate")
  w=heads[h]
  if w not in at:at[w]=len(W);W.append(w)
  g=gcd(a,b);R0.append((at[w],a//g,b//g))
 if not R0:raise ValueError("candidate menu")
 z=bytearray(b'PCB1'+struct.pack('<QQ',len(W),len(R0)))
 for w in W:z+=struct.pack('<Q',len(w))+w
 for r in R0:z+=struct.pack('<IQQ',*r)
 return bytes(z)

ONE=(1<<63,-63);ZERO=(0,0)
def norm(m,e,up):
 if not m:return ZERO
 k=m.bit_length()-64
 if k<0:return m<<-k,e+k
 q,r=divmod(m,1<<k)
 if up and r:q+=1
 if q>>64:return 1<<63,e+k+1
 return q,e+k
def divs(a,b,up):
 if not b[0]:raise Unresolved("positive cylinder denominator")
 if not a[0]:return ZERO
 q,r=divmod(a[0]<<64,b[0])
 if up and r:q+=1
 return norm(q,a[1]-b[1]-64,up)
def muls(a,b,up):return norm(a[0]*b[0],a[1]+b[1],up)if a[0]and b[0]else ZERO
def divr(a,b):return divs(a[0],b[1],False),divs(a[1],b[0],True)
def mulr(a,b):return muls(a[0],b[0],False),muls(a[1],b[1],True)
def cmp(a,b):
 if not a[0]or not b[0]:return (a[0]>b[0])-(a[0]<b[0])
 return ((a[1],a[0])>(b[1],b[0]))-((a[1],a[0])<(b[1],b[0]))
def probability(r):
 if cmp(r[0],ONE)>0:raise AssertionError("probability lower >1")
 return r[0],ONE if cmp(r[1],ONE)>0 else r[1]

class CutLedger:
 """Retains native output arrays, no dense Python tuple materialization."""
 def __init__(self,cuts,B,out,base,stats):
  self.cuts=cuts;self.B=B;self.out=out;self.base=base;self.stats=stats
 def idx(self,t):
  i=bisect_left(self.cuts,t)
  if i==len(self.cuts)or self.cuts[i]!=t:raise ValueError("cut not measured")
  return i
 def mass(self,t,k):
  if not 0<=k<self.B:raise ValueError("candidate")
  return structure(self.out[self.idx(t)*self.B+k])
 def boundary(self,t,k):
  x=self.mass(t,k);return probability(divr(x["complete"],x["total"]))
 def strict(self,t,k):
  x=self.mass(t,k);return probability(divr(x["pending"],x["total"]))
 def cylinder(self,s,t,k):
  """Actual observed word raw[s:t] conditional on continuous prefix."""
  if s>t:raise ValueError("cut order")
  a=self.mass(s,k)["total"];b=self.mass(t,k)["total"]
  if not a[0][0]:raise Unresolved("positive prefix denominator")
  if s==t:return ONE,ONE
  p=divr(self.base[self.idx(s)].pair(),self.base[self.idx(t)].pair())
  return probability(mulr(divr(b,a),p))
 def half_certificate(self,s,t,k):
  return cmp(self.cylinder(s,t,k)[0],(1<<63,-64))>0

class PrefixPrepared(BatchPrepared):
 def __init__(self,lib,raw,*args,**kw):
  self._sessions=set();self._raw=bytes(raw);self._digests={len(self._raw):hashlib.sha256(self._raw).hexdigest()}
  super().__init__(lib,self._raw,*args,**kw)
  for name,ret,args0 in (
   ("sio_cut_prepare",Z,[Z,Z,U,U,C.c_double,C.c_int,Z,Z]),("sio_cut_free",None,[Z]),
   ("sio_cut_batch",C.c_int,[Z,Z,U,U,U,C.c_double,Z,U,Z,U,Z])):
   f=getattr(self.lib,name);f.restype=ret;f.argtypes=args0
 def close(self):
  for s in tuple(self._sessions):s.close()
  super().close()
 def digest(self,n):
  if n not in self._digests:self._digests[n]=hashlib.sha256(memoryview(self._raw)[:n]).hexdigest()
  return self._digests[n]
 def cuts(self,positions,*,memory,seconds,route="auto"):
  if not self.h:raise Unresolved("closed prepared")
  return CutSession(self,positions,memory,seconds,route)
class CutSession:
 def __init__(self,P,positions,memory,seconds,route):
  self.P=P;self.h=None;self.positions=tuple(sorted(set(positions)))
  if not self.positions or any(type(t)!=int or not 0<=t<=len(P._raw)for t in self.positions):raise ValueError("requested positions")
  q=(UI*len(self.positions))(*self.positions);s=CutPrepStats();rc=C.c_int();m={"auto":0,"direct":1,"reverse":2}[route]
  self.h=P.lib.sio_cut_prepare(P.h,q,len(q),memory,seconds,m,C.byref(s),C.byref(rc))
  if not self.h:raise Unresolved(("strict cut preparation",rc.value))
  self.stats=structure(s);P._sessions.add(self)
 def close(self):
  if self.h:self.P.lib.sio_cut_free(self.h);self.h=None;self.P._sessions.discard(self)
 def __del__(self):
  try:self.close()
  except Exception:pass
 def batch(self,tables,candidates,*,memory,seconds):
  if not self.h:raise Unresolved("closed cut session")
  heads=[]
  for t in tables:
   if not isinstance(t,PrefixWire)or not self.positions[-1]<=t.horizon<=len(self.P._raw)or t.source_sha256!=self.P.digest(t.horizon):
    raise ValueError("same source prefix provenance required")
   heads.append(t.wire)
  candidates=tuple(candidates);B=len(candidates);Q=len(self.positions)
  if self.stats["named_retained"]+B*Q*C.sizeof(CutMass)+Q*C.sizeof(R)>memory:raise Unresolved("cut output named payload")
  p=batch_packet(heads,candidates)
  o=(CutMass*(B*Q))();b=(R*Q)();s=CutScoreStats()
  rc=self.P.lib.sio_cut_batch(self.h,C.c_char_p(p),len(p),B,memory,seconds,o,len(o),b,Q,C.byref(s))
  if rc:raise Unresolved(("continuous cut batch",rc))
  return CutLedger(self.positions,B,o,b,structure(s))
