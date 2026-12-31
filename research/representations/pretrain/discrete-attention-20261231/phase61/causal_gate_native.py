"""Native directed causal gate chart and posterior proposal ABI.
Binds frozen base/context event ledger. No automatic file reads.
"""
from causal_gate_codec import *
from pathlib import Path
from time import perf_counter
import ctypes as C
import numpy as np
import struct,hashlib
from collections import defaultdict
from big_factor_log_intervals import mantissa_bounds
from ctw_mdl import Refuse
from ctw_quant_joint import QModel

class Result(C.Structure):_fields_=[('lo_m',C.c_uint64),('lo_e',C.c_int64),('hi_m',C.c_uint64),('hi_e',C.c_int64),('named_bytes',C.c_uint64),('nnz',C.c_uint64),('seconds',C.c_double)]
class Posterior(C.Structure):_fields_=[('logratio',C.c_double),('total_base',C.c_double),('total_copy',C.c_double),('finite',C.c_uint64),('seconds',C.c_double)]
def stat(r):return {k:getattr(r,k)for k,t in r._fields_}
def ptr(a):return a.ctypes.data_as(C.c_void_p)
def remaining(deadline):return -1. if deadline is None else max(0.,deadline-perf_counter())


def events(base,raw,deadline=None):
 """Source-only or authorized caller generation, all phase bits observed
 exactly once. Context at byte t is first CTE1 record before bit0.
 Actual parent frozen ledger can instead be supplied/bound by digest."""
 M=QModel(base);M.reset();z=bytearray(b'CTE1'+struct.pack('<QI',8*len(raw),2*len(M.ids))+hashlib.sha256(base).digest())
 for x in raw:
  if deadline is not None and perf_counter()>=deadline:raise Refuse('CTQ event deadline')
  for s in range(7,-1,-1):
   q,n,d=M.prob_n_d();z+=struct.pack('<III',q,n,d);M.observe_bit(x>>s&1)
 return bytes(z)

class Engine:
 def __init__(self,lib,base,raw,ev,K,*,memory,deadline=None,raw_sha=None,events_sha=None):
  self.h=None;self.base=bytes(base);self.K=K;self.raw=raw;self.ev=ev;self.n=len(raw)
  if ev[:4]!=b'CTE1'or len(ev)!=48+96*len(raw)or ev[16:48]!=hashlib.sha256(base).digest()or struct.unpack_from('<Q',ev,4)[0]!=8*len(raw):raise ValueError('frozen CTQ ledger binding')
  if raw_sha is not None and hashlib.sha256(raw).hexdigest()!=raw_sha or events_sha is not None and hashlib.sha256(ev).hexdigest()!=events_sha:raise ValueError('authorized source/ledger hash')
  M=QModel(base);self.contexts=2*len(M.ids)
  if struct.unpack_from('<I',ev,12)[0]!=self.contexts:raise ValueError('base context ABI')
  self.lib=C.CDLL(str(Path(lib).resolve()));u=C.c_uint64;p=C.c_void_p;d=C.c_double
  self.lib.cg_create.argtypes=[C.c_char_p,u,C.c_char_p,u,u,u,d,C.POINTER(C.c_int),C.POINTER(Result)];self.lib.cg_create.restype=p
  self.lib.cg_free.argtypes=[p];self.lib.cg_free.restype=None
  self.lib.cg_score.argtypes=[p,u,u,p,p,p,u,u,u,p,p,p,u,d,C.POINTER(Result)];self.lib.cg_score.restype=C.c_int
  self.lib.cg_posterior.argtypes=[p,u,u,p,p,p,u,d,p,C.POINTER(Posterior)];self.lib.cg_posterior.restype=C.c_int
  self.lib.cg_contexts.argtypes=[p];self.lib.cg_contexts.restype=u;self.lib.cg_csr.argtypes=[p];self.lib.cg_csr.restype=u
  r=Result();s=C.c_int();self.h=self.lib.cg_create(raw,len(raw),ev,len(ev),K,memory,remaining(deadline),C.byref(s),C.byref(r))
  if not self.h:raise Refuse('native causal copy preparation')
  assert self.contexts==self.lib.cg_contexts(self.h);self.prep=dict(stat(r),csr=bool(self.lib.cg_csr(self.h)),contexts=self.contexts,input_bytes=len(raw)+len(ev),scope='named native payload; raw/event input and hash-map/Python overhead separately charged')
 def close(self):
  if self.h:self.lib.cg_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass
 def packet(self,M):
  X=unpack(M.wire(),self.base)
  if X.K not in(0,self.K):raise ValueError('different copy horizon')
  Q=sorted(X.overrides().items());keys=np.array([q for q,(a,b)in Q],dtype=np.uint32);aa=np.array([a for q,(a,b)in Q],dtype=np.uint64);bb=np.array([b for q,(a,b)in Q],dtype=np.uint64)
  if any(q>=self.contexts for q,v in Q):raise ValueError('context outside base ABI')
  return X.default,keys,aa,bb
 def score(self,L,H=None,deadline=None):
  H=L if H is None else H;(a,b),k,x,y=self.packet(L);(c,d),j,z,w=self.packet(H);R=Result();rc=self.lib.cg_score(self.h,a,b,ptr(k),ptr(x),ptr(y),len(k),c,d,ptr(j),ptr(z),ptr(w),len(j),remaining(deadline),C.byref(R))
  if rc:raise Refuse('native positive chart refusal')
  return stat(R)
 def posterior(self,M,deadline=None):
  (a,b),k,x,y=self.packet(M);A=np.empty((self.contexts,4),np.float64);R=Posterior();rc=self.lib.cg_posterior(self.h,a,b,ptr(k),ptr(x),ptr(y),len(k),remaining(deadline),ptr(A),C.byref(R))
  if rc or not R.finite:raise Refuse('native log-space posterior proposal refusal')
  return A,stat(R)

def dyadcmp(a,b):
 m,e=a;n,f=b
 if not m or not n:return int(bool(m))-int(bool(n))
 p=m.bit_length()+e;q=n.bit_length()+f
 if p!=q:return (p>q)-(p<q)
 if e>=f:m<<=e-f
 else:n<<=f-e
 return (m>n)-(m<n)
def endpoints(R):return ((R['lo_m'],R['lo_e']),(R['hi_m'],R['hi_e']))
def value(x):m,e=x;return F(m)*(1<<e)if e>=0 else F(m,1<<-e)
def log_interval(R,p=32):
 a,b=endpoints(R);Q=1<<p
 if not a[0]or not b[0]:raise ValueError('positive chart score')
 return F(mantissa_bounds(a[0],p)[0],Q)+a[1],F(mantissa_bounds(b[0],p)[1],Q)+b[1]
def strict_sign(new,old,fee):
 a,b=endpoints(new);c,d=endpoints(old);k=8*fee
 if dyadcmp(a,(d[0],d[1]+k))>0:return 1
 if dyadcmp(b,(c[0],c[1]+k))<=0:return -1
 return None


def reference(raw,ev,M,K=None,work_cap=None):
 """Exact small fallback/reference all latent causal source intervals,
 complete and strict censor. Count derivative unweighted at OFF too."""
 n=len(raw);K=M.K if K is None else K;A=[F(0)]*(n+1);B=[F(0)]*(n+1);A[0]=1;B[n]=1;T=[];inv=[];Z=0;work=0
 q=[struct.unpack_from('<I',ev,48+96*i)[0]for i in range(n)]
 for i in range(n):
  z=F(1)
  for j in range(8):_,a,d=struct.unpack_from('<III',ev,48+12*(8*i+j));v=a if raw[i]>>(7-j)&1 else d-a;z*=F(d,v)
  inv.append(z)
 for i in range(n):
  if not i:T.append([(i+1,F(1),0)]);A[1]+=A[0];continue
  g=probability(M.gate(q[i]));R=[(i+1,F(1),0)];d=sum(min(K,i-p)for p in range(i))
  for p in range(i):
   for l in range(1,min(K,i-p)+1):
    work+=1
    if work_cap is not None and work>work_cap:raise Refuse('exact fallback interval enumeration cap')
    k=min(l,n-i)
    if raw[p:p+k]!=raw[i:i+k]:continue
    w=F(1,d)
    for j in range(i,i+k):w*=inv[j]
    R.append((i+k,w,1)) # strict censor shares terminal sink n
  T.append(R)
  for j,w,c in R:A[j]+=A[i]*w*(g if c else 1-g)
 for i in range(n-1,-1,-1):
  g=probability(M.gate(q[i]))if i else F(0)
  for j,w,c in T[i]:B[i]+=w*B[j]*(g if c else 1-g)
 assert A[n]==B[0] and A[n]>0
 E=defaultdict(lambda:[F(0)]*4)
 for i in range(1,n):
  g=probability(M.gate(q[i]));R=E[q[i]]
  for j,w,c in T[i]:
   x=A[i]*w*B[j]/A[n];R[c]+=x*(g if c else 1-g);R[2 if c else 3]+=x
 return A[n],dict(E)
