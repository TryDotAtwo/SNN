"""RFA1 portable deterministic residual over a fixed proper raw bit base.
No data fetch. One byte updates state after all 8 causal bit emissions.
Native C ABI rfa_seed/rfa_all_edits/rfa_* from residual_raw_native.cpp.
"""
from fractions import Fraction as F
from math import gcd
from dataclasses import dataclass
from time import perf_counter
from collections import Counter
from functools import lru_cache
from itertools import product
import ctypes as C
import hashlib,struct,sys,os
import numpy as np
from pretrain_experiments_fused_signed_score_20261231 import LogTable

LIM=(1<<63)-1
NEUT=(1,1)
def uv(n):
 if not isinstance(n,int) or n<0:raise ValueError('varuint')
 a=bytearray()
 while n>=128:a.append((n&127)|128);n>>=7
 a.append(n);return bytes(a)
def ratio(x):
 u,v=map(int,x)
 if min(u,v)<=0:raise ValueError('positive odds')
 g=gcd(u,v);return u//g,v//g
def oddsbytes(r):
 u,v=ratio(r);return uv(u)+uv(v)

@dataclass(frozen=True)
class Model:
 K:int
 transition:tuple # 256 tuple rows of K destinations
 readout:tuple # K rows, 8 primitive positive odds pairs

def make(K,mode=0,edits=(),readout=None):
 if not 1<=K<1<<32 or mode not in(0,1):raise ValueError('state count/mode')
 default=tuple(range(K)) if mode==0 else (0,)*K
 M=[default]*256
 for a,row in edits:
  if not 0<=a<256:raise ValueError('byte')
  M[a]=tuple(row)
 P=tuple((NEUT,)*8 for _ in range(K)) if readout is None else tuple(tuple(map(ratio,x))for x in readout)
 m=Model(K,tuple(M),P);validate(m);return m

def validate(m):
 if not 1<=m.K<1<<32 or len(m.transition)!=256 or len(m.readout)!=m.K:raise ValueError('model shape')
 if any(len(t)!=m.K or any(not 0<=s<m.K for s in t)for t in m.transition):raise ValueError('map')
 if any(len(x)!=8 or any(ratio(r)!=r for r in x)for x in m.readout):raise ValueError('readout')
def canonical(m):
 validate(m)
 # Exact whole-alphabet BFS from initial state0; unreachable states cost no law.
 if all(r==NEUT for row in m.readout for r in row):return make(1)
 S=[0];I={0:0}
 for j in S:
  for row in m.transition:
   a=row[j]
   if a not in I:I[a]=len(S);S.append(a)
 P=tuple(m.readout[s]for s in S)
 if all(r==NEUT for row in P for r in row):return make(1)
 return Model(len(S),tuple(tuple(I[row[s]]for s in S)for row in m.transition),P)
def canonical_maps(m):
 # Keep neutral provisional model state topology for joint head+operation birth.
 validate(m);S=[0];I={0:0}
 for j in S:
  for row in m.transition:
   a=row[j]
   if a not in I:I[a]=len(S);S.append(a)
 return Model(len(S),tuple(tuple(I[row[s]]for s in S)for row in m.transition),tuple(m.readout[s]for s in S))
def headpack(P):
 P=tuple(map(ratio,P));opts=[]
 if len(P)!=8:raise ValueError('phase rows')
 if all(r==NEUT for r in P):opts.append(b'\0')
 if len(set(P))==1:opts.append(b'\1'+oddsbytes(P[0]))
 for r in sorted(set(P)|{NEUT}):
  mask=sum(1<<i for i,x in enumerate(P)if x!=r)
  opts.append((b'\2'if r==NEUT else b'\3'+oddsbytes(r))+bytes([mask])+b''.join(oddsbytes(x)for x in P if x!=r))
 return min(opts,key=lambda x:(len(x),x))
def prefix(m):
 # Shortest actual packed map (sparse/dense, arbitrary transitions or rank-one).
 validate(m);K=m.K;bits=max(1,(K-1).bit_length());opts=[]
 for mode in(0,1):
  if mode and any(len(set(x))!=1 for x in m.transition):continue
  default=tuple(range(K))if mode==0 else (0,)*K
  def row(x):
   v=x if mode==0 else x[:1];w=sum(int(s)<<(bits*i)for i,s in enumerate(v))
   return w.to_bytes((bits*len(v)+7)//8,'little')
  a=[(i,row(x))for i,x in enumerate(m.transition)if x!=default]
  H=b'RFA1'+uv(K)+bytes([mode])
  opts.append(H+b'\0'+uv(len(a))+b''.join(bytes([i])+r for i,r in a))
  opts.append(H+b'\1'+b''.join(row(x)for x in m.transition))
 return min(opts,key=lambda x:(len(x),x))
def pack(m):
 m=canonical(m)
 if m.K==1 and all(r==NEUT for r in m.readout[0]):return b''
 return prefix(m)+b''.join(headpack(P)for P in m.readout)
def unpack(buf):
 if not buf:return make(1)
 if not buf.startswith(b'RFA1'):raise ValueError('magic')
 i=4
 def take(n):
  nonlocal i
  if n<0 or i+n>len(buf):raise ValueError('truncated')
  a=buf[i:i+n];i+=n;return a
 def byte():return take(1)[0]
 def var():
  b=s=0;j=i
  while True:
   v=byte();b|=(v&127)<<s
   if v<128:break
   s+=7
  if buf[j:i]!=uv(b):raise ValueError('varint')
  return b
 def rat():
  u,v=var(),var();r=ratio((u,v))
  if r!=(u,v):raise ValueError('odds canonical')
  return r
 K=var();mode=byte();typ=byte()
 if not 1<=K<1<<32 or mode not in (0,1)or typ not in(0,1):raise ValueError('header')
 # Simple hostile-wire bound before any K allocation: each explicit head at least1B.
 if K>len(buf):raise ValueError('declared states')
 bits=max(1,(K-1).bit_length());R=(0,)*K if mode else tuple(range(K));maps=[R]*256
 def row():
  n=1 if mode else K;q=int.from_bytes(take((bits*n+7)//8),'little');v=tuple((q>>(bits*j))&((1<<bits)-1)for j in range(n))
  if q>>(n*bits) or any(s>=K for s in v):raise ValueError('packed op')
  return v*K if mode else v
 if typ:
  maps=[row()for _ in range(256)]
 else:
  n=var();old=-1
  if n>256:raise ValueError('map count')
  for _ in range(n):
   a=byte()
   if a<=old:raise ValueError('sorted keys')
   old=a;maps[a]=row()
 P=[]
 for _ in range(K):
  tag=byte()
  if tag==0:p=(NEUT,)*8
  elif tag==1:p=(rat(),)*8
  elif tag in(2,3):
   r=NEUT if tag==2 else rat();mask=byte();p=tuple(rat()if mask>>j&1 else r for j in range(8))
  else:raise ValueError('head')
  P.append(p)
 if i!=len(buf):raise ValueError('tail')
 m=Model(K,tuple(maps),tuple(P));validate(m)
 if pack(m)!=buf:raise ValueError('noncanonical')
 return m
class Decoder:
 def __init__(self,wire,base):
  self.m=unpack(wire);self.B=base;self.reset()
 def reset(self):
  self.B.reset();self.z=self.phase=self.byte=0
 def predict_bit(self):
  b=F(self.B.predict_bit());u,v=self.m.readout[self.z][self.phase]
  if not 0<b<1:raise ValueError('strict positive base')
  return u*b/(v*(1-b)+u*b)
 def observe_bit(self,y):
  if y not in(0,1):raise ValueError('bit')
  self.B.observe_bit(y);self.byte=(self.byte<<1)|y;self.phase+=1
  if self.phase==8:self.z=self.m.transition[self.byte][self.z];self.phase=self.byte=0
 def path(self,raw):
  for x in raw:
   for p in range(8):
    y=(x>>(7-p))&1;q=self.predict_bit();yield q if y else 1-q;self.observe_bit(y)

def trace(m,raw,offset):
 z=np.empty(len(raw),dtype=np.uint32)
 for a,b in zip(offset,offset[1:]):
  s=0
  for i in range(int(a),int(b)):
   z[i]=s;s=m.transition[int(raw[i])][s]
 return z
def seedmodel(seed):
 maps={1:(1,0),2:(0,0),3:(1,1)}
 ed=[(int(seed.a),maps[int(seed.oa)])]
 if seed.nops==2:ed.append((int(seed.b),maps[int(seed.ob)]))
 return canonical_maps(make(2,int(seed.mode),ed))

# Native ctypes ABI: no per-event host callbacks.
class Seed(C.Structure):
 _fields_=[('upper_bits',C.c_uint64),('state1',C.c_uint64),('heuristic',C.c_double),('mode',C.c_uint8),('a',C.c_uint8),('b',C.c_uint8),('oa',C.c_uint8),('ob',C.c_uint8),('nops',C.c_uint8),('pad',C.c_uint8*2)]
class SeedStats(C.Structure):
 _fields_=[(x,C.c_uint64)for x in ('records','admitted_records','merges','intervals','field_updates','required_records','scratch_bytes','offers_done')]
class EditStats(C.Structure):
 _fields_=[(x,C.c_uint64)for x in ('nodes','queries','required_scratch','docs','updates')]
class BaseABI(C.Structure):
 _fields_=[('data',C.c_void_p),('count',C.c_uint64),('stride',C.c_uint32),('noff',C.c_uint32),('doff',C.c_uint32),('width',C.c_uint32)]
class LogABI(C.Structure):
 _fields_=[('h',C.c_uint32),('r',C.c_uint32),('u',C.c_uint32),('pad',C.c_uint32),('curve',C.c_uint64),('table',C.c_void_p)]
class Gain(C.Structure):
 _fields_=[('l',C.c_int64),('u',C.c_int64)]
assert C.sizeof(Seed)==32 and C.sizeof(SeedStats)==64 and C.sizeof(EditStats)==40 and C.sizeof(BaseABI)==32 and C.sizeof(LogABI)==32 and C.sizeof(Gain)==16
def ptr(x):return x.ctypes.data_as(C.c_void_p)
def u64(x):
 a=np.asarray(x)
 if a.dtype.kind not in 'ui' or (a.dtype.kind=='i' and np.any(a<0)):raise ValueError('nonnegative word array')
 return np.ascontiguousarray(a,dtype=np.uint64)
class SeedBank:
 def __init__(self,array,count):self.array=array;self.count=count
 def __len__(self):return self.count
 def __iter__(self):return (self.array[i]for i in range(self.count))
def stat(x):return {k:int(getattr(x,k))for k,t in x._fields_}
class BaseLedger:
 def __init__(self,a,noff,doff):
  if sys.byteorder!='little':raise RuntimeError('native little-endian ledger required')
  if a.ndim!=2 or a.dtype not in (np.dtype('uint32'),np.dtype('uint64')) or not a.flags.c_contiguous:raise ValueError('exact interleaved word ledger')
  self.a=a;self.n=a[:,noff];self.d=a[:,doff];width=a.itemsize
  if np.any(self.n==0) or np.any(self.n>=self.d):raise ValueError('positive ledger')
  self.abi=BaseABI(ptr(a),len(a),a.strides[0],width*noff,width*doff,width)
  self.bytes=a.nbytes
 @classmethod
 def arrays(cls,n,d):
  n=u64(n);d=u64(d)
  if n.shape!=d.shape or n.ndim!=1:raise ValueError('ledger shape')
  return cls(np.stack((n,d),axis=1),0,1)
 @classmethod
 def cte1(cls,path,cp,N,raw_sha):
  # Exact published frozen CTE1 header <4s,Q,I,32s> and per-bit <III>.
  with open(path,'rb')as f:header=f.read(48)
  magic,T,context_cap,sha=struct.unpack('<4sQI32s',header)
  if magic!=b'CTE1' or T!=8*N or sha!=hashlib.sha256(cp).digest() or os.path.getsize(path)!=48+12*T:raise ValueError('CTE1 provenance')
  a=np.memmap(path,dtype='<u4',mode='r',offset=48,shape=(T,3))
  if not context_cap or np.any(a[:,0]>=context_cap):raise ValueError('context IDs')
  if not isinstance(raw_sha,str)or len(raw_sha)!=64 or any(c not in '0123456789abcdef'for c in raw_sha):raise ValueError('frozen raw SHA manifest')
  L=cls(a,1,2);L.context_cap=context_cap;L.raw_sha=raw_sha;return L
class Native:
 def __init__(self,path):
  self.lib=C.CDLL(path)
  for n,arg in {
   'rfa_seed':[C.c_void_p,C.c_void_p,C.c_uint64,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint64,C.c_void_p,C.c_uint64,C.c_double,C.c_void_p],
   'rfa_all_edits':[C.c_void_p,C.c_void_p,C.c_uint64,C.c_uint64,C.c_void_p,C.c_uint32,C.c_uint32,C.c_void_p,C.c_int,C.c_void_p,C.c_uint64,C.c_uint64,C.c_void_p],
   'rfa_group_gain':[C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint64,C.c_uint64,C.c_void_p,C.c_void_p],
   'rfa_rewards':[C.c_void_p,C.c_void_p,C.c_uint64,C.c_uint32,C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p],
   'rfa_derivative':[C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_uint64,C.c_uint64,C.c_uint64,C.c_void_p],
   'rfa_moments':[C.c_void_p,C.c_void_p,C.c_uint64,C.c_uint64,C.c_void_p,C.c_void_p,C.c_uint64],
  }.items():
   f=getattr(self.lib,n);f.argtypes=arg;f.restype=C.c_int
 def call(self,n,*args):
  s=getattr(self.lib,n)(*args)
  if s!=0:raise RuntimeError((n,s))
class BoundTable:
 def __init__(self,N,dmax,cap,seconds,memory):
  t=perf_counter()
  # Actual one-byte primitive odds max127; allow any signed byte diff bound
  # incl all-use intermediate 4x gross, plus common positive base-ln denominator.
  G=max(3*64+4,4*8*N*9+8*cap,8*N*(int(dmax).bit_length()+2)+8*cap)
  if G>LIM:raise RuntimeError('score word')
  r=(LIM//G).bit_length()-1;self.Q=1<<r;chosen=None;h=0
  if memory<32:raise RuntimeError('log table cap')
  while 16*((1<<h)+1)<=memory and (h==0 or perf_counter()-t<seconds):
   # Atomic host generation, admitted full table storage. Runtime/allocator separate.
   T=LogTable(h,r,64);d=max(y[1]-x[1]for x,y in zip(T.table,T.table[1:]))
   width=T.curve+(d+T.T-1)//T.T+3 # per integer log interval tick width
   chosen=(T,width)
   if 2*8*N*width<=8*self.Q:break # entire candidate gain interval <=one byte fee
   h+=1
  if chosen is None:raise RuntimeError('log table')
  T,self.width=chosen;self.T=T;self.array=np.array(T.table,dtype=np.uint64);self.a=LogABI(T.h,T.r,T.u,0,T.curve,ptr(self.array));self.seconds=perf_counter()-t
class Ledger:
 def __init__(self,native,raw,offset,base,cap,seconds,table_memory):
  self.native=native;self.raw=np.frombuffer(bytes(raw),dtype=np.uint8);self.N=len(self.raw)
  self.off=u64(offset)
  if len(self.off)<2 or int(self.off[0])!=0 or int(self.off[-1])!=self.N or np.any(self.off[1:]<self.off[:-1]):raise ValueError('docs')
  # Caller exact word ledger: predict bit1 positive numerator/denominator
  # before consuming corresponding actual bit. No FIT target feature.
  self.base=base
  if getattr(base,'raw_sha',None) is not None and hashlib.sha256(self.raw).hexdigest()!=base.raw_sha:raise ValueError('raw/CTE1 manifest mismatch')
  if self.N==0 or not isinstance(base,BaseLedger)or len(base.n)!=8*self.N:raise ValueError('base ledger')
  dmax=int(base.d.max())
  if dmax*127>=1<<64:raise RuntimeError('word odds/product fallback needed')
  self.table=BoundTable(self.N,dmax,cap,seconds,table_memory);self.Q=self.table.Q
 def group(self,ix,r):
  ix=u64(ix);u,v=ratio(r);g=Gain()
  if max(u,v)>127:raise RuntimeError('wider odds require word re-admission')
  self.native.call('rfa_group_gain',ptr(self.raw),C.byref(self.base.abi),self.N,ptr(ix),len(ix),u,v,C.byref(self.table.a),C.byref(g))
  return int(g.l),int(g.u)
 def derivative(self,ix,r):
  ix=u64(ix);u,v=ratio(r);g=C.c_double()
  if max(u,v)>127:raise RuntimeError('wider odds require word re-admission')
  self.native.call('rfa_derivative',ptr(self.raw),C.byref(self.base.abi),self.N,ptr(ix),len(ix),u,v,C.byref(g))
  return g.value
 def rewards(self,m):
  if any(max(r)>127 for row in m.readout for r in row):raise RuntimeError('wider odds require word re-admission')
  o=np.ascontiguousarray(m.readout,dtype=np.uint64);G=np.empty((self.N,m.K,2),dtype=np.int64);E=C.c_uint64()
  self.native.call('rfa_rewards',ptr(self.raw),C.byref(self.base.abi),self.N,m.K,ptr(o),C.byref(self.table.a),ptr(G),self.N*m.K,C.byref(E))
  return G,int(E.value)
 def score(self,m,G=None):
  z=trace(m,self.raw,self.off)
  if G is None:G,_=self.rewards(m)
  x=G[np.arange(self.N),z]
  # Whole signed word proven by score budget (cap excludes hostile wider CPs).
  l,u=map(int,x.sum(axis=0,dtype=np.int64));c=8*len(pack(m))*self.Q
  return l-c,u-c
 def seed(self,seconds,memory):
  t=perf_counter();N=self.N;scale=1<<((LIM//N).bit_length()-1);A=len(np.unique(self.raw))
  cap=4*A+10*A*(A-1)//2;prebytes=(N+1)*8*4*8
  # Explicit data allocation: prefix, complete output envelope, occurrence
  # records plus native logical scratch. Exact allocator/object reserve external.
  need=prebytes+cap*C.sizeof(Seed)+8*N+2*256*(8*4*8+8)+256*24+9*8*4*8+512*(8*4*8+8+4+4)
  if need>memory:return None,dict(status='memory refusal',required=need,available=memory)
  pre=np.empty((N+1,8*4),dtype=np.int64);out=(Seed*cap)();stats=SeedStats()
  self.native.call('rfa_moments',ptr(self.raw),C.byref(self.base.abi),N,scale,C.byref(self.table.a),ptr(pre),pre.size)
  s=self.native.lib.rfa_seed(ptr(self.raw),ptr(self.off),len(self.off)-1,N,ptr(pre),scale,self.Q,C.byref(out),cap,max(0,seconds-(perf_counter()-t)),C.byref(stats))
  if s not in(0,2):raise RuntimeError(('native seed',s))
  result=SeedBank(out,int(stats.records))
  return result,dict(status='complete'if s==0 else 'partial/unresolved',**stat(stats),seconds=perf_counter()-t,logical_bytes=need)
 def edits(self,m,G,E,mode,scratch):
  # Uniform path uncertainty E=max per byte of directed midpoint error.
  R=np.ascontiguousarray(G[:,:,0]+(G[:,:,1]-G[:,:,0])//2,dtype=np.int64)
  map=np.ascontiguousarray(m.transition,dtype=np.uint32);g=np.empty((256,1 if mode else m.K,m.K),dtype=np.int64);stats=EditStats()
  s=self.native.lib.rfa_all_edits(ptr(self.raw),ptr(self.off),len(self.off)-1,self.N,ptr(map),m.K,0,ptr(R),mode,ptr(g),g.size,scratch,C.byref(stats))
  if s!=0:return None,dict(status='resource/unresolved',reason=s,**stat(stats))
  mid=int(R[np.arange(self.N),trace(m,self.raw,self.off)].sum(dtype=np.int64))
  return (g,mid,E),dict(status='complete',**stat(stats))

@lru_cache(1)
def grid():
 # All one-byte positive primitive ULEB pairs, not a hand-chosen scale.
 return tuple(sorted(((a,b)for a in range(1,128)for b in range(1,128)if gcd(a,b)==1),key=lambda r:F(*r)))
def propose(L,ix):
 if not len(ix):return {NEUT}
 P=grid();a=0;b=len(P)
 # FP derivative guides finite proposal only; no claim exact grid opt.
 while a<b:
  j=(a+b)//2
  if L.derivative(ix,P[j])>0:a=j+1
  else:b=j
 return {NEUT,*P[max(0,a-1):min(len(P),a+1)]}
def state_options(L,ix,old):
 # Local exact paid lower-bound DP over offered phase heads. Shared ratio
 # candidates applied to every phase; neutral and incumbent always offered.
 shared=(8*ix[:,None]+np.arange(8,dtype=np.uint64)).ravel()
 common=propose(L,shared)
 groups=[]
 for p in range(8):
  q=8*ix+p;menu=propose(L,q)|common|{old[p]}
  groups.append({r:L.group(q,r)for r in sorted(menu)})
 O={}
 def emit(P,l,u):
  C=len(headpack(P));key=(l,-u)
  if C not in O or key>(O[C][0],-O[C][1]) or key==(O[C][0],-O[C][1]) and headpack(P)<headpack(O[C][2]):O[C]=(l,u,tuple(P))
 # Every identical shared possible row explicitly covered.
 for r in set.intersection(*(set(g)for g in groups)):
  a,b=zip(*(g[r]for g in groups));emit((r,)*8,sum(a),sum(b))
 # For each actual default, exact DP over overrides and *actual head pack*
 # among finite offered entries, not all primitive odds combinations.
 for r in sorted(set.union(*(set(g)for g in groups))|{NEUT}):
  D={0:(0,0,())}
  for g in groups:
   N={}
   for c,(l,u,P)in D.items():
    for v,(a,b)in g.items():
     k=c+(0 if v==r else len(oddsbytes(v)));w=(l+a,u+b,P+(v,))
     if k not in N or (w[0],-w[1])>(N[k][0],-N[k][1]) or (w[0],-w[1])==(N[k][0],-N[k][1]) and w[2]<N[k][2]:N[k]=w
   D=N
  for c,(l,u,P)in D.items():emit(P,l,u)
 return O
def fit_head(L,m,cap,deadline):
 m=canonical_maps(m);z=trace(m,L.raw,L.off);D={0:(0,0,())}
 overhead=len(prefix(m))
 if overhead>cap:return None
 for s in range(m.K):
  if perf_counter()>=deadline:return None
  ix=np.flatnonzero(z==s).astype(np.uint64,copy=False);O=state_options(L,ix,m.readout[s]);N={}
  for a,(l,u,P)in D.items():
   for b,(v,w,R)in O.items():
    if overhead+a+b>cap:continue
    k=a+b;x=(l+v,u+w,P+(R,))
    if k not in N or (x[0],-x[1])>(N[k][0],-N[k][1]) or (x[0],-x[1])==(N[k][0],-N[k][1]) and x[2]<N[k][2]:N[k]=x
  D=N
 if not D:return None
 best=(0,0,b'',make(1))
 for _,(l,u,P)in D.items():
  m1=canonical(Model(m.K,m.transition,P));wire=pack(m1);fee=8*len(wire)*L.Q
  if len(wire)<=cap and l-fee>best[0]:
   best=(l-fee,u-fee,wire,m1)
 # Independent complete same-base raw replay of decoded candidate before any commit.
 if best[2]:
  m1=unpack(best[2]);v,w=L.score(m1)
  # Different grouping of interval sums but exact log intervals identical.
  if (v,w)!=best[:2]:raise ArithmeticError('full score/codec mismatch')
  return (v,w,best[2],m1)
 return best

def improve_ops(L,inc,cap,deadline,scratch,mode):
 lo,hi,wire,m=inc
 if not wire or m.K==1:return inc,dict(status='no nontrivial state')
 host=24*L.N*m.K+12*L.N+4*256*m.K+8*256*(1 if mode else m.K)*m.K
 if host>scratch:return inc,dict(status='declared host edit payload exceeds remaining logical cap',required=host,available=scratch)
 G,E=L.rewards(m);B,stats=L.edits(m,G,E,mode,scratch-host)
 if B is None:return inc,stats
 gain,mid,E=B;Q=L.Q;P=[]
 # Only offered observed symbols plus currently coded nondefault cells; absent
 # transitions can affect price only. Using all256 also sound.
 for a in range(256):
  for s in range(1 if mode else m.K):
   for j in range(m.K):
    row=(j,)*m.K if mode else m.transition[a][:s]+(j,)+m.transition[a][s+1:]
    if row==m.transition[a]:continue
    maps=m.transition[:a]+(row,)+m.transition[a+1:];c=Model(m.K,maps,m.readout);cp=pack(c)
    if len(cp)>cap:continue
    fee=8*len(cp)*Q;ub=mid+int(gain[a,s,j])+E-fee
    if ub>lo:P.append((ub,a,s,j,c,cp))
 P.sort(key=lambda x:(-x[0],x[1],x[2],x[3],x[5]));best=inc;n=0;complete=True
 for ub,a,s,j,c,cp in P:
  if ub<=best[0]:break
  if perf_counter()>=deadline:complete=False;break
  # Direct exact interval all-use replay with unchanged old readout labels.
  x=G[np.arange(L.N),trace(c,L.raw,L.off)];l,u=map(int,x.sum(axis=0,dtype=np.int64));fee=8*len(cp)*Q;n+=1
  if l-fee>best[1]:
   z=unpack(cp);a0,b0=L.score(z)
   if (a0,b0)!=(l-fee,u-fee):raise ArithmeticError('edit decode replay')
   best=(a0,b0,cp,z)
 return best,dict(**stats,replayed=n,offered=len(P),search_complete=complete)


def improve_static(L,inc,cap,deadline):
 """All static previous-byte maps for fixed offered readout rows, including
 arbitrary reachable state subsets, maximize the directed lower bound under
 actual wire. No assumption a per-byte greedy edit is strongest."""
 lo,hi,wire,m=inc
 if not wire or m.K==1:return inc,dict(status='no nontrivial static state')
 if any(len(set(row))!=1 for row in m.transition):raise ValueError('static mode')
 K=m.K;t=perf_counter();G,E=L.rewards(m)
 # Exact additive partition by previous observed raw byte; doc starts at0.
 key=np.full(L.N,256,dtype=np.int64)
 for a,b in zip(L.off,L.off[1:]):
  a=int(a);b=int(b)
  if b>a+1:key[a+1:b]=L.raw[a:b-1]
 S=np.zeros((257,K,2),dtype=np.int64)
 for s in range(K):
  np.add.at(S[:,s,0],key,G[:,s,0]);np.add.at(S[:,s,1],key,G[:,s,1])
 alpha=[int(a)for a in np.unique(key)if a<256]
 # All subset choices contain initial state0. If resource deadline interrupts,
 # best is still exact admitted but omitted subsets remain unresolved.
 best=inc;checked=subsets=0;complete=True;Q=L.Q
 for mask in range(1<<(K-1)):
  if perf_counter()>=deadline:complete=False;break
  J=[s for s in range(1,K)if mask>>(s-1)&1];subsets+=1
  L0=sum(int(S[a,0,0])for a in alpha)+int(S[256,0,0])
  U0=sum(int(S[a,0,1])for a in alpha)+int(S[256,0,1])
  choices=[]
  if J:
   for a in alpha:
    j=max(J,key=lambda s:(int(S[a,s,0]),-int(S[a,s,1]),-s))
    choices.append((int(S[a,j,0])-int(S[a,0,0]),int(S[a,j,1])-int(S[a,0,1]),a,j))
   choices.sort(key=lambda x:(-x[0],x[1],x[2],x[3]))
  X=[];l=L0;u=U0
  for k in range(len(choices)+1):
   if perf_counter()>=deadline:complete=False;break
   c=make(K,1,X,m.readout);cp=pack(c);fee=8*len(cp)*Q;checked+=1
   if len(cp)<=cap and l-fee>best[1]:best=(l-fee,u-fee,cp,canonical(c))
   if k<len(choices):
    a0,b0,a,j=choices[k];l+=a0;u+=b0;X.append((a,(j,)*K))
  if not complete:break
 if best[2]!=wire:
  z=unpack(best[2]);x=L.score(z)
  if x!=best[:2]:raise ArithmeticError('static full score replay')
  best=(x[0],x[1],best[2],z)
 return best,dict(status='complete lower-score search'if complete else 'unresolved deadline',checked=checked,subsets=subsets,seconds=perf_counter()-t)

def clone_model(m,a,r,mode):
 """Projection of new state K to old destination s proves unchanged law
 before head edit. Clone receives exactly next-byte visits of causal projected
 cell (a,r); source clone tied as well when r==s. Whole static row if mode1."""
 K=m.K;s=m.transition[a][r]
 X=[row+(row[s],)for row in m.transition]
 if mode:
  X[a]=(K,)*(K+1)
 else:
  row=list(X[a]);row[r]=K
  if r==s:row[K]=K
  X[a]=tuple(row)
 return Model(K+1,tuple(X),m.readout+(m.readout[s],))

def grow_state(L,inc,cap,deadline,mode):
 # Actual incumbent posterior residual moments grouped by incoming causal
 # byte/cell. FP ordering ONLY; all proposed clone CP/head changes exact replay.
 lo,hi,wire,m=inc;t=perf_counter()
 if not wire or m.K<2:return inc,dict(status='no paid nontrivial state')
 K=m.K;trace0=trace(m,L.raw,L.off);Q=1 if mode else K
 key=np.full(L.N,-1,dtype=np.int64)
 for a,b in zip(L.off,L.off[1:]):
  a=int(a);b=int(b)
  if b>a+1:key[a+1:b]=L.raw[a:b-1].astype(np.int64)*Q+(0 if mode else trace0[a:b-1])
 ix=np.flatnonzero(key>=0);g=key[ix];nc=256*Q
 if not len(ix):return inc,dict(status='no causal incoming cells')
 D=np.zeros(nc,dtype=np.float64);O=np.ascontiguousarray(m.readout,dtype=np.float64)
 for p in range(8):
  if perf_counter()>=deadline:return inc,dict(status='deadline before clone proposal',seconds=perf_counter()-t)
  n=L.base.n[8*ix+p].astype(np.float64);d=L.base.d[8*ix+p].astype(np.float64)
  u=O[trace0[ix],p,0];v=O[trace0[ix],p,1];p1=u*n/(u*n+v*(d-n))
  y=(L.raw[ix]>>(7-p))&1
  R=np.bincount(g,weights=y-p1,minlength=nc);V=np.bincount(g,weights=p1*(1-p1),minlength=nc)
  use=V>0;D[use]+=R[use]*R[use]/(2*V[use])
 # no score prune from heuristic. Actual wire check is admission of this
 # provisional clone law; neutral head defaults may later shorten it, so use
 # minimum prefix+one tag/head rather than old readout encoded length.
 offers=[]
 for k in set(map(int,g)):
  a,r=divmod(k,Q);c=canonical_maps(clone_model(m,a,r,mode))
  if len(prefix(c))+c.K<=cap and c.K>m.K:offers.append((-float(D[k]),a,r,c))
 offers.sort(key=lambda x:(x[0],x[1],x[2]));checked=0
 for h,a,r,c in offers:
  if perf_counter()>=deadline:return inc,dict(status='unresolved deadline',offered=len(offers),checked=checked,seconds=perf_counter()-t)
  q=fit_head(L,c,cap,deadline);checked+=1
  if q is not None and q[0]>hi:return q,dict(status='strict paid clone',offered=len(offers),checked=checked,source_state=r,byte=a,seconds=perf_counter()-t)
 return inc,dict(status='no admitted clone',offered=len(offers),checked=checked,seconds=perf_counter()-t)

def model_summary(x,Q):
 return dict(lower_bits=x[0]/Q,upper_bits=x[1]/Q,wire_bytes=len(x[2]),hex=x[2].hex(),states=x[3].K)

def seed_fit(L,seeds,cap,deadline,scratch,mode,initial=None):
 # Same base, same cap/time. Static full readout-only K1 candidate plus all
 # causal previous-byte seeds. Recurrent independent offered noncommuting maps.
 t=perf_counter();off=(0,0,b'',make(1));best=off if initial is None else initial;offered=checked=0;updates=[];scan_complete=True
 if initial is None:
  h=fit_head(L,make(1),cap,deadline)
  if h is not None and h[0]>best[1]:best=h;updates.append(('head',model_summary(best,L.Q)))
 for seed in seeds:
  # Sorted gross upper; every nontrivial K2 seed has at least one trigger.
  if (int(seed.upper_bits)-8*12)*L.Q<=best[0]:break
  if seed.mode!=mode:continue
  # Actual K2 seed prefix8+2*nops and at least one tag per each head.
  # Off is separately available, nontrivial law has both reached states.
  minbytes=10+2*int(seed.nops);ub=(int(seed.upper_bits)-8*minbytes)*L.Q;offered+=1
  if ub<=best[0] or minbytes>cap:continue
  m=seedmodel(seed)
  if m.K<2:continue
  if len(prefix(m))+m.K!=minbytes:raise ArithmeticError('seed frame admission')
  if perf_counter()>=deadline:scan_complete=False;break
  c=fit_head(L,m,cap,deadline);checked+=1
  if c is not None and c[0]>best[1]:best=c;updates.append(('joint seed',model_summary(best,L.Q)))
 # Greedy all-use strict verified coordinate steps, not global convergence.
 es=[];gs=[]
 while best[2] and best[3].K>1 and perf_counter()<deadline:
  z,s=improve_static(L,best,cap,deadline)if mode else improve_ops(L,best,cap,deadline,scratch,mode);es.append(s)
  if z[2]!=best[2]:
   best=z;updates.append(('op',model_summary(best,L.Q)))
   h=fit_head(L,best[3],cap,deadline)
   if h is not None and h[0]>best[1]:best=h;updates.append(('head',model_summary(best,L.Q)))
   continue
  z,s=grow_state(L,best,cap,deadline,mode);gs.append(s)
  if z[2]==best[2]:break
  best=z;updates.append(('state clone',model_summary(best,L.Q)))
 return best,dict(offered=offered,checked=checked,updates=updates,edits=es,growth=gs,seconds=perf_counter()-t,
  complete_offered_scan=scan_complete and perf_counter()<deadline)
