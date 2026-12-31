"""Native exact WCA graph descriptor evaluator and semantic NSL1 consumer.
Requires wca_graph_cache.py and compiled libwca_graph.so. No data/parser.
"""
import ctypes as C
import numpy as np
from pathlib import Path
from time import perf_counter
from collections import Counter,defaultdict
from fractions import Fraction as F
import struct
from native_grouped_composition import RQ,ptr,NIL32,NIL64,NativeRefusal
from wca_graph_cache import GraphCache,packet,normalize

U=C.c_uint64;I=C.c_int64;V=C.c_void_p;UI=C.c_uint32
WR=np.dtype([('a','<u4'),('b','<u4'),('offset','<u8')],align=True)
WQ=np.dtype([('node','<u4'),('pad','<u4'),('begin','<u8'),('count','<u8')],align=True)
class Plan(C.Structure):
 _fields_=[(x,U)for x in ('nodes','terms','small','medium','big','maxbits','maxdegree','logical_bytes','kernel_max','base_mass')]+[('seconds',C.c_double)]
class Run(C.Structure):
 _fields_=[(x,U)for x in ('full','direct','reused','equal','group_products','node_values','max_evaluated_bits','groups','delta_groups','model_named_bytes')]+[(x,C.c_double)for x in ('compile_seconds','total_seconds')]
class Point(C.Structure):
 _fields_=[('m',U),('e',I)]
 def tuple(self):return int(self.m),int(self.e)
class Interval(C.Structure):
 _fields_=[('lo',Point),('hi',Point)]
 def tuple(self):return self.lo.tuple(),self.hi.tuple()
assert (C.sizeof(Plan),C.sizeof(Run),WR.itemsize,WQ.itemsize,C.sizeof(Interval))==(88,96,16,24,32)
def stats(x):return {k:getattr(x,k)for k,t in x._fields_}
def secs(deadline):return -1. if deadline is None else max(0.,deadline-perf_counter())
def point_value(z):
 m,e=z;return F(m)*F(2)**e
def outward(x,up):
 x=F(x)
 if not x:return (0,0)
 if not 0<x<=1:raise ValueError('probability endpoint')
 n,d=x.numerator,x.denominator;e=n.bit_length()-d.bit_length()
 if (n<d<<e if e>=0 else n<<(-e)<d):e-=1
 s=63-e;a,b=(n<<s,d)if s>=0 else(n,d<<(-s));m,r=divmod(a,b)
 if up and r:m+=1
 if m>>64:m>>=1;s-=1
 return m,-s
def native_root(j):return NIL32 if j is None else j

class WCA:
 def __init__(self,lib,cache,W,*,k,lo,hi,memory,deadline=None):
  t=perf_counter();self.h=None;self.cache=cache;self.base_wire=self.candidate_wire=None
  if not isinstance(cache,GraphCache)or len(W.model.symbols)!=cache.C:raise ValueError('graph cache ABI')
  X,B,D,R,K=packet(W,k,lo,hi);self.symbols=X.model.symbols;self.B=B;self.d=sum(B)
  self.k=k;self.lo=lo;self.hi=hi;self.g0=(1<<k)*(1<<(-lo));self.K=K;self.C=cache.C
  if max(K,self.d,self.g0,*B)>NIL64:raise NativeRefusal('weighted row envelope wire; exact arbitrary Python fallback')
  self.lib=C.CDLL(str(Path(lib).resolve()));i=C.c_int;w=C.c_double
  for name,ret,args in (
     ('wc_create',V,[UI,U,U,V,V,U,V,U,U,w,V,V]),('wc_free',None,[V]),
     ('wc_run',i,[V,V,U,V,U,i,w,V]),('wc_commit',i,[V]),
     ('wc_probs',i,[V,V,U,V,U,i,w,V]),('wc_export',i,[V,V,U,i,V,U,V,V])):
   f=getattr(self.lib,name);f.restype=ret;f.argtypes=args
  if not len(cache.nodes):
   self.plan=dict(status='base-only no-path graph; exact no chart',seconds=perf_counter()-t);self.h=False;return
  N,E=cache.nodes,cache.terms;p=Plan();rc=i()
  B1=np.array(B,dtype=np.uint64)
  self.h=self.lib.wc_create(self.C,K,self.g0,ptr(B1),ptr(N),len(N),ptr(E),len(E),memory,secs(deadline),C.byref(p),C.byref(rc))
  if not self.h:raise NativeRefusal(('weighted graph chart preparation',rc.value))
  self.plan=stats(p);self.plan['total_prepare_seconds']=perf_counter()-t
 def close(self):
  if self.h:self.lib.wc_free(self.h)
  self.h=None;self.base_wire=self.candidate_wire=None
 def __del__(self):
  try:self.close()
  except Exception:pass
 def run(self,W,*,candidate=True,deadline=None):
  t=perf_counter()
  if candidate:self.candidate_wire=None
  if self.h is None or candidate!=(self.base_wire is not None):raise ValueError('incumbent state')
  X,B,D,R,K=packet(W,self.k,self.lo,self.hi)
  if X.model.symbols!=self.symbols or B!=self.B or K!=self.K:raise NativeRefusal('changed symbol/base/precision plan')
  w=X.wire()
  if self.h is False:st=dict(status='base-only no-path graph')
  else:
   A=[];Z=[]
   for (a,b),z in sorted(R.items()):A.append((a,b,len(Z)));Z.extend(z)
   A=np.array(A,dtype=WR);Z=np.array(Z,dtype=np.uint64);s=Run()
   rc=self.lib.wc_run(self.h,ptr(A),len(A),ptr(Z),len(Z),int(candidate),secs(deadline),C.byref(s))
   if rc:raise NativeRefusal(('weighted exact candidate chart',rc))
   st=stats(s);st.update(packet_bytes=A.nbytes+Z.nbytes,status='complete')
  if candidate:self.candidate_wire=w
  else:self.base_wire=w
  st.update(total_python_seconds=perf_counter()-t,wire_bytes=len(w));return st
 def availability(self,candidate):
  if self.h is None or self.base_wire is None or candidate and self.candidate_wire is None:raise ValueError('no complete weighted chart')
 def probs(self,queries,*,candidate=False,deadline=None):
  """Input (expression_node_or_None, sorted unique label subset).
  No complete class vectors or count targets exported; actual positive
  numerator and denominator rounded DIRECTLY from native limbs."""
  self.availability(candidate);Q=tuple((node,tuple(ys))for node,ys in queries);A=[];Y=[]
  for node,ys in Q:
   if node is not None and (type(node)!=int or not 0<=node<len(self.cache.nodes)) or tuple(sorted(set(ys)))!=ys or any(type(y)!=int or not 0<=y<self.C for y in ys):
    raise ValueError('event subset ABI')
   A.append((native_root(node),0,len(Y),len(ys)));Y.extend(ys)
  t=perf_counter()
  if self.h is False:out=tuple((outward(F(sum(self.B[y]for y in s),self.d),False),outward(F(sum(self.B[y]for y in s),self.d),True))for j,s in Q)
  else:
   A=np.array(A,dtype=WQ);Y=np.array(Y,dtype=np.uint32);O=(Interval*len(A))()
   rc=self.lib.wc_probs(self.h,ptr(A),len(A),ptr(Y),len(Y),int(candidate),secs(deadline),O)
   if rc:raise NativeRefusal(('exact event interval export',rc))
   out=tuple(z.tuple()for z in O)
  return out,dict(queries=len(Q),labels=sum(len(s)for j,s in Q),endpoint_bytes=32*len(Q),seconds=perf_counter()-t)
 def exact(self,req,candidate=False,cap=None):
  self.availability(candidate);req=tuple(req)
  for j,y in req:
   if j is not None and (type(j)!=int or not 0<=j<len(self.cache.nodes)) or type(y)!=int or not 0<=y<=self.C:raise ValueError('exact factor query ABI')
  if self.h is False:return tuple(self.d if y==self.C else self.B[y]for j,y in req)
  A=np.array([(native_root(j),y)for j,y in req],dtype=RQ);off=np.empty(len(A)+1,np.uint64);N=U()
  rc=self.lib.wc_export(self.h,ptr(A),len(A),int(candidate),None,0,ptr(off),C.byref(N))
  if rc:raise NativeRefusal(('exact factor export size',rc))
  if cap is not None and N.value+A.nbytes+off.nbytes>cap:raise NativeRefusal('exact export cap')
  Z=np.empty(N.value,np.uint8);rc=self.lib.wc_export(self.h,ptr(A),len(A),int(candidate),ptr(Z),len(Z),ptr(off),C.byref(N))
  if rc:raise NativeRefusal(('exact factor export',rc))
  v=memoryview(Z);return tuple(int.from_bytes(v[int(a):int(b)],'little')for a,b in zip(off,off[1:]))
 def laws(self,candidate=False,cap=None):
  """Exact root laws, only for consumers requiring full vectors/reference."""
  J=tuple(sorted(set(self.cache.roots),key=lambda j:-1 if j is None else j));T=self.exact(((j,y)for j in J for y in range(self.C+1)),candidate,cap)
  P={}
  for i,j in enumerate(J):
   q=T[i*(self.C+1):(i+1)*(self.C+1)]
   if sum(q[:-1])!=q[-1]:raise ValueError('exact row normalization')
   P[j]=tuple(F(x,q[-1])for x in q[:-1])
  return tuple(P[j]for j in self.cache.roots)
 def commit(self):
  self.availability(True)
  if self.h is not False and self.lib.wc_commit(self.h):raise NativeRefusal('weighted candidate commit')
  self.base_wire=self.candidate_wire;self.candidate_wire=None

class LaunchPlan:
 """Causal deterministic class spelling event support, prepared ONCE.
 Onset input: (raw position, [(query index or None=base prior,
                  exact context weight, {(consumed_length,censor): labels})]).
 Each context has one deterministic nonempty spelling per class. Its
 matched complete/censored observed events disjoint; unlisted class mass
 is mismatch. Context weights sum1. Active zero match sites preserved.
 Query index is into graph cache input; no target/outcome is read here.
 """
 def __init__(self,cache,onsets,nbytes):
  t=perf_counter();self.C=cache.C;self.cache=cache;self.sites=[];keys={};self.queries=[]
  prev=-1
  for pos,contexts in onsets:
   if type(pos)!=int or not prev<pos<nbytes:raise ValueError('ordered causal launch position')
   prev=pos;E=defaultdict(Counter);total=F(0)
   for q,w,D in contexts:
    w=F(w)
    if w<=0 or q is not None and (type(q)!=int or not 0<=q<len(cache.roots)):raise ValueError('context mixture')
    total+=w;node=None if q is None else cache.roots[q];S=set()
    for (l,c),ys in D.items():
     ys=tuple(sorted(ys))
     if type(l)!=int or not 1<=l<=nbytes-pos or c not in (0,1)or c and l!=nbytes-pos or len(set(ys))!=len(ys)or any(type(y)!=int or not 0<=y<self.C for y in ys)or S.intersection(ys):raise ValueError('disjoint matched events')
     S.update(ys)
     if not ys:continue
     k=(node,ys);idx=keys.get(k)
     if idx is None:idx=len(keys);keys[k]=idx;self.queries.append(k)
     E[l,int(c)][idx]+=w
   if total!=1:raise ValueError('proper causal context mixture')
   self.sites.append((pos,tuple((l,c,tuple(sorted(D.items())))for (l,c),D in sorted(E.items()))))
  self.stats=dict(active=len(self.sites),terms=sum(len(T)for i,T in self.sites),distinct_queries=len(self.queries),seconds=perf_counter()-t)
 def build(self,native,*,candidate=False,deadline=None):
  if native.cache is not self.cache:raise ValueError('graph launch plan mismatch')
  t=perf_counter();P,M=native.probs(self.queries,candidate=candidate,deadline=deadline)
  z=bytearray(b'NSL1'+struct.pack('<Q',len(self.sites)))
  for i,T in self.sites:
   if deadline is not None and perf_counter()>=deadline:raise NativeRefusal('NSL1 packet deadline')
   z+=struct.pack('<QI',i,len(T))
   for l,c,D in T:
    if len(D)==1 and D[0][1]==1:a,b=P[D[0][0]]
    else:
     a,b=(outward(min(F(1),sum(w*point_value(P[q][j])for q,w in D)),bool(j))for j in (0,1))
    z+=struct.pack('<IBQqQq',l,c,*a,*b)
  M.update(active=len(self.sites),terms=self.stats['terms'],wire_bytes=len(z),total_seconds=perf_counter()-t)
  return bytes(z),M

