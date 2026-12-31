"""Shared descriptor polynomial DAG and native BCA2 exact evaluator.
Input is already parsed, grouped relation-word descriptors; no corpus/parser.
Root learner remains independent. Native refusal has original exact grouped
reference fallback (caller resource decision), never a guessed prediction.
"""
from collections import Counter
from fractions import Fraction as F
from functools import reduce
from math import gcd
from time import perf_counter
from pathlib import Path
import ctypes as C
import numpy as np
import hashlib
from binary_composition_learning import Model,decode,reduced,normalize
from certified_log_accumulation import canonical
from big_factor_log_intervals import score_big
from grouped_composition_learner import certified_sign
from pretrain_experiments_fused_signed_score_20261231 import LogTable

NIL32=(1<<32)-1;NIL64=(1<<64)-1;LIM=(1<<63)-1
def ptr(a):return a.ctypes.data_as(C.c_void_p)
def stat(q):return {k:int(getattr(q,k))for k,t in q._fields_}
def strides(names):return np.dtype(names,align=True)
ND=strides([('begin','<u8'),('count','<u8'),('kind','<u4'),('pad','<u4')])
ET=strides([('a','<u4'),('b','<u4'),('m','<u8')])
OB=strides([('node','<u4'),('y','<u4'),('count','<u8')])
RL=strides([('a','<u4'),('b','<u4'),('mode','<u4'),('y','<u4'),('gamma','<u8'),('offset','<u8')])
RQ=strides([('node','<u4'),('y','<u4')])
assert (ND.itemsize,ET.itemsize,OB.itemsize,RL.itemsize,RQ.itemsize)==(24,16,16,32,8)
class NativeRefusal(RuntimeError):pass
class Plan(C.Structure):
 _fields_=[(x,C.c_uint64)for x in ('nodes','terms','observations','small','medium','big','maxbits','maxexp','logical_bytes','Q')]
class GroupStats(C.Structure):
 _fields_=[(x,C.c_uint64)for x in ('pairs','groups','rectangle_groups','rectangles','products','adds','pairplan_bytes','dense_pairs','dense_unique','dense_payload_bytes','sparse_pairs','sparse_unique','sparse_payload_bytes','sparse_support','delta_pairs','delta_groups','delta_rectangle_groups','delta_products','delta_pairplan_bytes','compile_ns')]
assert C.sizeof(GroupStats)==160
class Run(C.Structure):
 _fields_=[(x,C.c_uint64)for x in ('full','direct','reused','equal','contractions','node_values','seconds_ns')]
class Score(C.Structure):
 _fields_=[('lo',C.c_int64),('hi',C.c_int64),('correct',C.c_uint64),('total',C.c_uint64),('zero',C.c_uint64)]
class LogABI(C.Structure):
 _fields_=[('h',C.c_uint32),('r',C.c_uint32),('u',C.c_uint32),('pad',C.c_uint32),('curve',C.c_uint64),('table',C.c_void_p)]
assert C.sizeof(Plan)==80 and C.sizeof(Run)==56 and C.sizeof(Score)==40 and C.sizeof(LogABI)==32

class DescriptorDAG:
 """Model-independent exact hash-consing up to positive integer scalar.
 For every expression return (canonical_node, external scalar). A parent
 multiplies its edge coefficients by child scalar(s); no change of weights
 between different path/tree derivations. Root normalization cancels scale.
 """
 def __init__(self,D,classes,deadline=None):
  t=perf_counter();self.C=classes;self.keys=[];self.index={};self.words={};self.roots={};self.counts=Counter();self.original_descriptors=len(D)
  if not 1<=classes<NIL32 or not D:raise ValueError('classes/grouped descriptors')
  def check():
   if deadline is not None and perf_counter()>=deadline:raise NativeRefusal('descriptor compile deadline')
  self.check=check
  for desc,c in D.items():
   check()
   if not desc or len({len(w)for w,n in desc})!=1 or any(not w or type(n)!=int or n<=0 for w,n in desc)or len(c)!=classes or any(type(n)!=int or n<0 for n in c)or sum(c)<=0:raise ValueError('same-length grouped contract')
   root,scale=self.combine(2,((self.word(tuple(w)),n)for w,n in desc));self.roots[desc]=root
   for y,k in enumerate(c):
    if k:self.counts[root,y]+=k
  self.outcomes=tuple((j,y,n)for (j,y),n in sorted(self.counts.items()))
  self.events=sum(n for j,y,n in self.outcomes)
  if len(self.keys)>=NIL32 or self.events>NIL64 or any(n>NIL64 for _,_,n in self.outcomes):raise NativeRefusal('native row/count width; exact reference')
  N=[];E=[]
  for kind,terms in self.keys:
   N.append((len(E),len(terms),kind,0))
   if any(n>NIL64 for a,b,n in terms):raise NativeRefusal('native multiplicity width; exact reference')
   E.extend(terms)
  self.nodes=np.array(N,dtype=ND);self.terms=np.array(E,dtype=ET);self.obs=np.array(list(self.outcomes),dtype=OB)
  self.stats=dict(original_descriptors=len(D),unique_word_spans=len(self.words),unique_nodes=len(N),terms=len(E),
     distinct_root_laws=len(set(self.roots.values())),counted_targets=len(self.outcomes),events=self.events,
     arrays_bytes=self.nodes.nbytes+self.terms.nbytes+self.obs.nbytes,seconds=perf_counter()-t)
 def intern(self,kind,T):
  self.check();g=reduce(gcd,T.values());A=tuple((a,b,n//g)for (a,b),n in sorted(T.items()))
  if kind==2 and len(A)==1:
   a,b,n=A[0];assert b==NIL32 and n==1;return a,g
  k=(kind,A)
  if k not in self.index:
   self.index[k]=len(self.keys);self.keys.append(k)
  return self.index[k],g
 def leaf(self,x):
  return self.intern(0,{(x,NIL32):1})
 def combine(self,kind,terms):
  T=Counter()
  if kind==1:
   for (a,s),(b,u),n in terms:T[a,b]+=n*s*u
  else:
   for (a,s),n in terms:T[a,NIL32]+=n*s
  return self.intern(kind,T)
 def word(self,w):
  if any(type(x)!=int for x in w):raise ValueError('integer relation IDs')
  # All original OOV labels have the same proper model base law. More
  # sharing is exact, never infer semantics/aliases between known labels.
  w=tuple(x if 0<=x<self.C else self.C for x in w)
  if w in self.words:return self.words[w]
  # Bottom-up substring closure avoids recursion-depth dependence.
  for n in range(1,len(w)+1):
   for i in range(len(w)-n+1):
    v=w[i:i+n]
    if v in self.words:continue
    self.words[v]=self.leaf(v[0])if n==1 else self.combine(1,((self.words[v[:j]],self.words[v[j:]],1)for j in range(1,n)))
  return self.words[w]
class NativeLib:
 def __init__(self,path):
  self.lib=C.CDLL(str(Path(path).resolve()));z=C.c_void_p;u=C.c_uint64;i=C.c_int
  for n,ret,arg in (
   ('bca_create',z,[C.c_uint32,u,z,z,u,z,u,z,u,u,z,z]),
   ('bca_free',None,[z]),('bca_group_stats',i,[z,z]),('bca_run',i,[z,z,u,z,u,i,C.c_double,z]),
   ('bca_commit',i,[z]),('bca_map',i,[z,i,z,z]),('bca_export',i,[z,z,u,i,z,u,z,z]),('bca_score',i,[z,i,i,C.c_int64,z,z])):
   f=getattr(self.lib,n);f.restype=ret;f.argtypes=arg
class ScoreTable:
 def __init__(self,events,maxbits,max_fee,seconds,memory):
  t=perf_counter();g=max(68,events*(maxbits+2)+8*max_fee)
  if g>LIM or memory<32:raise NativeRefusal('score table word/payload')
  r=(LIM//g).bit_length()-1;self.Q=1<<r;h=0;chosen=None
  while 16*((1<<h)+1)<=memory and (h==0 or seconds is None or perf_counter()-t<seconds):
   T=LogTable(h,r,64);d=max(max(y[0]-x[0],y[1]-x[1])for x,y in zip(T.table,T.table[1:]))
   # Planning width, actual native score always directed; top63 wide
   # args add at most a tick at this score scale. Stop by a physical byte.
   width=T.curve+(d+T.T-1)//T.T+5;chosen=(T,width)
   if 2*events*width<=8*self.Q:break
   h+=1
  if chosen is None:raise NativeRefusal('no score table')
  self.T,self.width=chosen;T=self.T;self.array=np.array(T.table,dtype=np.uint64);self.abi=LogABI(T.h,T.r,T.u,0,T.curve,ptr(self.array))
  self.stats=dict(bytes=self.array.nbytes,seconds=perf_counter()-t,precision=r,table_exponent=T.h,planning_width_ticks=self.width)
class LawAdapter:
 """Any proper categorical model with actual wire/decode and exact law.
 Common d*2^k denominator admission. Optional pairs iterator MUST include
 every nondefault pair; default enumerates all C², no omitted law.
 """
 def __init__(self,pack,unpack,pairs=None):
  self.pack=pack;self.unpack=unpack;self.pairs=pairs
 def wire(self,M):return self.pack(M)
 def packet(self,M,B,d,G):
  w=self.pack(M);X=self.unpack(w);C=len(B)
  if len(X.symbols)!=C or tuple(reduced(X.base))!=B:raise NativeRefusal('adapter base changed')
  A=[];T=[];cache={};base=tuple(F(x,d)for x in B);Q=d*G
  for a,b in (self.pairs(X)if self.pairs is not None else ((a,b)for a in range(C)for b in range(C))):
   law=tuple(map(F,X.law(a,b)))
   if law==base:continue
   if law not in cache:
    if len(law)!=C or min(law)<=0 or sum(law)!=1:raise ValueError('proper positive row')
    # Once per actual exact shared categorical law, not once per ref.
    beta=min(x/u for x,u in zip(law,base));g=G*(1-beta)
    V=tuple((i,(x-beta*u)*G)for i,(x,u)in enumerate(zip(law,base))if x!=beta*u)
    rec=None
    if 0<beta<1 and g.denominator==1 and 0<g<G and 0<len(V)<C and all(v.denominator==1 and v>0 for i,v in V):
     if len(V)==1:rec=(0,V[0][0],int(g),0)
     elif 2*len(V)<=C:
      rec=(2,len(V),int(g),len(T));T.extend(x for i,v in V for x in (i,int(v)))
    if rec is None:
     z=tuple(q*Q for q in law)
     if any(x.denominator!=1 for x in z):raise NativeRefusal('adapter row denominator outside common Q')
     rec=(1,0,0,len(T));T.extend(map(int,z))
    cache[law]=rec
   A.append((a,b,*cache[law]))
  return w,X,np.array(A,dtype=RL),np.array(T,dtype=np.uint64)

class GroupedNative:
 def __init__(self,lib,D,M,*,common_k=None,memory,deadline=None,table_memory=0,table_seconds=None,fee_bound=None,adapter=None):
  t=perf_counter();self.h=None;self.N=lib if isinstance(lib,NativeLib)else NativeLib(lib);self.C=len(M.symbols);self.symbols=M.symbols
  self.B=tuple(reduced(M.base));self.d=sum(self.B);self.adapter=adapter
  if adapter is not None and common_k is None:raise ValueError('explicit common width for generic law adapter')
  k=max((r[1]for r in M.rows.values()),default=0)if adapter is None else 0
  self.k=k if common_k is None else int(common_k)
  if not k<=self.k<64 or self.d*(1<<self.k)>NIL64:raise NativeRefusal('common kernel word; exact grouped reference')
  self.G=1<<self.k;self.D=D if isinstance(D,DescriptorDAG)else DescriptorDAG(D,self.C,deadline)
  if self.D.C!=self.C:raise ValueError('descriptor alphabet')
  if deadline is not None and perf_counter()>=deadline:raise NativeRefusal('deadline before native planning')
  B=np.array(self.B,np.uint64);q=Plan();rc=C.c_int();Q=self.D
  self.h=self.N.lib.bca_create(self.C,self.G,ptr(B),ptr(Q.nodes),len(Q.nodes),ptr(Q.terms),len(Q.terms),ptr(Q.obs),len(Q.obs),memory,C.byref(q),C.byref(rc))
  if not self.h:raise NativeRefusal(('native structural plan',rc.value))
  self.plan=stat(q);self._base_wire=None;self._candidate_wire=None;self.table=None
  self.stats=dict(descriptor=self.D.stats,plan=self.plan,common_k=self.k,seconds=perf_counter()-t)
  if table_memory:
   f=len(M.wire()if adapter is None else adapter.wire(M))if fee_bound is None else int(fee_bound)
   try:self.table=ScoreTable(self.D.events,self.plan['maxbits'],f,table_seconds,table_memory)
   except NativeRefusal:self.table=None
  self.stats.update(table=None if self.table is None else self.table.stats,total_prepare_seconds=perf_counter()-t)
 def close(self):
  if self.h:self.N.lib.bca_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass
 def packet(self,M):
  # Actual canonical portable CP is authority, not an unstaged approximate
  # rule table. Reuse requires unchanged base/symbol code and common k cap.
  if self.adapter is not None:
   w,X,R,T=self.adapter.packet(M,self.B,self.d,self.G)
   if X.symbols!=self.symbols:raise NativeRefusal('adapter alphabet changed')
   return w,R,T
  w=M.wire();M=decode(w)
  if M.symbols!=self.symbols or tuple(reduced(M.base))!=self.B:raise NativeRefusal('base change needs a new plan')
  A=[];T=[];cache={}
  for (a,b),(mode,k,t)in sorted(M.rows.items()):
   if k>self.k:raise NativeRefusal('candidate width outside common batch; new integer plan or reference')
   g=1<<(self.k-k)
   if mode==0:A.append((a,b,0,t[0],t[1]*g,0))
   else:
    z=tuple(x*g*self.d for x in t)
    if z not in cache:cache[z]=len(T);T.extend(z)
    A.append((a,b,1,0,0,cache[z]))
  return w,np.array(A,dtype=RL),np.array(T,dtype=np.uint64)
 def run(self,M,*,candidate=True,deadline=None):
  t=perf_counter()
  if candidate:self._candidate_wire=None
  w,R,T=self.packet(M);z=Run();sec=-1.0 if deadline is None else max(0.,deadline-perf_counter())
  rc=self.N.lib.bca_run(self.h,ptr(R),len(R),ptr(T),len(T),int(candidate),sec,C.byref(z))
  st=dict(stat(z),status='complete'if rc==0 else 'unresolved native run',return_code=rc,
          seconds=perf_counter()-t,rule_arrays_bytes=R.nbytes+T.nbytes,wire_bytes=len(w))
  if rc==0:
   v=GroupStats();q=self.N.lib.bca_group_stats(self.h,C.byref(v))
   if q!=0:raise NativeRefusal(('group stats',q))
   st['physical_groups']=stat(v)
   if candidate:self._candidate_wire=w
   else:self._base_wire=w
  return rc==0,st
 def _export(self,req,cand):
  if self._base_wire is None or cand and self._candidate_wire is None:raise ValueError('unavailable chart')
  A=np.array(list(req),dtype=RQ);off=np.empty(len(A)+1,np.uint64);N=C.c_uint64()
  rc=self.N.lib.bca_export(self.h,ptr(A),len(A),int(cand),None,0,ptr(off),C.byref(N))
  if rc!=0:raise NativeRefusal(('integer factor size',rc))
  Z=np.empty(N.value,np.uint8);rc=self.N.lib.bca_export(self.h,ptr(A),len(A),int(cand),ptr(Z),len(Z),ptr(off),C.byref(N))
  if rc!=0:raise NativeRefusal(('integer export',rc))
  v=memoryview(Z);return tuple(int.from_bytes(v[int(a):int(b)],'little')for a,b in zip(off,off[1:])),len(Z)+A.nbytes+off.nbytes
 def laws(self,candidate=False):
  # Explicit full vector consumer. Use counted score instead when only
  # likelihood/MAP is required, so no all-Class×root Python Fractions.
  S=tuple(sorted(set(self.D.roots.values())));q,n=self._export(((j,y)for j in S for y in range(self.C+1)),candidate)
  R={}
  for k,j in enumerate(S):
   z=q[k*(self.C+1):(k+1)*(self.C+1)];assert sum(z[:-1])==z[-1];R[j]=tuple(F(x,z[-1])for x in z[:-1])
  return {d:R[j]for d,j in self.D.roots.items()},dict(export_bytes=n,root_laws=len(R))
 def factors(self,candidate=False,relative=False,fee=0):
  O=self.D.outcomes;req=tuple((j,y)for j,y,n in O);P,k=self._export(req,candidate)
  Q,h=self._export(req if relative else tuple((j,self.C)for j,y,n in O),False)
  A=Counter({2:-8*fee})
  for (j,y,n),p,q in zip(O,P,Q):
   if not p or not q:return None,dict(status='zero observed target probability',export_bytes=k+h)
   A[p]+=n;A[q]-=n
  return canonical(A.items()),dict(status='complete exact counted factor export',export_bytes=k+h)
 def map(self,candidate=False):
  if self._base_wire is None or candidate and self._candidate_wire is None:raise ValueError('unavailable chart')
  a=C.c_uint64();b=C.c_uint64();rc=self.N.lib.bca_map(self.h,int(candidate),C.byref(a),C.byref(b))
  if rc!=0:raise NativeRefusal(('exact MAP consumer',rc))
  return int(a.value),int(b.value)
 def score(self,*,candidate=False,relative=False,priced=True,deadline=None):
  if self._base_wire is None or candidate and self._candidate_wire is None or relative and not candidate:raise ValueError('unavailable chart')
  w=self._candidate_wire if candidate else self._base_wire
  fee=(len(w)-(len(self._base_wire)if relative else 0))if priced else 0
  t=perf_counter();st={}
  if self.table is not None and -(1<<63)<=fee<1<<63:
   s=Score();rc=self.N.lib.bca_score(self.h,int(candidate),int(relative),fee,C.byref(self.table.abi),C.byref(s));st=dict(stat(s),return_code=rc)
   if rc==3:return None,dict(st,status='zero observed target; no finite score',seconds=perf_counter()-t)
   if rc==0:
    l,u=F(s.lo,self.table.Q),F(s.hi,self.table.Q)
    if not relative or l>0 or u<0 or l==u==0:
     return (l,u),dict(st,status='certified native log interval',sign=(1 if l>0 else -1 if u<0 else 0)if relative else None,seconds=perf_counter()-t)
  # Exact factor consumer for unresolved intervals, wide arithmetic, or
  # when full log-table preparation isn't worthwhile. Never guess a sign.
  R,q=self.factors(candidate,relative,fee);st.update(q)
  if 'correct' not in st or st.get('return_code')!=0:st['correct'],st['total']=self.map(candidate)
  if R is None:return None,dict(st,seconds=perf_counter()-t)
  if relative:
   end=float('inf')if deadline is None else deadline
   sign,iv=certified_sign(R,end)
  else:
   p=max(1,(3*sum(abs(e)for n,e in R)).bit_length());a,b=score_big(R,p);iv=(F(a,1<<p),F(b,1<<p));sign=None
  return iv,dict(st,status='certified exact-factor interval'if sign is not None or not relative else'unresolved exact sign',sign=sign,seconds=perf_counter()-t)
 def commit(self):
  if self._candidate_wire is None:raise ValueError('no complete candidate')
  rc=self.N.lib.bca_commit(self.h)
  if rc!=0:raise NativeRefusal(('native commit',rc))
  self._base_wire=self._candidate_wire;self._candidate_wire=None

