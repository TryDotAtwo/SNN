"""Native WSC1 dual graph quotient evaluator.
Uses the same graph cache, LaunchPlan and actual immutable score ABI.
No corpus/parser. Only declared binary success masks over full WCA kernel.
"""
from wca_graph_native import (WCA,Plan,Run,Interval,WR,UI,U,V,I,C,np,ptr,RQ,
    NIL64,NativeRefusal,GraphCache,packet,native_root,point_value,secs,stats,
    outward,LaunchPlan)
from weighted_success_composition import WSC
from types import SimpleNamespace
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F

class WSPlan(C.Structure):
 _fields_=[('shared',Plan),('channels',U)]
class WSRun(C.Structure):
 _fields_=[('full',Run),('success',Run),('total_seconds',C.c_double)]
assert C.sizeof(WSPlan)==96 and C.sizeof(WSRun)==200

def row_packet(R):
 A=[];Z=[]
 for (a,b),z in sorted(R.items()):A.append((a,b,len(Z)));Z.extend(z)
 return np.array(A,dtype=WR),np.array(Z,dtype=np.uint64)

def dual_packet(X,k,lo,hi):
 X=WSC.read(X.wire());W,B,D,R,K=packet(X.W,k,lo,hi);C=len(B)
 default=D if X.default else (0,)*C;S={}
 for p in set(R)|set(X.masks):
  A=R.get(p,D);allowed=set(X.get(p));q=tuple(v if y in allowed else 0 for y,v in enumerate(A))
  if q!=default:S[p]=q
 return X,B,D,R,default,S,K

def dual_reference(cache,X,k,lo,hi,deadline=None):
 X,B,D,R,DS,S,K=dual_packet(X,k,lo,hi)
 C=len(B);A={(x,y):R.get((x,y),D)for x in range(C)for y in range(C)}
 P={(x,y):S.get((x,y),DS)for x in range(C)for y in range(C)}
 # Independent arbitrary integer shared expression interpreter must
 # permit all-zero successful cells; never normalize S alone.
 def vals(K):
  d=sum(B);rows=[]
  for kind,T in cache.E.keys:
   if deadline is not None and perf_counter()>=deadline:raise NativeRefusal('dual arbitrary integer deadline')
   z=[0]*C
   if kind==0:
    for a,b,m in T:
     if a==C:
      for j,q in enumerate(B):z[j]+=m*q
     else:z[a]+=m*d
   else:
    for a,b,m in T:
     for x,p in enumerate(rows[a]):
      if p:
       for y,q in enumerate(rows[b]):
        if q:
         for c,t in enumerate(K[x,y]):z[c]+=m*p*q*t
   rows.append(tuple(z))
  return rows
 f,s=vals(A),vals(P);base=X.W.model.base;out=[]
 for j in cache.roots:
  if j is None:out.append((base,F(0),(F(0),)*C));continue
  Z=sum(f[j]);T=tuple(F(v,Z)for v in s[j]);p=sum(T)
  if not 0<=p<=1 or any(x>y for x,y in zip(s[j],f[j])):raise ValueError('success subset')
  out.append((tuple(x+(1-p)*b for x,b in zip(T,base)),p,T))
 return tuple(out)

class WSCNative(WCA):
 """Exact full and success charts share one immutable graph/route plan.
 Inherited .probs() and LaunchPlan.build() return PROPER fallback law,
 not success-conditioned law. .success() exposes separate mass interval.
 """
 def __init__(self,lib,cache,X,*,k,lo,hi,memory,deadline=None):
  t=perf_counter();self.h=None;self.cache=cache;self.base_wire=self.candidate_wire=None
  if not isinstance(cache,GraphCache)or len(X.W.model.symbols)!=cache.C:raise ValueError('graph cache ABI')
  X,B,D,R,DS,S,K=dual_packet(X,k,lo,hi);self.symbols=X.W.model.symbols;self.B=B;self.d=sum(B)
  self.k=k;self.lo=lo;self.hi=hi;self.g0=(1<<k)*(1<<(-lo));self.K=K;self.C=cache.C
  if max(K,self.d,self.g0,*B)>NIL64:raise NativeRefusal('weighted row envelope wire; exact arbitrary Python fallback')
  L=C.CDLL(str(Path(lib).resolve()));i=C.c_int;w=C.c_double;self._cdll=L
  for name,ret,args in (
     ('ws_create',V,[UI,U,U,V,V,U,V,U,U,w,V,V]),('ws_free',None,[V]),
     ('ws_run',i,[V,V,U,V,U,U,V,U,V,U,i,w,V]),('ws_commit',i,[V]),
     ('ws_probs',i,[V,V,U,V,U,i,w,V]),('ws_success',i,[V,V,U,i,w,V]),
     ('ws_export',i,[V,V,U,i,i,V,U,V,V])):
   f=getattr(L,name);f.restype=ret;f.argtypes=args
  # Narrow compatible v1 WCA consumer hooks, no C ABI alias ambiguity.
  self.lib=SimpleNamespace(wc_free=L.ws_free,wc_commit=L.ws_commit,wc_probs=L.ws_probs)
  if not len(cache.nodes):
   self.plan=dict(status='base-only no-path graph; exact no chart',seconds=perf_counter()-t);self.h=False;return
  N,E=cache.nodes,cache.terms;p=WSPlan();rc=i();B1=np.array(B,dtype=np.uint64)
  self.h=L.ws_create(self.C,K,self.g0,ptr(B1),ptr(N),len(N),ptr(E),len(E),memory,secs(deadline),C.byref(p),C.byref(rc))
  if not self.h:raise NativeRefusal(('dual weighted graph preparation',rc.value))
  self.plan=stats(p.shared);self.plan.update(channels=p.channels,total_prepare_seconds=perf_counter()-t)
 def run(self,X,*,candidate=True,deadline=None):
  t=perf_counter()
  if candidate:self.candidate_wire=None
  if self.h is None or candidate!=(self.base_wire is not None):raise ValueError('incumbent state')
  X,B,D,R,DS,S,K=dual_packet(X,self.k,self.lo,self.hi)
  if X.W.model.symbols!=self.symbols or B!=self.B or K!=self.K:raise NativeRefusal('changed symbol/base/precision plan')
  w=X.wire()
  if self.h is False:st=dict(status='base-only no-path graph')
  else:
   A,Z=row_packet(R);H,Q=row_packet(S);s=WSRun()
   rc=self._cdll.ws_run(self.h,ptr(A),len(A),ptr(Z),len(Z),self.g0 if X.default else 0,ptr(H),len(H),ptr(Q),len(Q),int(candidate),secs(deadline),C.byref(s))
   if rc:raise NativeRefusal(('dual exact weighted candidate chart',rc))
   st=dict(status='complete',full=stats(s.full),success=stats(s.success),total_native_seconds=s.total_seconds,packet_bytes=A.nbytes+Z.nbytes+H.nbytes+Q.nbytes)
  if candidate:self.candidate_wire=w
  else:self.base_wire=w
  st.update(total_python_seconds=perf_counter()-t,wire_bytes=len(w));return st
 def exact(self,req,candidate=False,cap=None,success=False):
  self.availability(candidate);req=tuple(req)
  for j,y in req:
   if j is not None and (type(j)!=int or not 0<=j<len(self.cache.nodes))or type(y)!=int or not 0<=y<=self.C:raise ValueError('dual factor query ABI')
  if self.h is False:return tuple(0 if success else self.d if y==self.C else self.B[y]for j,y in req)
  A=np.array([(native_root(j),y)for j,y in req],dtype=RQ);off=np.empty(len(A)+1,np.uint64);N=U()
  call=self._cdll.ws_export
  rc=call(self.h,ptr(A),len(A),int(candidate),int(success),None,0,ptr(off),C.byref(N))
  if rc:raise NativeRefusal(('dual exact factor export size',rc))
  if cap is not None and N.value+A.nbytes+off.nbytes>cap:raise NativeRefusal('dual exact export cap')
  Z=np.empty(N.value,np.uint8);rc=call(self.h,ptr(A),len(A),int(candidate),int(success),ptr(Z),len(Z),ptr(off),C.byref(N))
  if rc:raise NativeRefusal(('dual exact factor export',rc))
  v=memoryview(Z);return tuple(int.from_bytes(v[int(a):int(b)],'little')for a,b in zip(off,off[1:]))
 def details(self,candidate=False,cap=None):
  J=tuple(sorted(set(self.cache.roots),key=lambda j:-1 if j is None else j));Q=tuple((j,y)for j in J for y in range(self.C+1))
  F0=self.exact(Q,candidate,cap);S0=self.exact(Q,candidate,cap,True);P={};B=tuple(F(x,self.d)for x in self.B)
  for i,j in enumerate(J):
   k=i*(self.C+1);a=F0[k:k+self.C+1];s=S0[k:k+self.C+1]
   if sum(a[:-1])!=a[-1]or sum(s[:-1])!=s[-1]or any(x>y for x,y in zip(s,a))or a[-1]<=0:raise ValueError('dual exact root subset')
   T=tuple(F(x,a[-1])for x in s[:-1]);p=F(s[-1],a[-1]);P[j]=(tuple(x+(1-p)*b for x,b in zip(T,B)),p,T)
  return tuple(P[j]for j in self.cache.roots)
 def laws(self,candidate=False,cap=None):return tuple(x[0]for x in self.details(candidate,cap))
 def success(self,roots,*,candidate=False,deadline=None):
  self.availability(candidate);R=tuple(roots)
  if any(j is not None and (type(j)!=int or not 0<=j<len(self.cache.nodes))for j in R):raise ValueError('dual root ABI')
  if self.h is False:return tuple(((0,0),(0,0))for j in R)
  A=np.array([native_root(j)for j in R],dtype=np.uint32);O=(Interval*len(A))()
  if self._cdll.ws_success(self.h,ptr(A),len(A),int(candidate),secs(deadline),O):raise NativeRefusal('dual success mass interval')
  return tuple(x.tuple()for x in O)

