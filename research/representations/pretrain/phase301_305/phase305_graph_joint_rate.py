"""Common global simplex all-rate source bound from aligned private R32 columns.
No new raw scan or graph feature variants. Numerical row-scaled Frank–Wolfe
only proposes a rational positive old-reserve point. Native directed tangent
on exact hi endpoints is authority. No actual joint checkpoint accepted.
"""
from pathlib import Path
import json,sys,time,math,ctypes as C,resource
from contextlib import ExitStack
import numpy as np
from raw_graph_rate_panel import bind_column,mapped,Signed,R,U,signed,readbox
from proper_gate_gc import nats_ticks
class Out(C.Structure):_fields_=[('raw_lo',Signed),('raw_hi',Signed),('maxgrad',R)]
class Receipt(C.Structure):_fields_=[(k,U)for k in ('records','columns','complete','reason','log_calls','named_work_upper')]+[('seconds',C.c_double)]
assert C.sizeof(Out)==80 and C.sizeof(Receipt)==56
DT=np.dtype([('lm','<u8'),('le','<i8'),('hm','<u8'),('he','<i8')])
def run(prefix,lib,sec,limb_cap,scope="all"):
 t=time.monotonic();M=json.loads(Path(prefix+'.columns.private.json').read_text());assert M['complete'];R0=M['columns'];N=M['events'];bits=24;Z=1<<bits
 if len(R0)!=13:raise ValueError('actual Phase304 complete declared source bank')
 if scope not in ('all','suffix'):raise ValueError('actual all or matched suffix control')
 I=tuple(i for i,r in enumerate(R0)if scope=='all' or all(M['features'][j]['tag']==0 for j in r['group']));R0=tuple(R0[i]for i in I);K=len(R0)
 if N<1 or K<1 or any(x['records']!=N for x in R0):raise ValueError('actual complete column extent')
 B=tuple(bind_column(x,t+sec)for x in R0);P=Out();T=Receipt()
 with ExitStack() as E:
  maps=[E.enter_context(mapped(x))for x in B];A=[C.c_char.from_buffer(m)for m in maps]
  V=[np.ndarray((N,),dtype=DT,buffer=m)for m in maps]
  try:
   # Row max exponent chosen from exact endpoint fields, incl old1.
   e=np.full(N,-63,dtype=np.int64)
   for v in V:np.maximum(e,np.where(v['hm']!=0,v['he'],-63),out=e)
   H=np.empty((N,K+1),np.float64);H[:,0]=np.ldexp(np.ones(N),np.maximum(-63-e,-1074).astype(np.int32))
   for j,v in enumerate(V,1):
    H[:,j]=np.ldexp(v['hm'].astype(np.float64)/float(1<<63),np.maximum(v['he']-e,-1074).astype(np.int32));H[:,j][v['hm']==0]=0
   p=np.zeros(K+1);p[0]=1.;it=0
   # Reserve enough actual time for native exact tangent; no numerical
   # iterations are proof. Physical stop 1 byte dual gap.
   if np.all(np.isfinite(H)) and np.all(H[:,0]>0):
    end=t+sec/2
    while time.monotonic()<end:
     v=H@p
     if np.any(v<=0):break
     grad=(H/v[:,None]).sum(0);j=int(np.argmax(grad));gap=float(grad[j]-N)
     if not np.isfinite(gap)or gap/math.log(2)<8:break
     q=H[:,j]-v;a=0.;b=1.
     while (b-a)*N>1:
      c=(a+b)/2
      if np.sum(q/(v+c*q))>0:a=c
      else:b=c
     x=(a+b)/2;p*=1-x;p[j]+=x;it+=1
   weights=[int(math.ceil((N+1)*x))for x in p];weights[0]=max(1,weights[0]);del H
   f=C.CDLL(str(Path(lib).resolve())).raw_graph_joint_point;f.argtypes=[C.POINTER(C.c_void_p),C.POINTER(U),U,U,C.c_uint,U,C.c_double,C.POINTER(Out),C.POINTER(Receipt)];f.restype=C.c_int
   ptr=(C.c_void_p*K)(*(C.addressof(a)for a in A));w=(U*(K+1))(*weights);quote=N*((K+1)*12+4*bits+8)
   remain=t+sec-time.monotonic()
   if remain<=0:raise TimeoutError('actual native tangent reserve')
   rc=f(ptr,w,N,K,bits,quote,remain,C.byref(P),C.byref(T))
   if rc or not T.complete or T.records!=N or T.columns!=K:raise RuntimeError(f'actual native source joint refusal {rc}/{T.reason}')
  finally:
   v=None;del V;del A
 lo,hi=signed(P.raw_lo),signed(P.raw_hi);grad=readbox(P.maxgrad,limb_cap)[1];gap=max(0,grad-N);upper=hi+nats_ticks(gap,bits)[1]
 return dict(scope='complete common global simplex over actual selected fixed source graph ticket laws plus strongest ECF1; actual directed high endpoint tangent, not arbitrary dynamic route or independent quality; code/state fee not included',events=N,columns=K,selected_group_indices=I,control=scope,weights=weights,proposal_support=sum(w>0 for w in weights),numeric_steps=it,raw_point_bits=[lo/Z,hi/Z],all_rate_raw_upper_bits=upper/Z,tangent_gap_bits=(upper-hi)/Z,native={k:getattr(T,k)for k,_ in T._fields_},seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 scope=sys.argv[5]if len(sys.argv)>5 else 'all';r=run(sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),scope);Path('phase305_graph_joint_'+('rate'if scope=='all'else 'suffix')+'.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
