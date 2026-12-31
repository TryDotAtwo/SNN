"""One pre-frozen base/expanded/static/recurrent native causal probability
consumer. No intermediate ledger or online adaptation. Exact factor NLL;
CPU teacher-forced likelihood throughput, not free-running generation.
"""
import ctypes as C,hashlib,json,resource
from pathlib import Path
from time import perf_counter
import numpy as np
from ctw_quant_eval_frozen import load_model
from ctw_mdl import Refuse
from ctw_quant_joint import QModel,ScaledScorer,row_score
from residual_raw import unpack,pack
from collections import defaultdict

def sha(w):return hashlib.sha256(w).hexdigest()
def ptr(x):return x.ctypes.data_as(C.c_void_p)
def get_native(path):
 a=C.CDLL(path).frozen_ac_rfa;p=C.c_void_p;i=C.c_uint32;u=C.c_uint64
 a.argtypes=[p,u,p,p,p,i,i,i,p,i,p,p,p,p];a.restype=C.c_int;return a

def compile_arm(w,head,memory):
 M,Cmp=load_model(w);E=Cmp(M,memory);m=unpack(head);assert pack(m)==head
 C=2*len(M.ids);K=m.K
 if not 0<len(E.ch[0])<1<<32 or not 0<C<1<<32 or not 0<K<1<<32 or E.ch[0].itemsize!=4:raise OverflowError('native route word contract')
 payload=E.log['packed_runtime_arrays']+C*K*32+1024*K
 if payload>memory:raise MemoryError('complete named compiler/count payload cap')
 phase={}
 for p in range(8):
  for j in set(E.out[p::8]):
   if j in phase and phase[j]!=p:raise ValueError('context phase unstable')
   phase[j]=p
 n=np.zeros((K,C),dtype=np.uint64);d=n.copy()
 for j,row in E.rows.items():
  if j not in phase:continue
  if isinstance(M,QModel):a,b=row
  else:a,b=2*row[0]+1,2*row[1]+1
  for s in range(K):
   u,v=m.readout[s][phase[j]];nn=u*b;dd=nn+v*a
   if not 0<nn<dd<1<<64:raise OverflowError('native probability word range')
   n[s,j]=nn;d[s,j]=dd
 return E,m,n,d,payload

def score_native(X,w,h,native,memory):
 t=perf_counter();E,m,n,d,payload=compile_arm(w,h,memory);K,C0=n.shape;N=8*len(X)
 if N>=1<<64:raise OverflowError('native count word contract')
 A=np.frombuffer(E.ch[0],dtype=np.int32);B=np.frombuffer(E.ch[1],dtype=np.int32);O=np.frombuffer(E.out,dtype=np.int32);tr=np.ascontiguousarray(m.transition,dtype=np.uint32);raw=np.frombuffer(X,dtype=np.uint8);cnt=np.zeros((K,C0,2),dtype=np.uint64);W=np.zeros(2,dtype=np.uint64)
 prep=perf_counter()-t;t=perf_counter()
 z=native(ptr(raw),len(X),ptr(A),ptr(B),ptr(O),len(A),E.ch[2][0],C0,ptr(tr),K,ptr(n),ptr(d),ptr(cnt),ptr(W))
 if z:raise RuntimeError(('native frozen replay',z))
 replay=perf_counter()-t;t=perf_counter()
 Z=defaultdict(lambda:[0,0]);W0=W1=0;M=1<<64
 for s,j in zip(*np.nonzero(cnt.sum(axis=2))):
  a,b=map(int,cnt[s,j]);nn,dd=int(n[s,j]),int(d[s,j]);Z[(nn,dd)][0]+=a;Z[(nn,dd)][1]+=b
  W0=(W0+a*(dd-nn)+b*nn)%M;W1=(W1+(a+b)*dd)%M
 assert sum(sum(x)for x in Z.values())==N and tuple(map(int,W))==(W0,W1)
 S=ScaledScorer(N,0);q=S.combine(tuple(row_score(S,tuple(c),(dd-nn,nn))for (nn,dd),c in Z.items()),len(w)+len(h));ss=perf_counter()-t
 return dict(route="native",checkpoint_bytes=len(w)+len(h),head_bytes=len(h),states=K,raw_loss_ticks=[q.lo,q.hi],tick_bits=S.b,raw_loss_bits_interval=[q.lo/S.Q,q.hi/S.Q],paid_loss_bits_interval=[q.lo/S.Q+8*q.byte,q.hi/S.Q+8*q.byte],bit_probabilities=N,distinct_probability_rows=len(Z),route_payload_bytes=payload,compiler=E.log,times=dict(compile_and_prepare=prep,causal_replay=replay,exact_score=ss,total=prep+replay+ss),witness=[W0,W1])

def score_arm(X,w,h,native,memory):
 t=perf_counter()
 try:return score_native(X,w,h,native,memory)
 except (Refuse,MemoryError,OverflowError) as why:
  # Exact general direct fallback; arbitrary Python integer probability words.
  try:E,m,_,_,_=compile_arm(w,h,memory)
  except (Refuse,MemoryError,OverflowError):E,_=load_model(w);m=unpack(h)
  E.reset();s=0;Z=defaultdict(lambda:[0,0]);N=8*len(X);prep=perf_counter()-t;t=perf_counter()
  for x in X:
   for p in range(8):
    _,n,d=E.prob_n_d();u,v=m.readout[s][p];nn=u*n;dd=nn+v*(d-n);b=(x>>(7-p))&1;Z[(nn,dd)][b]+=1;E.observe_bit(b)
   s=m.transition[x][s]
  replay=perf_counter()-t;t=perf_counter();S=ScaledScorer(N,0);q=S.combine(tuple(row_score(S,tuple(c),(dd-nn,nn))for (nn,dd),c in Z.items()),len(w)+len(h));ss=perf_counter()-t
  assert sum(sum(x)for x in Z.values())==N
  return dict(route='direct',reason=str(why),checkpoint_bytes=q.byte,head_bytes=len(h),states=m.K,raw_loss_ticks=[q.lo,q.hi],tick_bits=S.b,raw_loss_bits_interval=[q.lo/S.Q,q.hi/S.Q],paid_loss_bits_interval=[q.lo/S.Q+8*q.byte,q.hi/S.Q+8*q.byte],bit_probabilities=N,distinct_probability_rows=len(Z),times=dict(compile_and_prepare=prep,causal_replay=replay,exact_score=ss,total=prep+replay+ss))

def main(manifest,raw,meta,lib,out):
 D=json.loads(Path(manifest).read_text());M=json.loads(Path(meta).read_text());X=Path(raw).read_bytes();assert len(X)==D['heldout_bytes']==M['bytes'] and sha(X)==M['sha256'] and sha(X)!=D['fit_sha256']
 native=get_native(lib);B=Path(D['models'][0]['path']).read_bytes();R={};mem=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024//2
 for a in D['models']:
  w=Path(a['path']).read_bytes();assert sha(w)==a['sha256'] and len(w)==a['bytes']
  if a.get('residual'):
   assert w.startswith(B);b,h=B,w[len(B):]
  else:b,h=w,b''
  r=score_arm(X,b,h,native,mem-len(X));r['sha256']=a['sha256'];R[a['name']]=r
 ans=dict(scope='single frozen native CPU teacher-forced probability replay; no ledger/fit/adaptation, separate actual compile & exact score costs; not autoregressive generation',input_sha256=sha(X),input_bytes=len(X),arms=R,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(out,'x')as f:json.dump(ans,f,sort_keys=True)
 print(json.dumps(ans,sort_keys=True))
if __name__=='__main__':
 import sys;main(*sys.argv[1:])
