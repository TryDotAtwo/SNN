"""Residualizing the attention provider after raw-copy gate's exact FIT negative.
Same frozen base, source, cap and heldout protocol; changed mechanism not tuning.
"""
from context_attention_raw import *
def lib_res():
 A=library()
 A.residual_propose.argtypes=[P,P,U,C.c_uint32,C.c_uint,P,P,P,P];A.residual_propose.restype=I
 A.residual_refine.argtypes=[P,P,U,C.c_uint32,C.c_uint,P,P,C.POINTER(I)];A.residual_refine.restype=I
 A.residual_ratios.argtypes=[P,P,U,C.c_uint32,C.c_uint,P,P,P,P,C.POINTER(I)];A.residual_ratios.restype=I
 return A
def res_precision(E,N):
 # 2*max denominator of ratio ≤2*(3N)*max base denominator*2^p.
 den=6*N*max(int(np.max(E['d'])),2*N+2)
 q=((1<<64)-1)//den
 if q<1:raise ArithmeticError('word capacity')
 return q.bit_length()-1
def res_wire(q,k,p,b,t):
 return b'' if not t else b'ATC1'+uv(p)+gate_model(q,k,b,t)[4:]
def read_res(raw):
 if not raw:return None
 if raw[:4]!=b'ATC1':raise ValueError('magic')
 i=4;p=s=0
 while True:
  a=raw[i];i+=1;p|=(a&127)<<s
  if a<128:break
  s+=7
 if p>=63:raise ValueError('native precision')
 q,k,b,t=read_head(b'ATB1'+raw[i:]);assert res_wire(q,k,p,b,t)==raw
 return q,k,p,b,t
def prepare(A,E,Y,C0,p,Q,K):
 n=len(Y);a=np.empty(n,dtype=np.uint64);b=np.empty(n,dtype=np.uint64);m=I()
 r=A.residual_ratios(E.ctypes.data,Y.ctypes.data,n,C0,p,Q.ctypes.data,K.ctypes.data,a.ctypes.data,b.ctypes.data,C.byref(m))
 if r:raise ArithmeticError(('residual ratios',r))
 return a,b,m.value
def fit_res(ledger,raw,cp,metadata,cap,seconds,tablecap):
 import resource
 t0=time.perf_counter();meta=json.loads(Path(metadata).read_text());h=hashlib.sha256(Path(raw).read_bytes()).hexdigest()
 if h!=meta['fit_sha256']:raise ValueError('source')
 E,Y,C0=load_events(ledger,raw,cp);A=lib_res();p=res_precision(E,len(Y));Q=np.empty(C0,dtype=np.int8);K=Q.copy();qm=np.empty(C0,dtype=np.float64);km=qm.copy()
 r=A.residual_propose(E.ctypes.data,Y.ctypes.data,len(Y),C0,p,Q.ctypes.data,K.ctypes.data,qm.ctypes.data,km.ctypes.data)
 if r:raise ArithmeticError(('proposal',r))
 pt=time.perf_counter()-t0
 Q,K,shape=cap_proposal(Q,K,qm,km,cap-len(uv(p)));seen=set();it=0;stop='stable';reserve=11*pt
 while np.any(Q)and np.any(K)and time.perf_counter()-t0<max(0,seconds-reserve):
  key=(Q.tobytes(),K.tobytes())
  if key in seen:stop='cycle';break
  seen.add(key);q=Q.copy();k=K.copy();n=I();v=A.residual_refine(E.ctypes.data,Y.ctypes.data,len(Y),C0,p,Q.ctypes.data,K.ctypes.data,C.byref(n));it+=1
  if v:raise ArithmeticError(('refine',v))
  if len(prefix_wire(Q,K))+len(uv(p))+2>cap:Q,K=q,k;stop='wire capacity';break
  if not n.value:break
 else:stop='time or empty'
 fee=len(prefix_wire(Q,K))+len(uv(p));a,b,m=prepare(A,E,Y,C0,p,Q,K);prep=time.perf_counter()-t0
 if fee+2>cap:best=(0,0,F(0),F(0));s=dict(status='OFF cap',global_upper=F(0))
 else:best,s=optimize(A,a,b,m,fee,seconds=max(0,seconds-prep),max_table_bytes=tablecap,max_extra_bytes=cap)
 data=res_wire(Q,K,p,best[0],best[1]);assert len(data)<=cap and (not data or read_res(data))
 return data,dict(fit_sha256=h,base_sha256=hashlib.sha256(Path(cp).read_bytes()).hexdigest(),events=len(Y),context_capacity=C0,cap=cap,activation_fraction_bits=p,head_bytes=len(data),gate=(best[0],best[1]),shape=shape,refinement_steps=it,refinement_stop=stop,proposal_seconds=pt,prepare_seconds=prep,paid_lower_bits=str(best[2]),paid_upper_bits=str(best[3]),selector=s,total_seconds=time.perf_counter()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

class ResidualAttentionHead:
 def __init__(self,raw):
  self.model=read_res(raw);self.n=0;self.R=0;self.T=0;self.W=0
 def predict(self,ctx,p1):
  p1=F(p1)
  if not 0<p1<1:raise ValueError('base')
  if self.model is None or not self.n:return 1-p1,p1
  Q,K,p,b,t=self.model
  if not 0<=ctx<len(Q):raise ValueError('context')
  q=int(Q[ctx]);g=F(2*self.R+q*self.T,(1<<p)*(2*self.n+q*self.W))
  v=p1+F(t,1<<b)*p1*(1-p1)*g
  return 1-v,v
 def update(self,ctx,y,p1):
  if self.model is None:return
  Q,K,p,b,t=self.model
  if not 0<=ctx<len(K)or y not in (0,1):raise ValueError('context')
  v=round((F(y)-F(p1))*(1<<p));k=int(K[ctx])
  self.R+=v;self.T+=k*v;self.W+=k;self.n+=1
 def named_bits(self,H):
  p=self.model[2]if self.model else 0;b=max(1,int(H).bit_length())
  # n, W, R, T; residuals need p extra fractional bits.
  return b+(b+1)+2*(b+p+1)

def evaluate_res(head,ledger,raw,cp,max_table_bytes):
 t0=time.perf_counter();z=read_res(Path(head).read_bytes())
 if z is None:return dict(raw_gain_interval_bits=['0','0'],seconds=time.perf_counter()-t0,head_bytes=0)
 Q,K,p,b,t=z;E,Y,C0=load_events(ledger,raw,cp)
 if len(Q)!=C0:raise ValueError('context ABI')
 A=lib_res();a,d,m=prepare(A,E,Y,C0,p,Q,K);N=len(Y)
 gross=max(128,N*(max(b,m)+4));r=max(0,((1<<61)//gross).bit_length()-1);h=0
 while 2*N>8*(1<<(2*h+2)):h+=1
 if 16*((1<<h)+1)>max_table_bytes:raise ValueError('table capacity')
 T=table_for(h,r);L,U=score(A,a,d,b,t,0,T)
 return dict(raw_gain_interval_bits=[str(L),str(U)],seconds=time.perf_counter()-t0,head_bytes=len(Path(head).read_bytes()),events=N,table_h=h,score_precision=r)
