"""Scalar relative-identity attention birth on frozen CTM1 context IDs.
Native proposal is heuristic; exact directed likelihood and paid bounds decide.
External finite byte length, all bits including first; no STOP claim.
"""
import numpy as np, ctypes as C,struct,hashlib,time,json
from pathlib import Path
from fractions import Fraction as F
from signed_hankel_native import uv
from pretrain_experiments_fused_signed_score_20261231 import LogTable
from dyadic_gate_optimizer import gate_wire
P=C.c_void_p;U=C.c_uint64;I=C.c_int;L=C.c_int64
DT=np.dtype([('ctx','<u4'),('n1','<u4'),('d','<u4')])
def library():
 A=C.CDLL(str(Path(__file__).with_name('context_attention_native.so')))
 A.propose.argtypes=[P,P,U,C.c_uint32,P,P,P,P];A.propose.restype=I
 A.make_ratios.argtypes=[P,P,U,C.c_uint32,P,P,P,P,C.POINTER(I)];A.make_ratios.restype=I
 A.derivative.argtypes=[P,P,U,I,C.c_uint,U,C.POINTER(I),C.POINTER(I),C.POINTER(U),C.POINTER(U),C.POINTER(U),C.POINTER(U)];A.derivative.restype=I
 A.score.argtypes=[P,P,U,C.c_uint,U,I,I,I,P,P,U,U,C.POINTER(L),C.POINTER(L)];A.score.restype=I
 A.refine_fixed.argtypes=[P,P,U,C.c_uint32,P,P,C.POINTER(I)];A.refine_fixed.restype=I
 A.optimistic_ratios.argtypes=[P,P,U,C.c_uint32,P,P,C.POINTER(I)];A.optimistic_ratios.restype=I
 return A
def load_events(path,raw,cp):
 with open(path,'rb')as f:h=f.read(48)
 if h[:4]!=b'CTE1':raise ValueError('CTE1')
 N,C0=struct.unpack('<QI',h[4:16])
 if h[16:]!=hashlib.sha256(Path(cp).read_bytes()).digest():raise ValueError('ledger CP')
 if Path(path).stat().st_size!=48+12*N or Path(raw).stat().st_size*8!=N:raise ValueError('frame')
 e=np.memmap(path,dtype=DT,mode='r',offset=48,shape=(N,))
 y=np.unpackbits(np.memmap(raw,dtype=np.uint8,mode='r'),bitorder='big');return e,y,C0
def propose(e,y,C0):
 A=library();N=len(y);q=np.empty(C0,dtype=np.int8);k=np.empty(C0,dtype=np.int8);qm=np.empty(C0,dtype=np.float64);km=np.empty(C0,dtype=np.float64)
 r=A.propose(e.ctypes.data,y.ctypes.data,N,C0,q.ctypes.data,k.ctypes.data,qm.ctypes.data,km.ctypes.data)
 if r:raise ArithmeticError(('proposal',r))
 return A,q,k,qm,km
def ratios(A,e,y,C0,q,k):
 N=len(y);a=np.empty(N,dtype=np.uint64);b=np.empty(N,dtype=np.uint64);m=I()
 r=A.make_ratios(e.ctypes.data,y.ctypes.data,N,C0,q.ctypes.data,k.ctypes.data,a.ctypes.data,b.ctypes.data,C.byref(m))
 if r:raise ArithmeticError(('ratios',r))
 return a,b,m.value
def prep(e,y,C0):
 A,q,k,qm,km=propose(e,y,C0);a,b,m=ratios(A,e,y,C0,q,k);return A,q,k,a,b,m
def packed(v):
 z=bytearray((len(v)+3)//4)
 for i,a in enumerate(v):
  a=int(a);z[i//4]|=(a+1)<<(2*(3-i%4))
 return bytes(z)
def bank(v):
 d=b'\0'+packed(v);J=np.flatnonzero(v);s=b'\1'+uv(len(J))+b''.join(uv(int(i))+bytes([int(v[i]>0)])for i in J)
 return min((d,s),key=lambda x:(len(x),x))
def prefix_wire(q,k):
 if len(q)!=len(k):raise ValueError('bank shape')
 x=bank(q);y=bank(k);z=b'ATB1'+uv(len(q))
 if np.array_equal(k,q):return z+b'\1'+x
 if np.array_equal(k,-q):return z+b'\2'+x
 return z+b'\0'+x+y
def gate_model(q,k,b,t):return b'' if not t else prefix_wire(q,k)+gate_wire(b,t)

def deriv(A,a,b,m,w,t):
 sig=I();r=I();lh=U();ll=U();uh=U();ul=U()
 v=A.derivative(a.ctypes.data,b.ctypes.data,len(a),m,w,t,C.byref(sig),C.byref(r),C.byref(lh),C.byref(ll),C.byref(uh),C.byref(ul))
 if v:return None
 lo=(lh.value<<64)+ll.value;hi=(uh.value<<64)+ul.value
 if lo>=1<<127:lo-=1<<128
 if hi>=1<<127:hi-=1<<128
 return sig.value,F(lo,1<<r.value),F(hi,1<<r.value),r.value

def table_for(h,r):
 T=LogTable(h,r,64);l=np.array([a for a,b in T.table],dtype=np.uint64);u=np.array([b for a,b in T.table],dtype=np.uint64);return T,l,u

def score(A,a,b,w,t,fee,T):
 if not t:return F(0),F(0)
 Lg,l,u=T;lo=L();hi=L()
 r=A.score(a.ctypes.data,b.ctypes.data,len(a),w,t,Lg.h,Lg.r,Lg.u,l.ctypes.data,u.ctypes.data,Lg.curve,8*fee,C.byref(lo),C.byref(hi))
 if r:raise ArithmeticError(('score',r))
 return F(lo.value,Lg.Q),F(hi.value,Lg.Q)

def optimize(A,a,b,m,fee0,seconds=None,max_table_bytes=None,max_extra_bytes=None):
 """Byte-group nested gate search, rigorous paid candidate acceptance and
 continuous tangent upper. Unresolved is explicit, no fake exact optimum.
 """
 start=time.perf_counter();end=float('inf')if seconds is None else start+seconds
 N=len(a);calls=0;rows=[];best=(0,0,F(0),F(0));upper=F(N*m)
 z=deriv(A,a,b,m,1,0);calls+=1
 if z is not None:
  sg,l,u,r=z
  upper=min(upper,F(3,2)*max(F(0),u))
  if u<=0:return best,dict(status='optimal OFF',global_upper=F(0),derivative_calls=calls,trials=rows,seconds=time.perf_counter()-start)
 # Physical byte group cap arises from possible raw gain.
 maxm=max(0,int(upper//8)-fee0)
 if max_extra_bytes is not None:maxm=min(maxm,max(0,max_extra_bytes-fee0))
 pre=0;done=True;unresolved_upper=F(0)
 for charge in range(2,maxm+1):
  w=max((w for w in range(1,63)if len(gate_wire(w,1))<=charge),default=0)
  if w<=pre:
   if pre==62:
    done=False;unresolved_upper=max(unresolved_upper,upper-8*(fee0+charge));break
   continue
  pre=w;S=1<<w;fee=fee0+len(gate_wire(w,1))
  if upper-8*fee<=best[2]:break
  if time.perf_counter()>=end:done=False;unresolved_upper=max(unresolved_upper,upper-8*fee);break
  lo=0;hi=S;mid=None;cache={}
  def D(t):
   nonlocal calls
   if t not in cache:cache[t]=deriv(A,a,b,m,w,t);calls+=1
   return cache[t]
  while hi-lo>1 and time.perf_counter()<end:
   t=(lo+hi)//2;v=D(t)
   if v is None or v[0]==2:mid=t;break
   if v[0]>0:lo=t
   elif v[0]<0:hi=t
   else:lo=hi=t;break
  J=sorted(set(t for t in (lo,hi,mid)if t is not None and 0<t<S))
  if not J:J=[1] # first actual positive gate if optimum may lie below grid
  # Initial curvature table resolution from actual code granularity/fee.
  h=0
  while 2*N>max(8,8*fee)*(1<<(2*h+2)):h+=1
  gross=max(128,N*(max(w,m)+4)+8*fee);r=max(0,((1<<61)//gross).bit_length()-1)
  V=None
  while h<=30 and time.perf_counter()<end and (max_table_bytes is None or 16*((1<<h)+1)<=max_table_bytes):
   T=table_for(h,r);V=[(t,*score(A,a,b,w,t,fee,T))for t in J]
   # Need determine robust incumbent and all in-width alternatives.
   k=max(V,key=lambda z:(z[1],-z[0]))
   if max(z[2]for z in V)<=0:break
   if k[1]>0 and (len(V)==1 or max(z[2]for z in V if z[0]!=k[0])<=k[1]):break
   h+=1
  if V is None:done=False;unresolved_upper=max(unresolved_upper,upper-8*fee);break
  for t,l,u in V:
   if l>best[2]:best=(w,t,l,u)
  val=max(z[2]for z in V);unresolved_upper=max(unresolved_upper,val)
  # If derivative sign ambiguous the discrete candidate list may not cover
  # the full width optimum. Bound whole continuous bracket using tangent.
  for t,l,u in V:
   g=D(t)
   if g is not None:
    _,gl,gu,_=g
    extra=max(F(0),gu*F(hi-t,S),-gl*F(t-lo,S))
    upper=min(upper,u+8*fee+F(3,2)*extra)
  if mid is not None or hi-lo>1:
   unresolved_upper=max(unresolved_upper,upper-8*fee)
  rows.append(dict(width=w,fee=fee,table_h=h,score_precision=r,bracket=[lo,hi],ambiguous_mid=mid,intervals=[(t,str(l),str(u))for t,l,u in V],continuous_upper=str(upper)))
 # Width 63 is the first unimplemented native gate, tied to actual byte fee.
 first_unsupported=len(gate_wire(63,1))
 if maxm>=first_unsupported and upper-8*(fee0+first_unsupported)>best[2]:
  done=False;unresolved_upper=max(unresolved_upper,upper-8*(fee0+first_unsupported))
 bound=max(best[2],unresolved_upper)
 return best,dict(status='optimal certified'if done and bound==best[2]else'bounded',global_upper=bound,derivative_calls=calls,trials=rows,seconds=time.perf_counter()-start)

def cap_proposal(q,k,qm,km,cap):
 """Actual sparse code priced support proposal from neutral magnitudes.
 Same-cost groups sorted; DP on byte budget and presence of both banks.
 Heuristic joint surrogate, not exact raw optimizer. Exact raw score follows.
 """
 if len(prefix_wire(q,k))+2<=cap:return q,k,dict(method='full bank')
 C0=len(q);max_entries=cap//2
 overhead=4+len(uv(C0))+1+2*(1+len(uv(max_entries)))+2
 B=cap-overhead
 z=np.zeros(C0,dtype=np.int8)
 if B<=0:return z,z.copy(),dict(method='no budget')
 G={}
 for side,(v,m)in enumerate(((q,qm),(k,km))):
  for i in np.flatnonzero(v):
   t=len(uv(int(i)))+1
   G.setdefault((side,t),[]).append((float(m[i]),int(i)))
 D={(0,0):(0.,())}
 groups=[]
 for (side,t),a in sorted(G.items()):
  a.sort(key=lambda x:(-x[0],x[1]));a=a[:B//t];A=[0.]
  for v,i in a:A.append(A[-1]+v)
  groups.append((side,t,a));E={}
  for (b,mask),(v,P0)in D.items():
   for i in range(min(len(a),(B-b)//t)+1):
    key=(b+i*t,mask|(1<<side if i else 0));u=v+A[i]
    if key not in E or u>E[key][0]:E[key]=(u,P0+(i,))
  D=E
 J=[(v,b,p)for (b,m),(v,p)in D.items()if m==3]
 if not J:return z,z.copy(),dict(method='no two-bank candidate')
 _,b,p=max(J,key=lambda x:(x[0],-x[1]));Q=z.copy();K=z.copy()
 for (side,t,a),j in zip(groups,p):
  for _,i in a[:j]:(K if side else Q)[i]=(k if side else q)[i]
 assert len(prefix_wire(Q,K))+2<=cap
 return Q,K,dict(method='sparse neutral score DP',query_nonzero=int(np.count_nonzero(Q)),key_nonzero=int(np.count_nonzero(K)),entry_bytes=b,conservative_overhead=overhead)

def fit_driver(ledger,raw,cp,metadata,cap,seconds,max_table_bytes):
 import resource
 start=time.perf_counter();meta=json.loads(Path(metadata).read_text());h=hashlib.sha256(Path(raw).read_bytes()).hexdigest()
 if h!=meta['fit_sha256'] or Path(raw).stat().st_size!=meta['fit_bytes']:raise ValueError('FIT source')
 E,Y,C0=load_events(ledger,raw,cp)
 A=library();N=len(Y);aa=np.empty(N,dtype=np.uint64);bb=np.empty(N,dtype=np.uint64);mt=I()
 v=A.optimistic_ratios(E.ctypes.data,Y.ctypes.data,N,C0,aa.ctypes.data,bb.ctypes.data,C.byref(mt))
 opt=None if v else deriv(A,aa,bb,mt.value,1,0);del aa,bb
 minfee=len(prefix_wire(np.zeros(C0,dtype=np.int8),np.zeros(C0,dtype=np.int8)))+2
 # All admitted sign kernels satisfy beta±1; optimistic per-row attention
 # upper gives a whole-class strict paid impossibility if slope bound loses.
 if opt is not None and F(3,2)*max(F(0),opt[2])<=8*minfee:
  return b'',dict(fit_sha256=h,base_sha256=hashlib.sha256(Path(cp).read_bytes()).hexdigest(),events=N,context_capacity=C0,cap=cap,head_bytes=0,paid_lower_bits='0',paid_upper_bits='0',selector=dict(status='whole class upper pruned',optimistic_slope_upper=str(opt[2]),min_fee=minfee),total_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 preflight=time.perf_counter()-start
 A,q,k,qm,km=propose(E,Y,C0);proposal_time=time.perf_counter()-start
 Q,K,shape=cap_proposal(q,k,qm,km,cap)
 # One support-constrained alternating surrogate solve, finite sign states.
 # No fit score acceptance until integer interval ranking below.
 it=0;seen=set();stop='stable'
 # Reserve one minimum physical-byte gate bracket (8 binary slope queries
 # plus candidate scoring/table work) at measured full-pass scale.
 reserve=11*max(preflight,proposal_time-preflight)
 while np.any(Q)and np.any(K)and time.perf_counter()-start<max(0,seconds-reserve):
  key=(Q.tobytes(),K.tobytes())
  if key in seen:stop='cycle';break
  seen.add(key);oldQ=Q.copy();oldK=K.copy();n=I();v=A.refine_fixed(E.ctypes.data,Y.ctypes.data,len(Y),C0,Q.ctypes.data,K.ctypes.data,C.byref(n));it+=1
  if v:raise ArithmeticError(('refine',v))
  if len(prefix_wire(Q,K))+2>cap:Q,K=oldQ,oldK;stop='wire capacity';break
  if not n.value:break
 else:stop='time or empty'
 shape.update(refinement_steps=it,refinement_stop=stop,measured_gate_reserve_seconds=reserve)
 fee=len(prefix_wire(Q,K))
 a,b,m=ratios(A,E,Y,C0,Q,K);prep_time=time.perf_counter()-start
 if fee+2>cap:
  best=(0,0,F(0),F(0));s=dict(status='OFF cap',global_upper=F(0))
 else:best,s=optimize(A,a,b,m,fee,seconds=max(0,seconds-prep_time),max_table_bytes=max_table_bytes,max_extra_bytes=cap)
 data=gate_model(Q,K,best[0],best[1]);assert len(data)<=cap
 return data,dict(fit_sha256=h,base_sha256=hashlib.sha256(Path(cp).read_bytes()).hexdigest(),events=len(Y),context_capacity=C0,cap=cap,preflight_seconds=preflight,optimistic_slope_upper=None if opt is None else str(opt[2]),proposal_seconds=proposal_time,prepare_seconds=prep_time,shape=shape,head_bytes=len(data),gate=(best[0],best[1]),paid_lower_bits=str(best[2]),paid_upper_bits=str(best[3]),selector=s,total_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def read_head(raw):
 if raw==b'':return None
 if raw[:4]!=b'ATB1':raise ValueError('magic')
 i=4
 def take(n):
  nonlocal i
  if i+n>len(raw):raise ValueError('truncated')
  z=raw[i:i+n];i+=n;return z
 def u():
  x=0;s=0
  while True:
   a=take(1)[0];x|=(a&127)<<s
   if a<128:return x
   s+=7
 n=u();tag=take(1)[0]
 def B():
  t=take(1)[0];v=np.zeros(n,dtype=np.int8)
  if t==0:
   q=take((n+3)//4)
   for j in range(n):
    a=(q[j//4]>>(2*(3-j%4)))&3
    if a>2:raise ValueError('ternary')
    v[j]=a-1
  elif t==1:
   last=-1
   for _ in range(u()):
    j=u();a=take(1)[0]
    if not last<j<n or a>1:raise ValueError('sparse')
    last=j;v[j]=1 if a else -1
  else:raise ValueError('bank')
  return v
 q=B()
 if tag==0:k=B()
 elif tag==1:k=q.copy()
 elif tag==2:k=-q
 else:raise ValueError('shared')
 b=u();t=int.from_bytes(take((b+7)//8),'big')
 if not 0<t<1<<b or i!=len(raw)or gate_model(q,k,b,t)!=raw:raise ValueError('noncanonical')
 return q,k,b,t

def evaluate_head(head,ledger,raw,cp,max_table_bytes,fee=False):
 start=time.perf_counter();z=read_head(Path(head).read_bytes())
 if z is None:return dict(raw_gain_interval_bits=['0','0'],seconds=time.perf_counter()-start,head_bytes=0)
 Q,K,b,t=z;E,Y,C0=load_events(ledger,raw,cp)
 if len(Q)!=C0:raise ValueError('context ABI')
 A=library();a,d,m=ratios(A,E,Y,C0,Q,K);N=len(Y)
 gross=max(128,N*(max(b,m)+4)+8*len(Path(head).read_bytes()));r=max(0,((1<<61)//gross).bit_length()-1)
 h=0
 # Target total interval curvature ≤ one actual code-byte quantum,
 # enough for full-cost comparison; refine only if decision remains unresolved.
 while 2*N>8*(1<<(2*h+2)):h+=1
 if 16*((1<<h)+1)>max_table_bytes:raise ValueError('table capacity')
 T=table_for(h,r);L,U=score(A,a,d,b,t,len(Path(head).read_bytes())if fee else 0,T)
 return dict(raw_gain_interval_bits=[str(L),str(U)],seconds=time.perf_counter()-start,head_bytes=len(Path(head).read_bytes()),events=N,table_h=h,score_precision=r)

class AttentionHead:
 """Causal decoder; frozen base emits (context_id, p(bit=1)).
 Update only after the actual observed/generated bit. No free history tape.
 """
 def __init__(self,raw):
  self.model=read_head(raw);self.C=[0,0];self.W=[0,0]
 def predict(self,ctx,p1):
  p1=F(p1)
  if not 0<p1<1:raise ValueError('base')
  n=sum(self.C)
  if self.model is None or not n:return 1-p1,p1
  Q,K,b,t=self.model
  if not 0<=ctx<len(Q):raise ValueError('context')
  q=int(Q[ctx]);D=2*n+q*sum(self.W);a=F(2*self.C[1]+q*self.W[1],D);lam=F(t,1<<b)
  p=(1-lam)*p1+lam*a
  return 1-p,p
 def update(self,ctx,y):
  if y not in (0,1):raise ValueError('bit')
  if self.model is None:return
  self.C[y]+=1
  if self.model is not None:
   Q,K,b,t=self.model
   if not 0<=ctx<len(K):raise ValueError('context')
   self.W[y]+=int(K[ctx])
 def named_bits(self,H):
  # exact finite-horizon physical lane requirements, clock derived from C.
  b=max(1,int(H).bit_length())
  return 2*b+2*(b+1)
