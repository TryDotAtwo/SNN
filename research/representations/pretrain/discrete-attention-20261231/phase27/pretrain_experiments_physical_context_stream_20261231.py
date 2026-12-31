"""Full JCG/MCG autoregressive deployment using compact native base law.
Same frozen provider source/weights; exact all-symbol fractions, no targets."""
import ctypes as ct,math,sys,time,json,resource,hashlib
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from physical_context import P,ptr,corp,sha
L=ct.CDLL(str(Path(__file__).resolve().parent/'libphysical_stream.so'))
L.pm_error.restype=ct.c_char_p
L.pm_create.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_int,ct.c_size_t];L.pm_create.restype=P
L.pm_destroy.argtypes=[P];L.pm_destroy.restype=None
L.pm_stats.argtypes=[P,P,ct.c_size_t];L.pm_stats.restype=ct.c_size_t
L.ps_root.argtypes=[P];L.ps_root.restype=ct.c_uint32
L.ps_next.argtypes=[P,ct.c_uint32,ct.c_uint8,ct.POINTER(ct.c_uint32)];L.ps_next.restype=ct.c_int
L.ps_num.argtypes=[P,ct.c_uint32,ct.c_int,ct.c_uint8,ct.POINTER(ct.c_uint64)];L.ps_num.restype=ct.c_int
L.ps_vector.argtypes=[P,ct.c_uint32,ct.c_int,P];L.ps_vector.restype=ct.c_int
class StreamBase:
 def __init__(self,cp,mode=1,cap=0):
  self.h=L.pm_create(cp,len(cp),mode,cap)
  if not self.h:raise RuntimeError(L.pm_error())
  self.root=int(L.ps_root(self.h));self.state=self.root;self.first=True
 def close(self):
  if getattr(self,'h',None):L.pm_destroy(self.h);self.h=None
 def __del__(self):self.close()
 def reset(self):self.state=self.root;self.first=True
 def num(self,y):
  z=ct.c_uint64()
  if L.ps_num(self.h,self.state,self.first,y,ct.byref(z)):raise RuntimeError(L.pm_error())
  return z.value
 def vector(self):
  a=np.empty(256,np.uint64)
  if L.ps_vector(self.h,self.state,self.first,ptr(a)):raise RuntimeError(L.pm_error())
  return a.tolist()
 def observe(self,y):
  z=ct.c_uint32()
  if L.ps_next(self.h,self.state,y,ct.byref(z)):raise RuntimeError(L.pm_error())
  self.state=z.value;self.first=False
 def stats(self):
  n=L.pm_stats(self.h,None,0);q=ct.create_string_buffer(n);L.pm_stats(self.h,q,n);return json.loads(q.value)
def jclass(J,D,mode):
 class Native(D.Decoder):
  def __init__(self,cp,root):
   b,p=J.unpack(cp);self.B=StreamBase(b,mode);self.P=J.Offers(p,root) if p else None;self.reset()
  def reset(self):
   self.B.reset();self.raw=bytearray();self.bound=F(1);self.open=[];self.startcache=None
  def vector(self):
   a,T=self.starts();v=[a*F(n,1<<64)for n in self.B.vector()]
   for w,f,d,p,q in T:
    for y in range(256):
     z=f(p+bytes([y]))
     if z:v[y]+=w*z/q
   assert min(v)>0 and sum(v,F(0))==1;return v
  def observe(self,y):
   a,T=self.starts();bound=a*F(self.B.num(y),1<<64);new=[]
   for w,f,d,p,q in T:
    x=p+bytes([y]);z=f(x)
    if not z:continue
    v=w*z/q
    if x.endswith(d):bound+=v
    else:new.append((v,f,d,x,z))
   n=bound+sum((w for w,*_ in new),F(0));assert n>0
   self.bound=bound/n;self.open=[(w/n,*x)for w,*x in new];self.raw.append(y);self.B.observe(y);self.startcache=None;return n
 return Native
def mclass(N,D,mode):
 class Native(D.Decoder):
  def __init__(self,cp,root):
   b,p=N.unpack(cp);self.B=StreamBase(b,mode);self.P=N.Native(p,root) if p else None;self.reset()
  def reset(self):
   self.B.reset();self.raw=bytearray();self.boundary=F(1);self.open=[];self.cache=None
   if self.P:self.P.M.reset()
  def ordinary(self):
   a,d,_,_=self.P.local() if self.P else (F(1),{},0,0);return [a*F(x,1<<64)+d.get(y,F(0))for y,x in enumerate(self.B.vector())]
  def observe(self,y):
   a,T=self.starts();c,d,_,_=self.P.local(y) if self.P else(F(1),F(0),0,0)
   bound=a*(c*F(self.B.num(y),1<<64)+d);new=[]
   for w,f,d,x,q in T:
    x=x+bytes([y]);z=f(x)
    if not z:continue
    m=w*z/q
    if x.endswith(d):bound+=m
    else:new.append((m,f,d,x,z))
   z=bound+sum((w for w,*_ in new),F(0));assert z>0
   self.boundary=bound/z;self.open=[(w/z,*x)for w,*x in new];self.B.observe(y);self.raw.append(y);self.cache=None
   if self.P and self.P.M.TO:self.P.M.TO.observe(y)
   return z
 return Native
def numeric_factor_sha(v):
 h=hashlib.sha256()
 for x in v:
  for u in (x.numerator,x.denominator):
   t=u.to_bytes(max(1,(u.bit_length()+7)//8),'little');h.update(len(t).to_bytes(8,'little'));h.update(t)
 return h.digest()
def benchmark(name,mode):
 p,b,raw,pos=corp(name);sys.path.insert(0,str(p));ROOT=Path('.');cp=(p/'joint.bin').read_bytes();st=time.perf_counter();A=None
 if name=='JCG':
  import joint_native as J,joint_decode as D
  _,v=J.unpack(cp);P=J.Offers(v,ROOT)
  for d in J.load_train(p):
   g,s=P.graph(d)
   if g[1]:a,e,*_=g[1][0];prefix=d[:a];assert s['matching_edges']>0;break
  # Actual event-start prefix; generation length is independent of answer length.
  old=D.Decoder;new=jclass(J,D,mode)
 elif name=='MCG':
  import native_affine as N,affine_decode as D
  _,v=N.unpack(cp);P=N.Native(v,ROOT)
  for d in N.J.load_train(p):
   g,s=P.compile(d);a=[p for p,_,z in g[0] if z>0]
   if a:prefix=d[:a[0]];break
  old=D.Decoder;new=mclass(N,D,mode)
 else:raise ValueError(name)
 choose_time=time.perf_counter()-st
 # One complete maximum literal-context length block of unassisted greedy output.
 # Fixed benchmark length only; no gold boundary, content or candidate list.
 horizon=256;rows=[]
 for label,cls in [('previous_python',old),('native',new)]:
  t=time.perf_counter();M=cls(cp,ROOT);setup=time.perf_counter()-t;L=[];t=time.perf_counter()
  for y in prefix:L.append(M.observe(y))
  prefill=time.perf_counter()-t;t=time.perf_counter();out=[];V=[];Q=[];vt=ot=0.
  for i in range(horizon):
   a=time.perf_counter();v=M.vector();vt+=time.perf_counter()-a
   a=time.perf_counter();y=max(range(256),key=lambda y:v[y]);q=M.observe(y);ot+=time.perf_counter()-a
   assert v[y]==q;out.append(y);V.append(v);Q.append(q)
  generate=time.perf_counter()-t
  # Certification/report hashing outside modeled prediction time, but charged separately.
  t=time.perf_counter();H=hashlib.sha256()
  for v in V:H.update(numeric_factor_sha(v))
  qsha=numeric_factor_sha(L+Q).hex();vsha=H.hexdigest();verify=time.perf_counter()-t
  rows.append(dict(label=label,setup=setup,prefill=prefill,generate=generate,vector_sec=vt,select_observe_sec=ot,verify_sec=verify,prefix_prob_sha=qsha,
    vector_sha=vsha,output_sha=sha(bytes(out)),stats=M.B.stats() if label=='native' else None))
  if label=='native':M.B.close()
 assert all(rows[0][k]==rows[1][k]for k in ('prefix_prob_sha','vector_sha','output_sha'))
 print(json.dumps(dict(name=name,mode=mode,cp_sha=sha(cp),prefix_sha=sha(prefix),prefix_bytes=len(prefix),output_bytes=horizon,selection_sec=choose_time,arms=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':benchmark(sys.argv[1],int(sys.argv[2]))
