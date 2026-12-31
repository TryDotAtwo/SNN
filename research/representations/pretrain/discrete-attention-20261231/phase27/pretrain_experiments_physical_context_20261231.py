"""Exact CPU physical CGM1 predictor. Only frozen CP and supplied raw prefixes.
No native quality tuning; the physical backend is independent of statistical prediction."""
import ctypes as ct, json, pathlib, time, numpy as np, hashlib, struct, resource, sys, os
HERE=pathlib.Path(__file__).resolve().parent
P=ct.c_void_p
LIB=ct.CDLL(str(HERE/'libphysical.so'))
LIB.pm_error.argtypes=[];LIB.pm_error.restype=ct.c_char_p
LIB.pm_create.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_int,ct.c_size_t];LIB.pm_create.restype=P
LIB.pm_destroy.argtypes=[P];LIB.pm_destroy.restype=None
LIB.pm_eval.argtypes=[P,P,P,ct.c_size_t,P,P];LIB.pm_eval.restype=ct.c_int
LIB.pm_gen.argtypes=[P,P,P,ct.c_size_t,ct.c_uint64];LIB.pm_gen.restype=ct.c_int
LIB.pm_stats.argtypes=[P,P,ct.c_size_t];LIB.pm_stats.restype=ct.c_size_t
def err():return RuntimeError(LIB.pm_error().decode())
def sha(b):return hashlib.sha256(b).hexdigest()
def ptr(x):return P(x.ctypes.data)
def array(x):
 if isinstance(x,bytes):return np.frombuffer(x,dtype=np.uint8)
 return np.ascontiguousarray(x,dtype=np.uint8)
class Model:
 def __init__(self,cp,mode=1,cap=0):
  self.h=LIB.pm_create(cp,len(cp),mode,cap)
  if not self.h:raise err()
 def close(self):
  if getattr(self,'h',None):
   LIB.pm_destroy(self.h);self.h=None
 def __del__(self):self.close()
 def stats(self):
  n=LIB.pm_stats(self.h,None,0);z=ct.create_string_buffer(n);assert LIB.pm_stats(self.h,z,n)==n
  return json.loads(z.value)
 def eval(self,raw,positions,need_nums=True):
  a=array(raw);p=array(positions);assert len(a)==len(p)
  z=np.empty(len(a),np.uint64) if need_nums else None;c=np.zeros(256,np.uint64)
  if LIB.pm_eval(self.h,ptr(a),ptr(p),len(a),ptr(z) if z is not None else None,ptr(c)):raise err()
  return z,c
 def generate(self,positions,seed):
  p=array(positions);d=np.empty(len(p),np.uint8)
  if LIB.pm_gen(self.h,ptr(d),ptr(p),len(d),seed):raise err()
  return d
class NativeBase:
 mode=1;instances=[]
 def __init__(self,cp):
  st=time.perf_counter();self.model=Model(cp,self.mode);self.compilewall=time.perf_counter()-st;self.stats=self.model.stats()
  self.stats['create_wall_sec']=self.compilewall
  self.instances.append(self)
 def raw(self,doc,counts=None):
  p=np.ones(len(doc),np.uint8)
  if len(p):p[0]=0
  a,c=self.model.eval(doc,p)
  if counts is not None:
   for j,n in enumerate(c):
    if n:counts[j]+=int(n)
  return a.tolist()
def corp(name):
 if name=='CGM':
  p=pathlib.Path('/tmp/asta_shared.0gPz1x');cp=(p/'final.bin').read_bytes();raw=(p/'train.bin').read_bytes();pos=(np.arange(len(raw))%256).astype(np.uint8);return p,cp,raw,pos
 if name=='JCG':p=pathlib.Path('/tmp/asta_jointcg.b4c1uA')
 elif name=='MCG':p=pathlib.Path('/tmp/asta_affinecg.FmxDDh')
 else:raise ValueError(name)
 full=(p/'joint.bin').read_bytes();a,b=struct.unpack_from('<II',full,4);assert len(full)==12+a+b
 cp=full[12:12+a];raw=(p/'raw_train.bin').read_bytes();pos=np.frombuffer((p/'positions.bin').read_bytes(),np.uint8);assert len(raw)==len(pos)
 return p,cp,raw,pos
def native_bench(name,mode):
 p,cp,raw,pos=corp(name)
 t=time.perf_counter();m=Model(cp,mode);created=time.perf_counter()-t
 before=m.stats();t=time.perf_counter();z,c=m.eval(raw,pos);score=time.perf_counter()-t;after=m.stats()
 # Fixed independent RNG (constructed workload); use same declared reset pattern, no quality claim.
 t=time.perf_counter();generated=m.generate(pos,0x8c0c2ae7b637f451);gen=time.perf_counter()-t;final=m.stats()
 # Exact generated stream identity can be checked by hash; evaluator similarly true-byte uint64 and counts.
 print(json.dumps(dict(name=name,mode=mode,cp_bytes=len(cp),cp_sha=sha(cp),N=len(raw),raw_sha=sha(raw),create=created,score=score,gen=gen,
  num_sha=sha(z.astype('<u8',copy=False).tobytes()),counts=c.tolist(),generated_sha=sha(generated),before=before,after_score=after,final=final,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
def reference(name):
 p,cp,raw,pos=corp(name);sys.path.insert(0,str(p));import shared_decode as C
 start=time.perf_counter();r,g=C.parse(cp);a,meta=C.compile_ac(r,g);ct=time.perf_counter()-start;state=a['root']
 z=[];c=[0]*256;st=time.perf_counter()
 for i,y in enumerate(raw):
  if pos[i]==0:state=a['root'];q=a['bos']
  else:q=a['oq'][a['out'][state]]
  v=1
  for k,b in C.PATH[y]:
   u=int(q[k]);u=u if b else 256-u;v*=u;c[u]+=1
  z.append(v);state=int(a['go'][state,y])
 et=time.perf_counter()-st
 print(json.dumps(dict(name=name,reference=True,compile=ct,score=et,stats=meta,num_sha=sha(np.array(z,dtype='<u8').tobytes()),counts=c)),flush=True)
def integrated(name,mode):
 p,cp,raw,pos=corp(name);sys.path.insert(0,str(p));ROOT=pathlib.Path('.')
 if name=='JCG':
  import joint_native as J
  full=(p/'joint.bin').read_bytes();b,v=J.unpack(full);D=J.load_train(p);st=time.perf_counter();P=J.Offers(v,ROOT);G=[P.graph(d)[0]for d in D];graph=time.perf_counter()-st
  fn=lambda:J.score(D,b,G,None)
 elif name=='MCG':
  import native_affine as N
  J=N.J;full=(p/'joint.bin').read_bytes();b,v=N.unpack(full);D=J.load_train(p);st=time.perf_counter();P=N.Native(v,ROOT);G=[P.compile(d)[0]for d in D];graph=time.perf_counter()-st
  fn=lambda:N.score(D,b,G,None)
 else:raise ValueError(name)
 assert b==cp and sum(map(len,D))==len(raw)
 old=J.Base;res=[]
 # Same precompiled graph. Complete base compile and its useful score included for each arm.
 for label in ('python','native'):
  if label=='native':J.Base=NativeBase;NativeBase.mode=mode
  t=time.perf_counter();s,_,meta=fn();wall=time.perf_counter()-t
  # All rational factors retained exactly, canonical integer-count ledger hash.
  z=json.dumps([(str(x),y)for x,y in sorted(s.Z.items())] ,separators=(',',':')).encode()
  res.append(dict(label=label,total_score_wall=wall,N=s.N,S=s.S,factors_sha=sha(z),bits=s.bits(),stats=meta))
  if label=='native':
   for m in NativeBase.instances:m.model.close()
   NativeBase.instances.clear()
 J.Base=old
 assert res[0]['factors_sha']==res[1]['factors_sha'] and res[0]['S']==res[1]['S'] and res[0]['N']==res[1]['N']
 print(json.dumps(dict(name=name,mode=mode,full_cp_bytes=len(full),full_cp_sha=sha(full),graph_sec=graph,arms=res,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':
 op=sys.argv[1];name=sys.argv[2]
 if op=='native':native_bench(name,int(sys.argv[3]))
 elif op=='reference':reference(name)
 elif op=='integrated':integrated(name,int(sys.argv[3]))
 else:raise ValueError(op)
