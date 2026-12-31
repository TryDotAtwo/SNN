"""Pinned public 2022 TRAIN reproducibility check. Prints aggregate metrics only."""
import json,base64,hashlib,math,time,resource
from pretrain_record_objects_source import get,infer_sep
from pretrain_record_objects_base import BG
from pretrain_record_objects_codec import pack
from pretrain_record_objects_deploy import Model as Ref
from pretrain_record_objects_compiled import Model as Fast
D,meta=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');bg=BG.fit(D,infer_sep(D)[0]);bb=pack(bg);assert hashlib.sha256(bb).hexdigest()=='12a7872f09d88ab9637b0a79f22729b85e2f1dbdecdc6ae3480afd6fc8128d1b'
wa,wb=[base64.b64decode(w) for w in ["Uk8xDAIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAQcCogcDAQcDHgcEAgcEFAkDAQAD4gkEADt0CgEBCgENCgIBCgIOCgQBCQSA","Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q=="]]
cases=[(wa,False),(wb,False),(wb,True)];tests=[]
for w,rm in cases:
 ref=Ref(bb,w,rm);v=Fast(bb,w,rm);diff=0.;ll=0.;greedy=0;nt=0
 for d in [D[0],D[0][:143],b' ,z\n ,z,,\r\nunknown,"a,b",censored',b'\n',b'']:
  ref.reset();v.reset()
  for x in d:
   p=ref.probabilities();a=v.probabilities();diff=max(diff,max(abs(t-u) for t,u in zip(p,a)));greedy+=ref.greedy()!=v.greedy();ll=max(ll,abs(ref.observe(x)-v.observe(x)));nt+=1
 assert diff<1e-11 and ll<1e-10 and greedy==0,(diff,ll,greedy)
 tests.append([len(w),rm,nt,diff,ll,greedy])
def run(cls,w):
 o=cls(bb,w);L=[];beg=time.perf_counter();m=up=0
 for d in D:
  L.append(o.logp(d))
  if isinstance(o.mem,Memory):
   n=sum(len(b) for a in o.mem.idx.values() for b in a.values())+sum(len(c) for c in o.mem.simple.values())
   # all lookups built by direct all-projection specification, including untaken readers
   up+=sum(2*len(r.split(bytes([bg.sep])))**2 for r in d.split(b'\n')[:-1])
  else:n=o.mem.ncells;up+=o.mem.updates
  m=max(m,n)
 return L,time.perf_counter()-beg,m,up
from pretrain_record_objects_memory import Memory
res=[]
for w in (wa,wb):
 r,t0,m0,u0=run(Ref,w);s,t1,m1,u1=run(Fast,w);err=max(abs(a-b) for a,b in zip(r,s));assert err<1e-8,err
 res.append(dict(head_bytes=len(w),bytes=sum(map(len,D)),docs=len(D),max_perdoc_log_law_delta=err,ref_cpu_wall=t0,compiler_cpu_wall=t1,ref_peak_cells=m0,compiled_peak_cells=m1,ref_address_field_writes=u0,compiled_address_field_writes=u1))
print(json.dumps({'checks':tests,'paired_chronological':res,'process_peak_kib_including_fit_and_both_runtimes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
