"""Metadata-only source-size and source-only measured CTQ resource
preflight. Manufacture inputs in memory; never fetch or read a corpus."""
from ctw_quant_joint import *
from ctw_quant_ac import QCompiled
from ctw_core import resource_plan,suffix_build
from random import Random
from pathlib import Path
from time import perf_counter
import hashlib,json,resource
from ctw_fit_driver import bag
def preflight(maxbytes,probe_bytes):
 cap=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 plan=resource_plan((bytes(maxbytes),),cap);r=Random(20261231)
 u=r.randbytes(probe_bytes);core=r.randbytes(max(1,probe_bytes//16));v=(core*16)[:probe_bytes]
 # A uniform pseudo-random regime and an exactly repeated raw block
 # regime. They are deterministic manufactured cost probes, not data.
 out=[]
 for name,x in (("random",u),("repeat",v)):
  t=perf_counter();A=suffix_build((x,),None,workspace_bytes=cap);build=perf_counter()-t
  t=perf_counter();w,q,S,L=fit_joint(A,8);fit=perf_counter()-t
  t=perf_counter();M=QModel(w);C=QCompiled(M,cap);prep=perf_counter()-t;counts=defaultdict(lambda:[0,0]);f=bytearray();H=hashlib.sha256()
  t=perf_counter()
  import struct
  for b in bits(x):
   j,p=C.context();counts[p][b]+=1;f+=struct.pack("<III",j,p[1],sum(p));C.observe_bit(b)
   if len(f)>=8192*12:H.update(f);f.clear()
  if f:H.update(f)
  s=S.combine(tuple(row_score(S,tuple(c),p)for p,c in counts.items()))
  assert bag(q)==bag(s)
  replay=perf_counter()-t
  z=dict(name=name,bytes=len(x),nodes=len(A.depth),plan=dict(A.log),checkpoint_bytes=len(w),fit_ledger=L,route=C.log,exact_replay_factors=True,times=dict(build=build,fit=fit,compile=prep,replay_hash_staging=replay,total=build+fit+prep+replay),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  out.append(z);print(json.dumps(z),flush=True);del A,M,C,q,S
 raw_bits=8*maxbytes;T=(2*raw_bits//8)+2;row_width=max(1,((T-1).bit_length()+6)//7)
 scale=maxbytes/probe_bytes
 return dict(scope="source-only manufactured cost probes; no raw PG76, no wall-time theorem",source_max_bytes=maxbytes,source_max_bits=raw_bits,payload_cap=cap,full_plan=plan,global_row_fee_bound=row_width,dyadic_denominator_bound=1<<(7*row_width),probes=out,linear_probe_time_range=[min(z["times"]["total"]for z in out)*scale,max(z["times"]["total"]for z in out)*scale])
if __name__=="__main__":print(json.dumps(preflight(311230,65536)),flush=True)

