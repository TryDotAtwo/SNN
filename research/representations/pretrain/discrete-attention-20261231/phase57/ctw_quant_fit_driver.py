"""Authorized-panel CTQ1 fit/portable replay driver. No network, no
unapproved file discovery. Caller supplies exact raw path, digest,
length, and output prefix after prereg."""
from ctw_quant_joint import *
from ctw_quant_ac import QCompiled
from ctw_core import resource_plan,suffix_build
from ctw_fit_driver import write_arena,bag
from pathlib import Path
from time import perf_counter
import hashlib,json,resource,struct,argparse,gc

def digest(x):return hashlib.sha256(x).hexdigest()
def fee_bound(N,price=8):
 if price<=0:raise ValueError("positive price")
 r=F(2*N,1)/F(price);T=r.numerator//r.denominator+2
 return max(1,((T-1).bit_length()+6)//7)
def full_quant_fit(raw_path,expected_sha,expected_bytes,out_prefix,*,save_arena=False,workspace_bytes=None):
 start=perf_counter();raw=Path(raw_path).read_bytes();N=8*len(raw)
 if len(raw)!=expected_bytes or digest(raw)!=expected_sha:raise ValueError("authorized FIT digest/length")
 available=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 cap=available if workspace_bytes is None else min(available,workspace_bytes)
 P=resource_plan((raw,),cap)
 if P["builder"]!="suffix"or P["depth"]!=max(0,N-1):raise Refuse("full prereg FIT unbounded context payload not admitted")
 t=perf_counter();A=suffix_build((raw,),None,workspace_bytes=cap);build_s=perf_counter()-t
 t=perf_counter();w,q,S,L=fit_joint(A,8);fit_s=perf_counter()-t;M=QModel(w)
 # No training-data pointers in the CP. Actual row width and ABI checked
 # before ledger materialization; future huge models can use exact QModel
 # without this specifically u32 exchange format.
 Q=list(M.roots);mx=0;mr=0
 while Q:
  z=Q.pop()
  for p in (z.counts,z.term):
   if p is not None:mx=max(mx,sum(p));mr=max(mr,len(row_wire(p)[1]))
  Q.extend(v for b,k,n,v in z.children)
 bound=fee_bound(N);assert mr<=bound
 if mx>=1<<32 or 2*len(M.ids)>=1<<32:raise Refuse("CTE1 u32 exchange format; exact QModel still valid")
 cp=out_prefix+".bin";events=out_prefix+".events";cache=out_prefix+".arena";result=out_prefix+".json"
 with open(cp,"xb")as f:f.write(w)
 t=perf_counter();C=dict(A.log);cache_bytes=write_arena(A,cache,P["depth"])if save_arena else 0;cache_s=perf_counter()-t
 del A;gc.collect()
 t=perf_counter()
 try:E=QCompiled(M,cap);route=dict(selected="AC",compiler=E.log)
 except Refuse:E=M;route=dict(selected="direct",reason="AC named payload cap")
 E.reset();compile_s=perf_counter()-t
 t=perf_counter();counts=defaultdict(lambda:[0,0]);H=b"CTE1"+struct.pack("<QI",N,2*len(M.ids))+bytes.fromhex(digest(w));h=hashlib.sha256()
 with open(events,"xb")as f:
  f.write(H);h.update(H);buf=bytearray();limit=8192*12
  for b in bits(raw):
   j,p=E.context();counts[p][b]+=1;buf+=struct.pack("<III",j,p[1],sum(p));E.observe_bit(b)
   if len(buf)>=limit:f.write(buf);h.update(buf);buf.clear()
  if buf:f.write(buf);h.update(buf)
 sc=S.combine(tuple(row_score(S,tuple(c),p)for p,c in counts.items()))
 assert bag(sc)==bag(q)
 replay_s=perf_counter()-t
 R=dict(scope="authorized full FIT only; frozen CTQ1 arbitrary proper rows, exact paid scalar-price DP and causal replay; no heldout",fit_bytes=len(raw),fit_sha256=expected_sha,raw_bits=N,bit_order="MSB first",checkpoint=cp,checkpoint_bytes=len(w),checkpoint_sha256=digest(w),contexts=2*len(M.ids),max_selected_depth=M.maxdepth,max_row_fee_bytes=mr,proved_row_fee_bound=bound,max_probability_denominator=mx,events=events,events_bytes=Path(events).stat().st_size,events_sha256=h.hexdigest(),events_header=48,events_record="little-endian <III> ctx,n1,den",raw_loss_bits_interval=[q.lo/S.Q,q.hi/S.Q],paid_loss_bits_interval=[q.lo/S.Q+8*len(w),q.hi/S.Q+8*len(w)],fit_ledger=L,route_compiler=route,exact_replay_factor_bag=True,distinct_probability_rows=len(counts),resource_plan=P,builder=C,workspace_bytes=cap,training_cache=cache if save_arena else None,training_cache_bytes=cache_bytes,times=dict(build=build_s,fit=fit_s,cache_write=cache_s,compile=compile_s,replay_ledger=replay_s,total=perf_counter()-start),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 assert R["events_bytes"]==48+12*N
 with open(result,"x")as f:json.dump(R,f,sort_keys=True)
 return R
def main():
 p=argparse.ArgumentParser();p.add_argument("--raw",required=True);p.add_argument("--sha",required=True);p.add_argument("--bytes",required=True,type=int);p.add_argument("--out",required=True);p.add_argument("--save-arena",action="store_true");p.add_argument("--workspace-bytes",type=int);a=p.parse_args()
 print(json.dumps(full_quant_fit(a.raw,a.sha,a.bytes,a.out,save_arena=a.save_arena,workspace_bytes=a.workspace_bytes)),flush=True)
if __name__=="__main__":main()

