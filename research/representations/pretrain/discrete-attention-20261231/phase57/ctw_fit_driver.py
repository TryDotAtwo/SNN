"""Authorized full PG1184 FIT pipeline. No external fetch. Exact frozen
CTM1 static law+physical code and bit ledger, training-only cache
for same-FIT matched reinvestment (not part of deployed checkpoint)."""
from ctw_mdl import *
from ctw_checkpoint import *
from pathlib import Path
import hashlib,json,struct,resource,sys,os,time
def digest(x):return hashlib.sha256(x).hexdigest()
def bag(s):
 D=Counter();Q=[s]
 while Q:
  x=Q.pop()
  for n,e in x.terms:D[n]+=e
  Q.extend(x.children)
 return {n:e for n,e in D.items()if e}
def write_arena(A,path,D):
 # Training intermediate, exact compact columns, tape derivative of
 # only authorized FIT. Never required by CTM1 decoder.
 if sys.byteorder!="little":raise ValueError("arena little endian")
 with open(path,"xb")as f:
  f.write(b"CTT1"+struct.pack("<QQQ",len(A.depth),D,len(A.tape)))
  for x in(A.depth,A.pos,A.ch0,A.ch1,A.t0,A.t1,A.c0,A.c1):x.tofile(f)
  f.write(memoryview(A.tape))
 return os.path.getsize(path)
def read_arena(path):
 import numpy as np
 if sys.byteorder!="little":raise ValueError("arena little endian")
 with open(path,"rb")as f:
  if f.read(4)!=b"CTT1":raise ValueError("cache magic")
  n,D,m=struct.unpack("<QQQ",f.read(24));A=Arena()
  for k in("depth","pos","ch0","ch1","t0","t1","c0","c1"):
   x=getattr(A,k);del x[:];x.fromfile(f,n)
  A.tape=np.frombuffer(f.read(m),dtype=np.uint8).copy()
  if len(A.tape)!=m or f.read(1):raise ValueError("cache framing")
 return A,D
def full_fit(raw_path,out_prefix,expected,workspace_bytes=None):
 start=perf_counter();raw=Path(raw_path).read_bytes()
 if digest(raw)!=expected:raise ValueError("authorized FIT hash")
 if workspace_bytes is None:
  z=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"));workspace_bytes=z//2
 P=resource_plan((raw,),workspace_bytes)
 # Root authorized full unbounded forecast, if not admitted explicit
 # refusal before allocated data; do not silently change shared corpus.
 if P["depth"]!=max(0,8*len(raw)-1)or P["builder"]!="suffix":raise Refuse("full shared FIT unbounded payload refused")
 t=perf_counter();A=suffix_build((raw,),None,workspace_bytes=workspace_bytes);build_s=perf_counter()-t
 t=perf_counter();w,s,L,S=fit_arena(A);fit_s=perf_counter()-t;M=Model(w);cp=out_prefix+".bin";events=out_prefix+".events";cache=out_prefix+".arena";result=out_prefix+".json"
 with open(cp,"xb")as f:f.write(w)
 # Single necessary independent replay and exact target ledger.
 # Each bit record (contextID, P(1) numerator, denominator), all u32 LE.
 # Raw y is original FIT bits, phase known index mod8. Header includes
 # SHA of actual frozen CP; consumer checks no teacher context leakage.
 t=perf_counter();C=defaultdict(lambda:[0,0]);N=8*len(raw)
 with open(events,"xb")as f:
  f.write(b"CTE1"+struct.pack("<QI",N,2*len(M.ids))+bytes.fromhex(digest(w)))
  B=bytearray();limit=struct.calcsize("<III")*8192 # IO staging only
  for b in bits(raw):
   j,c=M.context();C[c][b]+=1
   B+=struct.pack("<III",j,2*c[1]+1,2*(sum(c)+1));M.observe_bit(b)
   if len(B)>=limit:f.write(B);B.clear()
  if B:f.write(B)
 Q=Scorer(N);q=Q.combine(tuple(Q.local(tuple(v),k)for k,v in C.items()))
 if bag(q)!=bag(s):raise AssertionError("exact fitted/raw replay law")
 replay_s=perf_counter()-t;t=perf_counter();cache_bytes=write_arena(A,cache,P["depth"]);cache_s=perf_counter()-t
 R=dict(scope="authorized FIT only, continuous doc external length, frozen static CTM1, no heldout",fit_bytes=len(raw),fit_sha256=digest(raw),raw_bits=N,checkpoint=cp,checkpoint_bytes=len(w),checkpoint_sha256=digest(w),events=events,events_bytes=os.path.getsize(events),events_header=48,events_record="little-endian u32 ctx,n1,den",contexts=2*len(M.ids),max_selected_depth=M.maxdepth,training_cache=cache,training_cache_bytes=cache_bytes,resource_plan=P,workspace_bytes=workspace_bytes,builder=dict(A.log),fit_ledger=dict(L),exact_replay_factor_bag=True,distinct_probability_rows=len(C),raw_loss_bits_interval=[s.lo/S.Q,s.hi/S.Q],paid_loss_bits_interval=[s.lo/S.Q+8*len(w),s.hi/S.Q+8*len(w)],times=dict(build=build_s,fit=fit_s,replay_ledger=replay_s,cache_write=cache_s,total=perf_counter()-start),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(result,"x")as f:json.dump(R,f,sort_keys=True)
 return R

def reduced_fit(raw_path,old_prefix,out_prefix,expected):
 start=perf_counter();raw=Path(raw_path).read_bytes()
 if digest(raw)!=expected:raise ValueError("authorized FIT hash")
 old=json.loads(Path(old_prefix+".json").read_text())
 if old["fit_sha256"]!=expected or old["fit_bytes"]!=len(raw)or digest(Path(old_prefix+".bin").read_bytes())!=old["checkpoint_sha256"]:raise ValueError("old freeze")
 cap=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 if old["training_cache_bytes"]>cap:raise Refuse("saved arena payload cap")
 t=perf_counter();A,D=read_arena(old_prefix+".arena");load_s=perf_counter()-t
 t=perf_counter();w,s,L,S=fit_arena(A,reduced=True);fit_s=perf_counter()-t
 # Reduced odds code includes exact same laws at no higher byte price;
 # hence its exact global paid optimum cannot be worse. No hidden raw
 # replay of old baseline merely to decide this dominance.
 M=Model(w);cp=out_prefix+".bin";events=out_prefix+".events";result=out_prefix+".json"
 from ctw_ac import decide
 N=8*len(raw);consumer,route=decide(M,N,max(0,cap-old["training_cache_bytes"]))
 with open(cp,"xb")as f:f.write(w)
 t=perf_counter();C=defaultdict(lambda:[0,0])
 with open(events,"xb")as f:
  f.write(b"CTE1"+struct.pack("<QI",N,2*len(M.ids))+bytes.fromhex(digest(w)));B=bytearray();limit=struct.calcsize("<III")*8192
  for b in bits(raw):
   j,c=consumer.context();C[c][b]+=1;B+=struct.pack("<III",j,2*c[1]+1,2*(sum(c)+1));consumer.observe_bit(b)
   if len(B)>=limit:f.write(B);B.clear()
  if B:f.write(B)
 Q=Scorer(N);q=Q.combine(tuple(Q.local(tuple(v),k)for k,v in C.items()))
 if bag(q)!=bag(s):raise AssertionError("exact frozen reduced replay")
 replay_s=perf_counter()-t;B0=old["fit_ledger"];q0=1<<B0["tick_bits"]
 lo=F(B0["loss_lower_ticks"],q0)+8*old["checkpoint_bytes"]-F(s.hi,S.Q)-8*len(w)
 hi=F(B0["loss_upper_ticks"],q0)+8*old["checkpoint_bytes"]-F(s.lo,S.Q)-8*len(w)
 gain=[max(0.,float(lo)),float(hi)]
 if hi<0:raise AssertionError("reduced code dominance")
 R=dict(scope="authorized original FIT only; actual odds-minimal CTP1 static freeze, same arena no raw rebuild; no heldout",fit_bytes=len(raw),fit_sha256=digest(raw),raw_bits=N,checkpoint=cp,checkpoint_bytes=len(w),checkpoint_sha256=digest(w),events=events,events_bytes=os.path.getsize(events),events_header=48,events_record="little-endian u32 ctx,n1,den",contexts=2*len(M.ids),max_selected_depth=M.maxdepth,training_cache=old_prefix+".arena",training_cache_bytes=old["training_cache_bytes"],resource_cap=cap,fit_ledger=L,route_compiler=route,exact_replay_factor_bag=True,distinct_probability_rows=len(C),raw_loss_bits_interval=[s.lo/S.Q,s.hi/S.Q],paid_loss_bits_interval=[s.lo/S.Q+8*len(w),s.hi/S.Q+8*len(w)],paid_gain_over_truecount_CT_M1_interval=gain,times=dict(cache_load=load_s,fit=fit_s,replay_ledger=replay_s,total=perf_counter()-start,old_sunk=old["times"]["total"]),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(result,"x")as f:json.dump(R,f,sort_keys=True)
 return R
