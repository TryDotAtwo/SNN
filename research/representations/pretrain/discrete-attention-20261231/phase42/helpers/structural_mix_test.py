"""Actual frozen 1/2/8 PDA source-only controls. Manufactured bytes only."""
from structural_mix_runtime import *
from bayes_structure_share import library_pack
from predictive_dfa_deploy import Decoder
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import json,sys
def ref(c,i):
 d=Decoder.__new__(Decoder);d.ac=c["ac"];d.K=c["K"];d.e=c["e"][i];d.f=c["f"][i];d.stats=c["base_stats"];d.reset();return d
def rlaw(ds,w):
 v=[d.exact()for d in ds];return tuple(sum(F(z)*F(x[y],n)for z,(x,n)in zip(w,v))/sum(w)for y in range(256))
def rcommit(ds,w,y):
 p=[d.exact()for d in ds];x=projective([F(z)*F(v[y],n)for z,(v,n)in zip(w,p)])
 for d in ds:d.observe(y)
 return x
def norm(v,d):return tuple(F(x,d)for x in v)
def run(base,modules):
 # Deterministic alphabet coverage and repeat, not a natural corpus. Previous
 # exact distinguishability witnesses included solely as semantic controls.
 raw=bytes(range(256))+bytes(reversed(range(256)))+bytes.fromhex("5f5f0072007200")
 N=len(raw);H=N
 t=perf_counter();c=compile_shared(base,modules,H);prep=perf_counter()-t
 cap=256*(len(c["ac"]["oq"])+1) # one static rank payload per possible output class
 kw=dict(prepared=c,base_cache_bytes=cap)
 shared=Shared(base,modules,H,layout=((0,1,2),),**kw)
 auto=Shared(base,modules,H,**kw)
 direct=Shared(base,modules,H,layout=((0,),(1,),(2,)),**kw)
 bounded=Shared(base,modules,H,layout=((0,1,2),),mode="bounded",mantissa_bits=64,max_working_bits=128,**kw)
 arms=[shared,direct,bounded];times=[0.]*3;ds=[ref(c,i)for i in range(3)];w=prior_code(modules);prior=w
 checks=Counter();acc=F(1)
 for t,y in enumerate(raw):
  out=[];p=[]
  for i,m in enumerate(arms):
   st=perf_counter();out.append(m.greedy()[0]);p.append(m.prob(y)if m.mode=="exact"else m.prob_box(y));m.observe(y);times[i]+=perf_counter()-st
  assert len(set(out))==1 and p[0]==p[1] and p[2].contains(p[0]);checks["greedy_scalar"]+=1
  acc*=p[0]
  # Exact independent source decoder and full vector verification at
  # structural alphabet boundaries and short prior distinguishability words.
  w=rcommit(ds,w,y)
  assert shared.W==direct.W==w;checks["independent_weight"]+=1
  if t+1 in(256,512,N):
   x=rlaw(ds,w)
   for m in arms:
    v,d=m.law();assert norm(v,d)==x;checks["full_vectors"]+=1
    p0,z=m.evidence();assert z==acc
    if m.mode=="bounded":assert m.exact_weights()==w
    checks["hist_evidence"]+=1
 # Fixed lowbits synthetic resource control, balanced prior only to exercise
 # ambiguous numerical ranking, not architecture prior/model quality.
 a=Shared(base,modules,H,prior=[1,1,1],layout=((0,1,2),),**kw)
 b=Shared(base,modules,H,prior=[1,1,1],layout=((0,1,2),),mode="bounded",mantissa_bits=8,max_working_bits=8,query_cache_cells=0,**kw)
 # 8 bit mantissa: exact histogram fallback if contrast unresolved; no
 # persistent exact weight duplicate. Short manufactured symbol cycle.
 for y in bytes.fromhex("5f5f0072007200")*4:
  z=a.greedy()[0];r,m=b.greedy();assert z==r
  # Deliberately broaden the valid posterior enclosure to ensure the hard
  # fallback consumer is tested whenever heads disagree. No law change.
  if not checks["forced_fallback"]:
   V=b.cand_vectors()
   A=Arithmetic(8);wide=tuple(Box(A.exact(F(w,a.W[0])/(1<<32)).lo,A.exact(F(w,a.W[0])*(1<<32)).hi)for w in a.W)
   if b.certify(V,wide,A)is None:
    prev=b.box;b.box=wide;b.max_exact_bits=0
    try:b.greedy()
    except MemoryError:checks["explicit_refusal"]+=1
    else:raise AssertionError("unresolved cap")
    b.max_exact_bits=None;v,kind=b.greedy();assert v==z and kind=="hist_exact"
    checks["forced_fallback"]+=1;b.box=prev
  a.observe(y);b.observe(y);checks["low_width"]+=1
 assert b.exact_weights()==a.W
 # Prepared plans must still obey stricter per-call caps.
 for limits in ({"memory_cap":0},{"max_reads":0},{"max_key_probes":0}):
  try:Shared(base,modules,H,**kw,**limits)
  except MemoryError:checks["plan_refusal"]+=1
  else:raise AssertionError("cap ignored")
 # No counter/state change on a preflight horizon overflow.
 old=(b.t,b.store.t,b.q,tuple(b.s));b.H=b.t
 try:b.observe(0)
 except ValueError:checks["horizon_refusal"]+=1
 else:raise AssertionError("horizon")
 assert old==(b.t,b.store.t,b.q,tuple(b.s))
 cp=b"IAC1"+struct.pack("<I",len(base))+base+library_pack(modules)
 # No raw training data. Report actual logical/storage/compiler and measured
 # Python matched operations only, no GPU/production throughput claims.
 return dict(cp_bytes=len(cp),module_bytes=len(library_pack(modules)),point_bytes=len(base)+8+max(map(len,modules)),manufactured=N,prep_seconds=prep,
  plan_menu=shared.plan_menu,auto_plan=auto.plan,base_common_payload_bytes=c["base_stats"]["quotient_payload_bytes"],all_candidate_metadata=c["all_candidate_metadata"],checks=dict(checks),
  arms=[dict(plan=m.plan,layout=[g.stats()for g in m.store.groups],seconds=t,footprint=m.footprint())for m,t in zip(arms,times)],
  low_width=b.footprint(),scope="source-only manufactured correctness and matched Python path; no natural fit/eval")
if __name__=="__main__":
 b=Path(sys.argv[1]).read_bytes();m=[Path(x).read_bytes()for x in sys.argv[2:]]
 print(json.dumps(run(b,m),sort_keys=True))
