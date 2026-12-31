"""Same saved arena, exact scalar-price reinvestment and certified hard-cap bound.
Uses initial frozen 8-bit/byte optimum and already exported causal FIT bit ledger.
No suffix rebuilding, no heldout, no extra model replay."""
import json,hashlib,struct,resource
from pathlib import Path
from time import perf_counter
import numpy as np
import ctw_mdl as MD
from ctw_fit_driver import read_arena,bag
from ctw_mdl import Scorer,Model,F,Score
from gcd_product_compare import compare as product_compare
class ScaledScorer(Scorer):
 def bound(self,S):
  a=self.price.numerator*S.byte*self.Q;d=self.price.denominator;return S.lo*d+a,S.hi*d+a
 def compare(self,A,B):
  self.log["score_comparisons"]+=1
  a,b=self.bound(A);x,y=self.bound(B)
  if b<x:return 1
  if y<a:return -1
  self.log["exact_fallback"]+=1;D=bag(A);E=bag(B);d=self.price.denominator
  T={n:d*(D.get(n,0)-E.get(n,0))for n in D.keys()|E.keys()}
  T[2]=T.get(2,0)+self.price.numerator*(B.byte-A.byte)
  self.log["fallback_terms"]+=len(T)
  q,R=product_compare(tuple(T.items()),())
  assert q is not None
  return q if q else (B.byte>A.byte)-(B.byte<A.byte)
def score_from_ledger(cp,events,raw,meta):
 # No predictor replay; reconstruct exact factor multiplicities from already verified frozen ledger.
 w=Path(cp).read_bytes();r=Path(raw).read_bytes();N=8*len(r)
 if hashlib.sha256(w).hexdigest()!=meta["checkpoint_sha256"] or hashlib.sha256(r).hexdigest()!=meta["fit_sha256"]:raise ValueError("frozen baseline hash")
 M=Model(w);K=2*len(M.ids)
 with open(events,"rb")as f:
  if f.read(48)!=b"CTE1"+struct.pack("<QI",N,K)+hashlib.sha256(w).digest():raise ValueError("frozen ledger framing")
  if Path(events).stat().st_size!=48+12*N:raise ValueError("event length")
 x=np.memmap(events,dtype="<u4",offset=48,shape=(N,3));y=np.unpackbits(np.frombuffer(r,dtype=np.uint8));ctx=x[:,0]
 if int(ctx.max())>=K:raise ValueError("context index")
 C=[np.bincount(ctx[y==j],minlength=K)for j in (0,1)];U=[None]*K;Q=list(M.roots)
 while Q:
  z=Q.pop();i=2*M.ids[id(z)];U[i]=z.counts;U[i+1]=z.term;Q.extend(v for b,k,L,v in z.children)
 S=ScaledScorer(N,0);terms=[]
 for i,p in enumerate(U):
  c=tuple(int(v[i])for v in C)
  if sum(c):
   if p is None:raise ValueError("unexpected terminal")
   terms.append(S.local(c,p))
 q=S.combine(tuple(terms),len(w));L=meta["fit_ledger"]
 if max(q.lo,L["loss_lower_ticks"])>min(q.hi,L["loss_upper_ticks"])or S.b!=L["tick_bits"]:raise ValueError("baseline score contradiction")
 return w,q,S
def run(prefix,base,raw,extension,pass_cap=6):
 start=perf_counter();meta=json.loads(Path(base+".json").read_text());E=extension;B=meta["checkpoint_bytes"]+E
 cap=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 if cap<meta["training_cache_bytes"]:raise ValueError("shared resource cap")
 t=perf_counter();w0,q0,S=score_from_ledger(base+".bin",base+".events",raw,meta);base_s=perf_counter()-t
 t=perf_counter();A,D=read_arena(meta["training_cache"]);load_s=perf_counter()-t
 # Price grid step <1/E; initial relative perturbation is a proposal, not bound.
 # Subsequent proposals use actual monotone price-size brackets, no presumed elasticity.
 g=1<<E.bit_length();h=8*g
 x=h-max(1,(h*E+len(w0)//2)//len(w0))
 feasible=(h,len(w0));over=None;best=(q0,w0);lower=F(q0.lo,S.Q)-8*E;L=[];seen={h};old=MD.Scorer;MD.Scorer=ScaledScorer
 try:
  for _ in range(pass_cap):
   if x<0 or x in seen:break
   seen.add(x);t=perf_counter();price=F(x,g);w,q,R,C=MD.fit_arena(A,price_bits=price,reduced=True)
   z=F(q.lo,C.Q)+price*(len(w)-B);lower=max(lower,z)
   if len(w)<=B:
    if S.compare(q,best[0])>0:best=(q,w)
    if x<feasible[0]:feasible=(x,len(w))
   else:
    if over is None or x>over[0]:over=(x,len(w))
   U=F(best[0].hi,S.Q);gap=max(F(0),U-lower)
   L.append(dict(price=str(price),bytes=len(w),raw_lower=str(F(q.lo,C.Q)),raw_upper=str(F(q.hi,C.Q)),dual_lower=str(z),gap=str(gap),ledger=R,seconds=perf_counter()-t))
   print(json.dumps(L[-1]),flush=True)
   if gap<=1 or x==0 or len(w)==B:break
   if over is not None:
    l,m=over;h0,n=feasible
    if not l<h0:raise AssertionError("nonmonotone code size")
    if h0-l<=1:break
    # Monotone bracketing, secant from measured byte counts, interior clamp.
    x=max(l+1,min(h0-1,l+((m-B)*(h0-l)+(m-n)//2)//(m-n)))
   else:
    h0,n=feasible
    # Secant relative to known baseline, or expand price step when flat.
    d=h-h0;extra=n-len(w0)
    if extra>0:
     x=max(0,min(h0-1,h-((d*E+extra-1)//extra)))
    else:x=max(0,h0-max(1,d))
 finally:MD.Scorer=old
 q,w=best;assert len(w)<=B
 M=Model(w)
 cp=prefix+".bin";result=prefix+".json"
 with open(cp,"xb")as f:f.write(w)
 U=F(q.hi,S.Q)
 R=dict(scope="same authorized old FIT arena, exact code-price optima and hard-cap dual, no heldout or refit of base",base_sha256=meta["checkpoint_sha256"],fit_sha256=meta["fit_sha256"],fit_bytes=meta["fit_bytes"],base_bytes=len(w0),cap_bytes=B,extension_budget=E,actual_bytes=len(w),checkpoint=cp,checkpoint_sha256=hashlib.sha256(w).hexdigest(),context_capacity=2*len(M.ids),max_depth=M.maxdepth,passes=L,code_price_grid=str(F(1,g)),raw_lower=str(lower),raw_upper=str(U),gap=str(max(F(0),U-lower)),raw_loss_bits_interval=[float(F(q.lo,S.Q)),float(U)],paid_loss_bits_interval=[float(F(q.lo,S.Q)+8*len(w)),float(U+8*len(w))],raw_gain_vs_base_interval=[float(F(q0.lo-q.hi,S.Q)),float(F(q0.hi-q.lo,S.Q))],paid_gain_vs_base_interval=[float(F(q0.lo-q.hi,S.Q)+8*(len(w0)-len(w))),float(F(q0.hi-q.lo,S.Q)+8*(len(w0)-len(w)))],exact_global_paid_base_dominance=True,hard_cap_optimum_certified=False,scope_note="Each scalar price is exact over declared compressed CTP menu; residual gap may remain; baseline and cap price use full checkpoint bytes.",resource_cap=cap,times=dict(ledger_factor_prep=base_s,arena_load=load_s,total=perf_counter()-start),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(result,"x")as f:json.dump(R,f,sort_keys=True)
 return R
if __name__=="__main__":
 print(json.dumps(run("pg1184_ctp_expand299","pg1184_ctp","pg1184_fit.raw",299,6)),flush=True)

