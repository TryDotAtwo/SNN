"""Actual equal-cap CTP1/CTQ1 comparator from a saved authorized FIT
arena (no raw replay). Exact scalar optima, phase-root recombination
with safe Lagrangian regret pruning, valid hard-cap dual gap."""
from ctw_quant_joint import *
from ctw_quant_pareto import Frontier
from ctw_fit_driver import read_arena,bag
from ctw_expand_driver import ScaledScorer
from ctw_mdl import reduce_counts,fit_arena
from pathlib import Path
import ctw_mdl as MD
import hashlib,json,resource
from time import perf_counter

def row_masses(z,family):return tuple(2*p+1 for p in z)if family=="ctp"else z
def load_family(w,family):
 return Model(w)if family=="ctp"else QModel(w)
def root_wire(z,family):
 out=bytearray();Q=[("node",z)]
 while Q:
  kind,x=Q.pop()
  if kind=="edge":
   b,k,n,v=x;out+=uv(n)+(k>>1).to_bytes((n-1+7)//8,"little");Q.append(("node",v));continue
  f=sum(1<<b for b,k,L,v in x.children)
  if family=="ctp":
   row=uv(x.counts[0])+uv(x.counts[1]);term=b""
   if x.term is not None:f|=4;term=uv(x.term[0])+uv(x.term[1])
  else:
   m,row=row_wire(x.counts);f|=m<<3;term=b""
   if x.term is not None:m,term=row_wire(x.term);f|=4|(m<<5)
  out.append(f);out+=row+term
  for e in reversed(x.children):Q.append(("edge",e))
 return bytes(out)
def root_score(A,j,z,family,S):
 c=defaultdict(lambda:[0,0]);N=0;Q=[(j,z)]
 def add(C,w):
  nonlocal N
  N+=sum(C);p=row_masses(w,family);v=c[p];v[0]+=C[0];v[1]+=C[1]
 while Q:
  j,z=Q.pop();a=A.counts(j);T=A.term(j);D={b:(k,L,key)for b,k,L,key in compressed_children(A,j)};H={b:(key,L,v)for b,key,L,v in z.children}
  if family=="ctp"and reduce_counts(a)!=z.counts:raise ValueError("pooled CTP count mismatch")
  if z.term is not None:
   if not sum(T)or family=="ctp"and reduce_counts(T)!=z.term:raise ValueError("terminal unsupported")
   add(T,z.term)
  else:add(T,z.counts)
  if set(H)-set(D):raise ValueError("selected branch absent")
  for b,(k,L,key)in D.items():
   if b not in H:add(A.counts(k),z.counts);continue
   v,n,x=H[b]
   if n!=L and not(n==1 and not x.children and x.term is None):raise ValueError("selected edge length")
   if A.tape is not None:
    if A.label(j,k,b,n)!=(v,n):raise ValueError("selected suffix label")
   elif key&((1<<n)-1)!=v:raise ValueError("selected rolling label")
   Q.append((k,x))
 return c,N
def arena_parts(A,w,family,S):
 if not w:return (),row_score(S,(sum(sum(A.counts(j))for j in A.roots),0),(1,1))
 M=load_family(w,family);V=[];tag=b"CTP1"if family=="ctp"else b"CTQ1"
 for j,z in zip(A.roots,M.roots):
  c,N=root_score(A,j,z,family,S);assert N==sum(A.counts(j));v=root_wire(z,family);q=S.combine(tuple(row_score(S,tuple(C),p)for p,C in c.items()),len(v));V.append((q,v))
 assert tag+b"".join(v for q,v in V)==w
 return tuple(V),S.combine(tuple(q for q,v in V),4)
def scalar(A,family,price):
 if family=="ctq":return fit_joint(A,price)
 if family!="ctp":raise ValueError("family")
 old=MD.Scorer;MD.Scorer=ScaledScorer
 try:w,q,L,S=fit_arena(A,price_bits=price,reduced=True)
 finally:MD.Scorer=old
 return w,q,S,L

def root_mix(S,library,B,family,inc,ref=None,record_cap=None):
 """Exact optimum across all combinations of actually compiled root
 alternatives (fixed shared phase framing). Optional regret prune with
 exact scalar active reference; omitted global syntax still covered by
 independent global dual lower."""
 if len(library)!=8 or any(not V for V in library):return inc,dict(complete=True,reason="no active root library")
 F0=Frontier(S,B-4,record_cap);P=[];excluded=0
 if ref is not None:
  lam,parts,q=ref;delta=F(inc[0].hi-q.lo,S.Q)+lam*(B-q.byte)
  assert delta>=0
 else:lam=delta=None
 for i,V in enumerate(library):
  T=[]
  for v,q in V.items():
   if ref is not None:
    r=parts[i][0];lo=F(q.lo-r.hi,S.Q)+lam*(q.byte-r.byte)
    if lo>delta:excluded+=1;continue
   T.append((q,v))
  P.append(F0.select(T))
 Q=((S.zero,()),)
 try:
  for V in P:Q=F0.select((S.combine((q,u)),v+(x,))for q,v in Q for u,x in V)
 except Refuse:return inc,dict(F0.log,complete=False,excluded_by_regret=excluded,reason="root combination record cap")
 best=inc;tag=b"CTP1"if family=="ctp"else b"CTQ1"
 for q,V in Q:
  z=S.combine((q,),4)
  if S.compare(z,best[0])>0:
   w=tag+b"".join(V);assert len(w)==z.byte<=B;best=z,w
 return best,dict(F0.log,complete=True,excluded_by_regret=excluded,regret_budget=None if delta is None else str(delta),root_alternatives=[len(V)for V in library],retained_alternatives=[len(V)for V in P])

def reinvest(A,family,w0,q0,S,B,pass_cap):
 if len(w0)>B:raise ValueError("base infeasible")
 E=B-len(w0);best=q0,w0;lower=F(q0.lo,S.Q)-8*E;L=[];library=[{}for _ in range(8)]
 if E==0:return w0,q0,dict(passes=[],raw_lower=str(F(q0.lo,S.Q)),raw_upper=str(F(q0.hi,S.Q)),gap=str(F(q0.hi-q0.lo,S.Q)),model_bytes=len(w0),root_mix=None)
 def add(w,q):
  parts,r=arena_parts(A,w,family,S)
  # Scalar score may group rows differently; exact factor bag equal
  # except equivalent reduced weights; this wire uses exact masses.
  if bag(r)!=bag(q):raise AssertionError("arena/scalar factor law")
  for V,(a,v)in zip(library,parts):V[v]=a
  return parts,r
 p0,r0=add(w0,q0);ref=(F(8),p0,r0)if w0 else None
 grid=1<<E.bit_length();h=8*grid;x=max(1,h-max(1,h*E//max(1,len(w0))))if w0 else h//2
 feasible=(h,len(w0));over=None;seen={h};start=perf_counter()
 for _ in range(pass_cap):
  if x in seen or x<=0:break
  seen.add(x);price=F(x,grid);t=perf_counter();w,q,T,M=scalar(A,family,price);parts,r=add(w,q)
  z=F(q.lo,S.Q)+price*(len(w)-B)
  if z>lower:
   lower=z;ref=(price,parts,r)if w else None
  if len(w)<=B:
   if S.compare(q,best[0])>0:best=q,w
   if x<feasible[0]:feasible=x,len(w)
  else:
   if over is None or x>over[0]:over=x,len(w)
  L.append(dict(price=str(price),bytes=len(w),raw_ticks=[q.lo,q.hi],dual_lower=str(z),ledger=M,seconds=perf_counter()-t))
  if F(best[0].hi,S.Q)-lower<=1 or len(w)==B:break
  if over is not None:
   a,m=over;b,n=feasible
   if b-a<=1:break
   x=max(a+1,min(b-1,a+((m-B)*(b-a)+(m-n)//2)//(m-n)))
  else:
   b,n=feasible;d=h-b;extra=n-len(w0)
   x=max(1,min(b-1,h-(d*E+extra-1)//extra))if extra else max(1,b-max(1,d))
 # Fixed finite root library admits at most (passes+1) options/phase.
 # Each merge ≤(B+1)*(passes+1), plus selection records.
 rc=(8*(B+1)+8)*(len(L)+1)
 best,mix=root_mix(S,library,B,family,best,ref,rc)
 q,w=best;_,r=arena_parts(A,w,family,S);assert bag(q)==bag(r)
 return w,q,dict(passes=L,root_mix=mix,raw_lower=str(lower),raw_upper=str(F(q.hi,S.Q)),gap=str(max(F(0),F(q.hi,S.Q)-lower)),model_bytes=len(w),seconds=perf_counter()-start)
def compare_saved(arena_path,ctq_meta,ctq_path,out_prefix,pass_cap=6):
 start=perf_counter();meta=json.loads(Path(ctq_meta).read_text());wq=Path(ctq_path).read_bytes()
 if hashlib.sha256(wq).hexdigest()!=meta["checkpoint_sha256"]or Path(arena_path).stat().st_size!=meta["training_cache_bytes"]:raise ValueError("frozen CTQ/cache manifest")
 mem=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 if Path(arena_path).stat().st_size>mem:raise Refuse("shared cache payload cap")
 t=perf_counter();A,D=read_arena(arena_path);load=perf_counter()-t;N=sum(sum(A.counts(j))for j in A.roots);S=ScaledScorer(N,0)
 if N!=meta["raw_bits"]:raise ValueError("FIT arena length")
 _,qq=arena_parts(A,wq,"ctq",S);l,u=meta["fit_ledger"]["loss_ticks"]
 if max(qq.lo,l)>min(qq.hi,u)or S.b!=meta["fit_ledger"]["tick_bits"]:raise ValueError("CTQ arena score mismatch")
 t=perf_counter();wp,qp,T,P=scalar(A,"ctp",8);cp_time=perf_counter()-t;_,r=arena_parts(A,wp,"ctp",S)
 if bag(r)!=bag(qp):raise AssertionError("CTP arena/scalar factor law")
 B=max(len(wp),len(wq));V={};arms={}
 for fam,w,q in (("ctp",wp,qp),("ctq",wq,qq)):
  raw0=F(q.lo,S.Q);upper_gain=8*(B-len(w));z,v,R=reinvest(A,fam,w,q,S,B,pass_cap)
  V[fam]=dict(paid_optimum=dict(bytes=len(w),sha=hashlib.sha256(w).hexdigest(),raw_ticks=[q.lo,q.hi],paid_ticks=[q.lo+8*len(w)*S.Q,q.hi+8*len(w)*S.Q]),matched=dict(bytes=len(z),sha=hashlib.sha256(z).hexdigest(),raw_ticks=[v.lo,v.hi],paid_ticks=[v.lo+8*len(z)*S.Q,v.hi+8*len(z)*S.Q],max_raw_gain_bound_bits=upper_gain,raw_gain_interval=[float(F(q.lo-v.hi,S.Q)),float(F(q.hi-v.lo,S.Q))]),hardcap=R)
  with open(out_prefix+"_"+fam+"_paid.bin","xb")as f:f.write(w)
  with open(out_prefix+"_"+fam+"_matched.bin","xb")as f:f.write(z)
  arms[fam]=z
 R=dict(scope="same authorized saved FIT arena only; exact paid CTP/CTQ optima and feasible equal-cap arms with global dual gaps; no raw replay, no heldout",fit_sha256=meta["fit_sha256"],raw_bits=N,tick_bits=S.b,cap=B,arms=V,ctp_scalar_ledger=P,resource_cap=mem,times=dict(arena_load=load,ctp_fit=cp_time,total=perf_counter()-start),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(out_prefix+".json","x")as f:json.dump(R,f,sort_keys=True)
 return R

def expand_saved(arena_path,base_meta,base_path,out_prefix,cap,pass_cap=6,family="ctq"):
 start=perf_counter();meta=json.loads(Path(base_meta).read_text());w=Path(base_path).read_bytes()
 if hashlib.sha256(w).hexdigest()!=meta["checkpoint_sha256"]or Path(arena_path).stat().st_size!=meta["training_cache_bytes"]:raise ValueError("frozen base/cache manifest")
 mem=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 if Path(arena_path).stat().st_size>mem:raise Refuse("shared cache payload cap")
 t=perf_counter();A,D=read_arena(arena_path);load=perf_counter()-t;N=sum(sum(A.counts(j))for j in A.roots);S=ScaledScorer(N,0)
 if N!=meta["raw_bits"]or cap<len(w):raise ValueError("FIT length/cap")
 _,q=arena_parts(A,w,family,S);L=meta["fit_ledger"]
 lo,hi=L["loss_ticks"]if "loss_ticks"in L else (L["loss_lower_ticks"],L["loss_upper_ticks"])
 if max(q.lo,lo)>min(q.hi,hi)or S.b!=L["tick_bits"]:raise ValueError("base factor law interval mismatch")
 z,v,R=reinvest(A,family,w,q,S,cap,pass_cap);assert len(z)<=cap
 p=out_prefix+".bin"
 with open(p,"xb")as f:f.write(z)
 Q=dict(scope="same authorized FIT saved arena only; feasible matched code control and rigorous global hard-cap dual; no heldout/raw replay",fit_sha256=meta["fit_sha256"],raw_bits=N,base_sha256=meta["checkpoint_sha256"],base_bytes=len(w),cap=cap,actual_bytes=len(z),checkpoint=p,checkpoint_sha256=hashlib.sha256(z).hexdigest(),family=family,tick_bits=S.b,raw_loss_bits_interval=[v.lo/S.Q,v.hi/S.Q],paid_loss_bits_interval=[v.lo/S.Q+8*len(z),v.hi/S.Q+8*len(z)],max_raw_gain_bound_bits=8*(cap-len(w)),raw_gain_interval=[(q.lo-v.hi)/S.Q,(q.hi-v.lo)/S.Q],paid_gain_interval=[(q.lo-v.hi)/S.Q+8*(len(w)-len(z)),(q.hi-v.lo)/S.Q+8*(len(w)-len(z))],hardcap=R,resource_cap=mem,times=dict(arena_load=load,total=perf_counter()-start),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 with open(out_prefix+".json","x")as f:json.dump(Q,f,sort_keys=True)
 return Q
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument("--arena",required=True);p.add_argument("--base-meta",required=True);p.add_argument("--base",required=True);p.add_argument("--out",required=True);p.add_argument("--cap",type=int);p.add_argument("--passes",type=int,default=6);p.add_argument("--family",choices=("ctq","ctp"),default="ctq");p.add_argument("--compare-ctp-ctq",action="store_true");a=p.parse_args()
 if a.passes<0:raise ValueError("pass cap")
 if a.compare_ctp_ctq:R=compare_saved(a.arena,a.base_meta,a.base,a.out,a.passes)
 else:
  if a.cap is None:raise ValueError("required matched byte cap")
  R=expand_saved(a.arena,a.base_meta,a.base,a.out,a.cap,a.passes,a.family)
 print(json.dumps(R),flush=True)
if __name__=="__main__":main()

