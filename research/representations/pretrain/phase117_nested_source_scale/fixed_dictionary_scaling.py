"""Fixed-dictionary source-only scaling refit under actual CP cap.

Root supplies the actual expanded complete-story FIT manifest. No
official validation or raw path autodiscovery. Calibrate on earlier
counts vs complete-story tail; reconstruct chosen policy using all FIT
counts, with actual code cap, never rank by full-FIT loss.
"""
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
import argparse,hashlib,json,resource,struct
import numpy as np
from mkn_native import Native,Model,topo,slots,quantized,sparse_rows,from_counts,DUAL,COMPACT,RAW,MKN,WB,Unresolved
from phase89_smoothing import cpread,cpwire,lam
from phase88_frozen_context import wire as fngwire
from raw_lexical_odds import put
def tail_split(offsets,cap):
 n=offsets[-1];j=len(offsets)-1
 while j>1 and n-offsets[j-1]<=cap:j-=1
 if j==len(offsets)-1 or not 0<offsets[j]<n:raise ValueError("no nonempty complete-story calibration tail")
 return j
def ceil_log2(x):
 x=F(x)
 if x<=0:raise ValueError("positive scale")
 k=x.numerator.bit_length()-x.denominator.bit_length()
 return k+(F(2)**k<x)
def eta_menu(rows,prior):
 support=max((len(r)for r in rows),default=1);support=max(1,support)
 mean=max((F(sum(v for _,v in r),len(r))for r in rows if r),default=F(1))
 k0=-ceil_log2(support);k1=max(k0,ceil_log2(mean)+1)
 return tuple(sorted({F(0),F(prior),*(F(2)**k for k in range(k0,k1+1))}))
def cp_fng(keys,rows,eta):
 z=fngwire(dict(zip(keys,rows)),True)
 return cpwire(z,eta)if eta else z
def fng_graph(parent,rows,eta):
 return tuple((p+1,lam(len(r),eta),r)for p,r in zip(parent,rows)),tuple(range(len(rows)+1))
def with_width(C,width):
 A=np.asarray(C,dtype=np.uint32);m=A.max(axis=1,initial=0)
 w=np.asarray(width,dtype=np.int32)
 if w.ndim==0:w=np.full(len(A),int(w),np.int32)
 if w.shape!=(len(A),)or np.any(w<1):raise ValueError("row width")
 b=np.fromiter((int(x).bit_length()for x in m),np.int32,count=len(m));s=np.maximum(0,b-w).astype(np.uint32)
 return np.right_shift(A,s[:,None])
def row_policy(C,kind,k,oldwidth,oldmask):
 if kind=="global":return sparse_rows(with_width(C,k))
 if kind=="prior":return sparse_rows(with_width(C,np.maximum(1,oldwidth+k)))
 if kind=="old_support":return sparse_rows(with_width(np.where(oldmask,C,0).astype(np.uint32),np.maximum(1,oldwidth+k)))
 raise ValueError("FNG count policy")
def policies(C,oldwidth):
 b=max(1,int(C.max(initial=0)).bit_length())
 yield from (("global",w)for w in range(1,b+1))
 # Coarsest common shift makes every row width 1; finest makes
 # every row's allowed width at least the largest observed count.
 lo=1-int(oldwidth.max(initial=1));hi=b-(int(oldwidth.min())if len(oldwidth)else 1)
 for k in range(lo,hi+1):
  yield "prior",k
  yield "old_support",k
def local_rows(keys,parent,C,eta,fee_scale,check):
 """Historical rowwise power-of-two paid proposal, fixed keys.
 Floating math only generates candidate rows; exact calibration
 decides, actual compressed CP fee separately. No claim local full
 likelihood or compressed-price optimality.
 """
 R=len(keys);Q=np.empty((R,256),np.float64);uniform=np.full(256,1/256,np.float64);rows=[]
 for j,c in enumerate(keys):
  if (j&255)==0:check()
  q=uniform if parent[j]<0 else Q[parent[j]];n=C[j];ys=np.flatnonzero(n);v=n[ys].astype(np.float64)
  if np.any(q<=0)or not np.all(np.isfinite(q)):raise Unresolved("local numeric proposal unavailable")
  base=float(np.dot(v,-np.log2(q[ys])));best=0.;r0=();u0=None;k0=1
  for shift in range(int(n.max(initial=0)).bit_length()):
   u=(n[ys]>>shift).astype(np.uint32);s=int(u.sum(dtype=np.uint64));ii=np.flatnonzero(u)
   if not s:continue
   k=lam(len(ii),eta);loss=float(np.dot(v,np.log2(s+k)-np.log2(u.astype(np.float64)+k*q[ys])))
   r=tuple((int(ys[i]),int(u[i]))for i in ii)
   fee=len(put(len(r)))-len(put(0))+sum(1+len(put(x))for _,x in r)
   value=base-loss-8*fee_scale*fee
   if value>best:best=value;r0=r;u0=u;k0=k
  z=q.copy()
  if r0:z*=k0;z[ys]+=u0;z/=k0+int(u0.sum(dtype=np.uint64))
  Q[j]=z;rows.append(r0)
 return tuple(rows)
def local_cap(keys,parent,C,eta,cap,check):
 # Actual code cap selects the first dyadic row-fee multiplier that
 # fits, without reading calibration outcomes. If all earlier rows
 # empty, parent uniform and gain <=8*row count; scale>max row count
 # makes every nonempty paid proposal negative. Finite termination.
 maxn=int(C.sum(axis=1,dtype=np.uint64).max(initial=0));last=None
 for k in range(maxn.bit_length()+2):
  check();scale=1<<k;rows=local_rows(keys,parent,C,eta,scale,check);cp=cp_fng(keys,rows,eta);last=len(cp)
  if last<=cap:return rows,cp,scale
  if not any(rows):break
 raise Unresolved(("local refit exceeds actual cap",last))
def compact_score(s,fee):
 t=int(s["ticks"]);lo,hi=map(int,s["raw_ticks"]);f=8*fee*(1<<t)
 return dict(ticks=t,raw_ticks=[lo,hi],paid_ticks=[lo+f,hi+f],raw_bits_interval=[lo/(1<<t),hi/(1<<t)],paid_bits_interval=[(lo+f)/(1<<t),(hi+f)/(1<<t)],code_bytes=fee,score_seconds=s.get("full_seconds",0.))
def run(a):
 t=perf_counter();deadline=t+a.seconds if a.seconds is not None else float("inf")
 def remain():return deadline-perf_counter()
 def check():
  if remain()<=0:raise Unresolved("total declared source budget")
 raw=Path(a.raw).read_bytes();meta=json.loads(Path(a.metadata).read_text());cp0=Path(a.context_cp).read_bytes();sha=meta.get("sha",meta.get("sha256"));offsets=tuple(meta["offsets"]);N=len(raw)
 if not sha or hashlib.sha256(raw).hexdigest()!=sha or meta["bytes"]!=N or len(offsets)!=meta["docs"]+1 or offsets[0]!=0 or offsets[-1]!=N or any(x>y for x,y in zip(offsets,offsets[1:])):raise ValueError("actual FIT manifest")
 if a.offsets:
  z=Path(a.offsets).read_bytes();nd=struct.unpack_from("<I",z)[0]
  if len(z)!=4*(nd+2)or nd!=meta["docs"]or tuple(struct.unpack_from("<"+"I"*(nd+1),z,4))!=offsets:raise ValueError("actual source offsets")
 if len(cp0)!=a.cap:raise ValueError("matched original physical CP cap")
 eta0,stored=cpread(cp0);keys=tuple(sorted(stored,key=lambda c:(len(c),c)));parent,_=topo(keys);fit=tail_split(offsets,a.calibration_bytes);calN=N-offsets[fit]
 oldwidth=np.array([max(1,max((v for _,v in stored[c]),default=0).bit_length())for c in keys],np.int32)
 oldmask=np.zeros((len(keys),256),bool)
 for j,c in enumerate(keys):
  for y,_ in stored[c]:oldmask[j,y]=True
 check();C0=Native(a.lib,a.memory,seconds=remain());rf,ra,cf,ca,lf,lv,counts=C0.collect(keys,raw,offsets,fit);del raw
 lh=lf+lv
 if int(lh.sum(dtype=np.uint64))!=N:raise ValueError("full FIT leaf conservation")
 retained=sum(x.nbytes for x in (rf,ra,cf,ca,lf,lv,lh,oldwidth,oldmask))+len(cp0)+sum(map(len,keys))+8*len(offsets)
 if retained>=a.memory:raise Unresolved("combined retained source counts")
 S=Native(a.lib,a.memory-retained,seconds=remain());print("COUNTS",json.dumps(counts),flush=True)
 timing={"counts":counts["full_seconds"],"calibration_code":0.,"calibration_score":0.,"refit":0.,"full_score":0.};cand=[];overcap={};unresolved=[];alias=0;cache_bytes=0
 Fcache={};Mcache={}
 def score_graph(nodes,ids,hist,fee):
  check();S.seconds=remain();S.memory=a.memory-retained-cache_bytes
  if S.memory<=0:raise Unresolved("retained calibration cache cap")
  q=S.score_graph(nodes,ids,hist,fee);timing["calibration_score"]+=q["full_seconds"];return q
 def objective(q,j):
  x=F(q["raw_ticks"][j],1<<q["ticks"])
  if a.criterion=="raw":return x
  if a.criterion=="paid":return x+8*q["code_bytes"]
  return x*F(N,calN)+8*q["code_bytes"]
 def order(q):return (objective(q,1),q["code_bytes"],json.dumps(q["policy"],sort_keys=True))
 def reject(f):overcap[f]=overcap.get(f,0)+1
 def add_fng(rows,policy,forced_eta=None,local_meta=None):
  nonlocal alias,cache_bytes
  tt=perf_counter();b=fngwire(dict(zip(keys,rows)),True);timing["calibration_code"]+=perf_counter()-tt
  if len(b)>a.cap:reject("fng");return
  support=tuple(sorted({len(r)for r in rows}));etas=(F(forced_eta),)if forced_eta is not None else eta_menu(rows,eta0)
  for eta in etas:
   check();cp=cpwire(b,eta)if eta else b
   if len(cp)>a.cap:reject("fng");continue
   sig=tuple(lam(k,eta)for k in support);key=(b,sig)
   try:
    if key in Fcache:q=Fcache[key];alias+=1
    else:
     g,i=fng_graph(parent,rows,eta);q=score_graph(g,i,lv,len(cp))
     # Cache only actual identical calibrated laws. Retain every
     # candidate policy/eta: equal earlier rows can refit differently.
     ext=len(b)+8*len(sig)
     if retained+cache_bytes+ext<a.memory:Fcache[key]=q;cache_bytes+=ext
    p=dict(policy,eta=str(eta));z=dict(family="fng",policy=p,**compact_score(q,len(cp)))
    if local_meta is not None:z["local_calibration"]=local_meta
    cand.append(z)
   except Unresolved as e:unresolved.append(dict(family="fng",policy=dict(policy,eta=str(eta)),reason=str(e)))
 def add_mkn(width,mode,method,r,c,sl):
  nonlocal alias,cache_bytes
  family="mkn"if method==MKN and mode in (DUAL,COMPACT)else"wb"
  policy=dict(mode=mode,method=method,width=width);tt=perf_counter();m=Model(keys,mode,method,tuple((c if k else r)[j]for j,k in sl));cp=m.wire();timing["calibration_code"]+=perf_counter()-tt
  if len(cp)>a.cap:reject(family);return
  try:
   if cp in Mcache:q=Mcache[cp];alias+=1
   else:
    check();S.seconds=remain();S.memory=a.memory-retained-cache_bytes;q=S.score(m,lv,len(cp));timing["calibration_score"]+=q["full_seconds"]
    if retained+cache_bytes+len(cp)<a.memory:Mcache[cp]=q;cache_bytes+=len(cp)
   cand.append(dict(family=family,policy=policy,**compact_score(q,len(cp))))
  except Unresolved as e:unresolved.append(dict(family=family,policy=policy,reason=str(e)))
 def snapshot():
  return dict(scope="fixed original source-selected context dictionary; expanded FIT complete-story tail calibrates earlier counts; actual same cap; finite proposal menu; no official validation",source_bytes=N,source_docs=meta["docs"],source_sha256=sha,context_sha256=hashlib.sha256(cp0).hexdigest(),context_count=len(keys),cap_bytes=a.cap,fit_docs=fit,fit_bytes=offsets[fit],calibration_docs=meta["docs"]-fit,calibration_bytes=calN,criterion=a.criterion,counts=counts,retained_named_counts=retained,calibration_cache_named=cache_bytes,calibration_menu=cand,overcap=overcap,calibration_alias_scores=alias,unresolved=unresolved,timings=dict(timing,total=perf_counter()-t),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 outbase=Path(a.out);families=("fng","mkn","wb");complete=True
 cstart=perf_counter()
 try:
  for kind,k in policies(rf,oldwidth):
   check();p={"kind":kind,"value":k};tt=perf_counter();rows=row_policy(rf,kind,k,oldwidth,oldmask);timing["calibration_code"]+=perf_counter()-tt;add_fng(rows,p)
  if not a.no_local:
   for eta in sorted({F(0),F(eta0),F(1)}):
    check();tt=perf_counter()
    try:
     rows,cp,fee=local_cap(keys,parent,rf,eta,a.cap,check);timing["calibration_code"]+=perf_counter()-tt
     add_fng(rows,{"kind":"local"},eta,dict(fee_multiplier=fee))
    except Unresolved as e:unresolved.append(dict(family="fng",policy={"kind":"local","eta":str(eta)},reason=str(e)))
  sl={m:slots(keys,m)for m in (DUAL,COMPACT,RAW)}
  nmax=max(1,int(rf.max(initial=0)),int(cf.max(initial=0)))
  for width in range(1,nmax.bit_length()+1):
   check();tt=perf_counter();r=sparse_rows(quantized(rf,width));c=sparse_rows(quantized(cf,width));timing["calibration_code"]+=perf_counter()-tt
   for mode,method in ((DUAL,MKN),(COMPACT,MKN),(RAW,WB)):add_mkn(width,mode,method,r,c,sl[mode])
 except Unresolved as e:
  complete=False;unresolved.append(dict(stage="calibration",reason=str(e)))
 timing["calibration_all"]=perf_counter()-cstart
 # Refuse silent incomplete menu selection on total deadline. For
 # per-candidate refusals, list unresolved, freeze only evaluated menu.
 if not complete:
  z=snapshot();z["complete"]=False;Path(str(outbase)+".json").write_text(json.dumps(z,indent=2));raise Unresolved("incomplete fixed-dictionary calibration")
 Fcache.clear();Mcache.clear();cache_bytes=0
 selected={};rejected={}
 for family in families:
  candidates=sorted((q for q in cand if q["family"]==family),key=order)
  rejected[family]=[]
  for q in candidates:
   check();tt=perf_counter();p=q["policy"];refit_done=False
   try:
    if family=="fng":
     eta=F(p["eta"])
     if p["kind"]=="local":rows,cp,scale=local_cap(keys,parent,ra,eta,a.cap,check)
     else:rows=row_policy(ra,p["kind"],p["value"],oldwidth,oldmask);cp=cp_fng(keys,rows,eta);scale=None
     if len(cp)>a.cap:timing["refit"]+=perf_counter()-tt;rejected[family].append(dict(policy=p,actual_bytes=len(cp)));continue
     e,decoded=cpread(cp)
     if e!=eta or tuple(decoded[c]for c in keys)!=rows or set(decoded)!=set(keys):raise ValueError("final FNG decoded law")
     nodes,ids=fng_graph(parent,rows,e);m=None
    else:
     m=from_counts(keys,p["mode"],p["method"],ra,ca,p["width"]);cp=m.wire();scale=None
     if len(cp)>a.cap:timing["refit"]+=perf_counter()-tt;rejected[family].append(dict(policy=p,actual_bytes=len(cp)));continue
     d=Model.read(cp)
     if d!=m or d.keys!=keys or d.wire()!=cp:raise ValueError("final MKN decoded law")
     m=d
    timing["refit"]+=perf_counter()-tt;refit_done=True;check();S.seconds=remain();S.memory=a.memory-retained
    score=S.score_graph(nodes,ids,lh,len(cp))if m is None else S.score(m,lh,len(cp));timing["full_score"]+=score["full_seconds"]
    Path(str(outbase)+"."+family+".bin").write_bytes(cp)
    selected[family]=dict(calibration=q,code_bytes=len(cp),sha256=hashlib.sha256(cp).hexdigest(),full_refit_fee_multiplier=scale,score=score,bpb_interval=[x/N for x in score["raw_bits_interval"]],paid_bpb_interval=[x/N for x in score["paid_bits_interval"]]);break
   except Unresolved as e:
    if not refit_done:timing["refit"]+=perf_counter()-tt
    rejected[family].append(dict(policy=p,reason=str(e)))
  if family not in selected:unresolved.append(dict(stage="full_refit",family=family,reason="no admitted evaluated policy"))
 # Old immutable CP comparator on exactly the same expanded train and
 # calibration tail (not re-fit, not a fresh holdout).
 oldfull=oldtail=None
 try:
  check();S.seconds=remain();S.memory=a.memory-retained;g,i=fng_graph(parent,tuple(stored[c]for c in keys),eta0);oldfull=S.score_graph(g,i,lh,len(cp0));check();S.seconds=remain();oldtail=S.score_graph(g,i,lv,len(cp0));timing["old_score"]=oldfull["full_seconds"]+oldtail["full_seconds"]
 except Unresolved as e:unresolved.append(dict(stage="old_comparison",reason=str(e)))
 z=snapshot();z.update(complete=len(selected)==len(families) and not unresolved,selection_complete=len(selected)==len(families),selected=selected,refit_rejections=rejected,old_frozen_full=oldfull,old_frozen_calibration_tail=oldtail,old_eta=str(eta0),timings=dict(timing,total=perf_counter()-t))
 for v in selected.values():
  if oldfull is None:continue
  s=v["score"];x,y=oldfull["raw_bits_interval"];l,h=s["raw_bits_interval"];a0,a1=oldfull["paid_bits_interval"];b0,b1=s["paid_bits_interval"];v["gain_vs_old_raw_bits_interval"]=[x-h,y-l];v["gain_vs_old_paid_bits_interval"]=[a0-b1,a1-b0]
 Path(str(outbase)+".json").write_text(json.dumps(z,indent=2))
 print("FINAL",json.dumps({"source_bytes":N,"source_docs":meta["docs"],"calibration_bytes":calN,"calibration_admitted":len(cand),"overcap":overcap,"unresolved":len(unresolved),"selected":selected,"timings":z["timings"],"peak_RSS_KiB":z["peak_RSS_KiB"]}),flush=True)
 return z
if __name__=="__main__":
 p=argparse.ArgumentParser()
 p.add_argument("lib");p.add_argument("--raw",required=True);p.add_argument("--metadata",required=True);p.add_argument("--offsets");p.add_argument("--context-cp",required=True);p.add_argument("--memory",type=int,required=True);p.add_argument("--cap",type=int,required=True);p.add_argument("--calibration-bytes",type=int,required=True);p.add_argument("--out",required=True);p.add_argument("--criterion",choices=("raw","paid","scaled_paid"),default="raw");p.add_argument("--seconds",type=float);p.add_argument("--no-local",action="store_true")
 run(p.parse_args())
