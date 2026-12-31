"""FIT-only selected-context MKN baseline. No official validation access."""
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
import argparse,json,hashlib,resource,struct
import numpy as np
from mkn_native import *
from phase89_smoothing import cpread,cpwire,lam
from phase88_frozen_context import wire as fngwire

def tail_split(offsets,cap):
 n=offsets[-1];j=len(offsets)-1
 while j>1 and n-offsets[j-1]<=cap:j-=1
 if j==len(offsets)-1 or not 0<offsets[j]<n:raise ValueError("no nonempty complete-story source calibration tail")
 return j
def fng_graph(keys,rows,eta):
 p,_=topo(keys);nodes=[]
 for j,c in enumerate(keys):
  r=tuple(rows[c]);a=lam(len(r),eta);pa=p[j]+1
  nodes.append((pa,a,r))
 return tuple(nodes),tuple(range(len(keys)+1))
def fng_calibration_rows(keys,stored,full,fit):
 out={}
 for j,c in enumerate(keys):
  m=np.zeros(256,np.uint32)
  for y,u in stored[c]:m[y]=u
  g=1;best=None;maxc=int(full[j].max(initial=0))
  while g<=maxc or g==1:
   if np.array_equal(full[j]//g,m):best=g;break
   g*=2
  if best is None:return None
  q=fit[j]//best;out[c]=tuple((int(y),int(q[y]))for y in np.flatnonzero(q))
 return out
def run(args):
 t=perf_counter();raw=Path(args.raw).read_bytes();meta=json.load(open(args.metadata));offsets=tuple(meta["offsets"]);cp0=Path(args.context_cp).read_bytes()
 if len(raw)!=meta["bytes"]or hashlib.sha256(raw).hexdigest()!=meta["sha"]or offsets[0]!=0 or offsets[-1]!=len(raw)or len(offsets)!=meta["docs"]+1:raise ValueError("actual FIT manifest")
 offraw=Path(args.offsets).read_bytes();Ndoc=struct.unpack_from("<I",offraw)[0];offcheck=struct.unpack_from("<"+"I"*(Ndoc+1),offraw,4)
 if Ndoc!=meta["docs"]or tuple(offcheck)!=offsets or len(offraw)!=4*(Ndoc+2):raise ValueError("actual story offsets provenance")
 if len(cp0)!=args.cap:raise ValueError("matched actual source CP cap")
 eta,stored=cpread(cp0);keys=tuple(sorted(stored,key=lambda c:(len(c),c)));fit_docs=tail_split(offsets,args.calibration_bytes)
 N=Native(args.lib,args.memory);rf,ra,cf,ca,lf,lv,counts=N.collect(keys,raw,offsets,fit_docs);lh=lf+lv
 if int(lh.sum(dtype=np.uint64))!=len(raw):raise ValueError("full source leaf counts")
 print("COUNTS",json.dumps(counts),flush=True)
 nmax=max(int(rf.max(initial=0)),int(cf.max(initial=0)));widths=range(1,max(1,nmax.bit_length())+1)
 # Tail likelihoods use only earlier counts; context dictionary is
 # already selected on whole source and is explicitly not independent.
 cand=[];overcap=0;duplicate=0;failures=[];prev=None;calstart=perf_counter();code_time=0.;score_time=0.
 calN=len(raw)-offsets[fit_docs]
 def objective(q,j):
  raw=F(q["raw_ticks"][j],1<<q["ticks"])
  if args.criterion=="raw":return raw
  if args.criterion=="paid":return F(q["paid_ticks"][j],1<<q["ticks"])
  return raw*F(offsets[-1],calN)+8*q["code_bytes"]
 def orderkey(q):return (objective(q,1),q["code_bytes"],q["mode"],q["method"],q["width"])
 ss={m:slots(keys,m)for m in (DUAL,COMPACT,RAW)}
 for width in widths:
  r=sparse_rows(quantized(rf,width));c=sparse_rows(quantized(cf,width))
  if prev==(r,c):duplicate+=1;continue
  prev=(r,c)
  for mode,sl in ss.items():
   rows=tuple((c if k else r)[j]for j,k in sl);t0=perf_counter();m0=Model(keys,mode,MKN,rows);plain=m0.plain();code_time+=perf_counter()-t0
   for method in (MKN,ABS,WB):
    t0=perf_counter();m=Model(keys,mode,method,rows)
    z=plain[:5]+bytes((method,))+plain[6:]
    cp=min((b"\0"+z,b"\1"+zlib.compress(z,9)),key=lambda x:(len(x),x));code_time+=perf_counter()-t0
    if len(cp)>args.cap:overcap+=1;continue
    try:
     t0=perf_counter();score=N.score(m,lv,len(cp));score_time+=perf_counter()-t0
    except Unresolved as e:
     failures.append(dict(mode=mode,method=method,width=width,reason=str(e)));continue
    a,b=score["paid_ticks"];cand.append(dict(mode=mode,method=method,width=width,code_bytes=len(cp),raw=score["raw_bits_interval"],paid=score["paid_bits_interval"],paid_ticks=[a,b],raw_ticks=list(score["raw_ticks"]),ticks=score["ticks"],score_seconds=score["full_seconds"]))
  if cand:
   best=min(cand,key=orderkey)
   print("CAL_WIDTH",width,"admitted",len(cand),"overcap",overcap,"robust_best",best,flush=True)
 if not cand:raise Unresolved("no matched-cap source calibration law")
 # Minimize certified upper (robust if intervals overlap). Refit only
 # the selected structural configuration; if compression exceeds the
 # same cap, proceed in frozen calibration order, never by full FIT NLL.
 order=sorted(cand,key=orderkey)
 calibration_seconds=perf_counter()-calstart
 refitstart=perf_counter();refit_rejections=[];selected=None
 for q in order:
  m=from_counts(keys,q["mode"],q["method"],ra,ca,q["width"]);cp=m.wire()
  if len(cp)>args.cap:refit_rejections.append(dict(config=q,actual_bytes=len(cp)));continue
  m2=Model.read(cp)
  if m2!=m:raise ValueError("actual full MKN decoded law")
  selected=q;break
 if selected is None:raise Unresolved("no calibration-selected full refit fits actual cap")
 refit_seconds=perf_counter()-refitstart;score=N.score(m2,lh,len(cp));Path(args.out+".bin").write_bytes(cp)
 gstart=perf_counter();fg,fi=fng_graph(keys,stored,eta);old=N.score_graph(fg,fi,lh,len(cp0));calrows=fng_calibration_rows(keys,stored,ra,rf);oldcal=None
 if calrows is not None:
  c=fngwire(calrows,True);c=c if not eta else cpwire(c,eta);g,i=fng_graph(keys,calrows,eta);oldcal=N.score_graph(g,i,lv,len(c));oldcal["code_bytes"]=len(c)
 old_seconds=perf_counter()-gstart
 robust_lower=min(objective(q,0)for q in cand)
 a,b=score["raw_bits_interval"];x,y=old["raw_bits_interval"];p0,p1=score["paid_bits_interval"];q0,q1=old["paid_bits_interval"]
 out={"scope":"FIT-only tail complete-story calibration; fixed context dictionary selected on all source (not independent), earlier raw/continuation counts exclude tail; full selected configuration refit; actual physical CP cap; finite menu not global optimum; no official validation",
 "source_bytes":len(raw),"source_docs":len(offsets)-1,"source_sha256":meta["sha"],"context_cp_sha256":hashlib.sha256(cp0).hexdigest(),"context_count":len(keys),"cap_bytes":args.cap,
 "fit_docs":fit_docs,"fit_bytes":offsets[fit_docs],"calibration_docs":len(offsets)-1-fit_docs,"calibration_bytes":len(raw)-offsets[fit_docs],"counts":counts,
 "mode_meaning":{"0":"dual direct raw, nearest selected suffix continuation; unigram continuation","1":"compact leaf raw/internal continuation","2":"all-raw interpolated control"},
 "method_meaning":{"0":"modified KN count-of-counts; pooled same type fallback then Witten-Bell","1":"single absolute discount; same fallback","2":"Witten-Bell"},
 "calibration_menu":cand,"calibration_overcap":overcap,"identical_width_tables_skipped":duplicate,"unresolved":failures,"calibration_criterion":args.criterion,"calibration_robust_lower_bits":float(robust_lower),"selected":selected,"full_refit_cap_rejections":refit_rejections,
 "final":{"code_bytes":len(cp),"sha256":hashlib.sha256(cp).hexdigest(),"score":score,"bpb_interval":[a/len(raw),b/len(raw)],"paid_bpb_interval":[p0/len(raw),p1/len(raw)]},
 "existing_fng_full":old,"existing_fng_same_tail_refit":oldcal,
 "gain_vs_existing_fng_bits_interval":[x-b,y-a],"paid_gain_vs_existing_fng_bits_interval":[q0-p1,q1-p0],
 "timings":{"counts":counts["full_seconds"],"calibration_all":calibration_seconds,"calibration_code":code_time,"calibration_score":score_time,"full_refit":refit_seconds,"full_score":score["full_seconds"],"existing_fng_comparison":old_seconds,"total":perf_counter()-t},
 "peak_RSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"note":"additional work given same already source-selected dictionary; for from-scratch total include common dictionary acquisition cost"}
 Path(args.out+".json").write_text(json.dumps(out,indent=2))
 print("FINAL",json.dumps({k:v for k,v in out.items()if k not in ("calibration_menu","existing_fng_full","existing_fng_same_tail_refit","full_refit_cap_rejections")}),flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("lib");p.add_argument("--raw",default="phase96_tinystories_train.raw");p.add_argument("--metadata",default="phase96_tinystories_train_meta.json");p.add_argument("--offsets",default="phase96_doc_offsets.bin");p.add_argument("--context-cp",default="phase96_smoothed_selected.bin");p.add_argument("--memory",type=int,required=True);p.add_argument("--cap",type=int,required=True);p.add_argument("--calibration-bytes",type=int,required=True);p.add_argument("--criterion",choices=("raw","paid","scaled_paid"),default="raw");p.add_argument("--out",default="phase99_mkn_selected");run(p.parse_args())

