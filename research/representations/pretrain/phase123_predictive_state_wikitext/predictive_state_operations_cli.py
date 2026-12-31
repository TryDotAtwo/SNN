"""Root-only source runner for PST1. No validation/test reader.
Actual source identity, full wall/AS contract, strict decoded epoch commits,
resource-partial fallback, lawful operation-off and compact identity CPs.
"""
from time import perf_counter
START=perf_counter()
from pathlib import Path
from hashlib import sha256
import argparse,json,os,resource,math,sys,struct

def digest(b):return sha256(b).hexdigest()
def atomic(path,body):
 p=Path(path);tmp=p.with_name(p.name+".tmp."+str(os.getpid()))
 try:
  with tmp.open("wb")as f:f.write(body);f.flush();os.fsync(f.fileno())
  os.replace(tmp,p)
 finally:
  if tmp.exists():tmp.unlink()
def atomic_json(path,obj):atomic(path,(json.dumps(obj,indent=2,sort_keys=True)+"\n").encode())
def limit_as(requested):
 if type(requested)is not int or requested<1:raise ValueError("actual positive process AS bytes")
 soft,hard=resource.getrlimit(resource.RLIMIT_AS)
 v=min([requested]+[x for x in (soft,hard)if x!=resource.RLIM_INFINITY])
 resource.setrlimit(resource.RLIMIT_AS,(v,hard));return v
def nowusage():
 z=resource.getrusage(resource.RUSAGE_SELF)
 return dict(user_seconds=z.ru_utime,system_seconds=z.ru_stime,peak_rss_kib=z.ru_maxrss)
def load_source(a):
 raw=Path(a.raw).read_bytes();D=json.loads(Path(a.metadata).read_text());O=tuple(D["offsets"]);sha=digest(raw)
 expected=D.get("sha256",D.get("sha"))
 if type(expected)is not str or expected!=sha:raise ValueError("actual frozen raw source SHA256 required")
 if not O or any(type(x)is not int for x in O)or O[0]!=0 or O[-1]!=len(raw)or any(x>y for x,y in zip(O,O[1:])):raise ValueError("actual source document offsets")
 if "bytes"in D and int(D["bytes"])!=len(raw)or "docs"in D and int(D["docs"])!=len(O)-1:raise ValueError("actual source metadata extent")
 # Ignore other metadata such as task/evaluator labels entirely.
 return raw,O,dict(sha256=sha,bytes=len(raw),docs=len(O)-1)
def fit(a):
 if not math.isfinite(a.seconds)or a.seconds<=0 or a.work is not None and a.work<1 or a.records is not None and a.records<1 or a.cp_cap is not None and a.cp_cap<1:raise ValueError("declared source resource budget")
 aslim=limit_as(a.as_limit);deadline=START+a.seconds
 # Only import scientific source modules after actual process cap.
 from predictive_state_operations import Model,Tape,Work,Refused
 from pst_compact_acquire_v2 import acquire_compact as acquire
 from frozen_context_native import Unresolved
 import_seconds=perf_counter()-START
 t=perf_counter();base=Path(a.base).read_bytes();old=Model(base)if a.inc is None else Model.read(Path(a.inc).read_bytes())
 if old.base!=base:raise ValueError("incumbent exact base CP identity")
 first=old.wire();initial_sha=digest(first)
 if a.cp_cap is not None and len(first)>a.cp_cap:raise Refused("initial CP exceeds hard physical cap")
 try:raw,O,source=load_source(a)
 except MemoryError:
  # No source result, explicitly unverified source; preserve only input
  # CP after standalone decoder admission if that fits.
  from frozen_context_native import ExactFrozen
  ExactFrozen(base)
  out=str(a.out);atomic(out+".bin",first);z=dict(scope="input CP fallback only; source not read/verified",status="raw source AS refusal",cp_bytes=len(first),cp_sha256=initial_sha,
   base_cp_sha256=digest(base),strict_epochs=0,actual_as_limit_bytes=aslim,elapsed_seconds_before_final_report=perf_counter()-START,**nowusage())
  atomic_json(out+".json",z);return z
 source_read_s=perf_counter()-t;binding="fresh neutral head on supplied source-trained base (base learning charged externally)"
 if a.inc is not None:
  binding="incremental external incumbent; prior training cost/source not assumed"
  if a.inc_metadata is not None:
   Z=json.loads(Path(a.inc_metadata).read_text());S=Z.get("source",{});h=S.get("sha256")
   if h!=source["sha256"]or Z.get("cp_sha256")!=initial_sha:raise ValueError("resume incumbent source/CP binding")
   binding="verified same-source incumbent resume; prior cost separately reported"
 # Actual AS authoritative. Named work/record caps are optional caller
 # constraints, not invented throughput/allocator conversion. Infinity
 # means this named guard absent, actual seconds/AS still enforced.
 W=None;T=None;status="source preparation pending";current=old;current_wire=first;epochs=[];epoch_reports=[];intermediate_count=0;pending_info=None;pending_model=None;pending_wire=None;prep={};identity={};last_outer=None
 bits=(8*max(1,len(raw))).bit_length()+8;scale=1<<bits
 accum_lo=accum_hi=accum_fee=0
 out=str(a.out)
 atomic(out+".bin",first);persisted_sha=initial_sha
 def commit_pending():
  nonlocal current,current_wire,pending_info,pending_model,pending_wire,accum_lo,accum_hi,accum_fee
  if pending_info is None:return False
  I=pending_info;z=pending_wire
  if I["bits"]!=bits or I["fee"]!=8*scale*(len(z)-len(current_wire))or I["raw_lo"]-I["fee"]!=I["paid_lo"]or I["paid_lo"]<=0 or I["raw_hi"]<I["raw_lo"]:raise AssertionError("actual strict source epoch")
  accum_lo+=I["raw_lo"];accum_hi+=I["raw_hi"];accum_fee+=I["fee"]
  current=pending_model;current_wire=z
  epochs.append(dict(epoch=len(epochs)+1,cp_bytes=len(z),cp_sha256=digest(z),**I))
  pending_info=pending_model=pending_wire=None
  return True
 def progress(model,info):
  nonlocal pending_info,pending_model,pending_wire,intermediate_count,persisted_sha
  I=dict(info);z=I.pop("_wire")
  if model.base!=base or type(z)is not bytes:raise AssertionError("actual portable callback")
  if I["bits"]!=bits or I["fee"]!=8*scale*(len(z)-len(current_wire))or I["raw_lo"]-I["fee"]!=I["paid_lo"]or I["paid_lo"]<=0:raise AssertionError("actual callback objective")
  if pending_info is not None and I["paid_lo"]<=pending_info["paid_lo"]:raise AssertionError("strict alternative improvement within epoch")
  # Write exact verified CP once, atomically. All alternatives relative
  # current epoch old model; only final strict winner committed in sum.
  pending_info=I;pending_model=model;pending_wire=z;intermediate_count+=1
  atomic(out+".bin",z);persisted_sha=digest(z)
  P=dict(event="verified_strict_source_incumbent",epoch=len(epochs)+1,source_sha256=source["sha256"],cp_bytes=len(z),cp_sha256=persisted_sha,elapsed_seconds=perf_counter()-START,**I)
  atomic_json(out+".partial.json",P);print(json.dumps(P,separators=(",",":")),flush=True)
 try:
  left=deadline-perf_counter()
  if left<=0:raise Refused("whole source budget used before tape")
  W=Work(math.inf if a.work is None else a.work,math.inf if a.records is None else a.records,left)
  t=perf_counter();T=Tape.from_raw(base,raw,O,W);prep["raw_public_tape_seconds"]=perf_counter()-t
  prep["unique_base_atoms"]=len(T.P);del raw
  while True:
   W.charge(0,kind="epoch_admission");t=perf_counter();before=W.n;pending_info=pending_model=pending_wire=None
   winner,R=acquire(T,current,W,denominator_caps=a.denominator_cap,cp_cap=a.cp_cap,progress=progress)
   last_outer=dict(R,epoch_wall_seconds=perf_counter()-t,epoch_named_work=W.n-before);epoch_reports.append(last_outer)
   if winner is not None:
    if pending_model is not winner:raise AssertionError("actual verified winner callback")
    commit_pending()
   elif pending_model is not None:raise AssertionError("lost verified candidate")
   if R["status"].startswith("resource"):
    status=R["status"];break
   if winner is None:
    status="no strict improvement in completed offered source menu; unoffered joint states/guards/rates unresolved";break
   # No arbitrary epoch limit; certified paid source strictly improves.
   # Finite declared wall/AS/work and positive strict code objective.
 except (Refused,Unresolved,MemoryError)as e:
  # Last fully decoded/replayed callback (if any) is valid even if
  # remaining candidates/epoch setup refuse. Never use partial model.
  commit_pending();status="resource partial: "+type(e).__name__+": "+str(e)
 # Finalization preserves actual CP even after soft deadline.
 if pending_info is not None:raise AssertionError("uncommitted verified source result")
 if accum_fee!=8*scale*(len(current_wire)-len(first)):raise AssertionError("exact cumulative physical fee")
 t=perf_counter()
 if persisted_sha!=digest(current_wire)or not Path(out+".bin").exists():atomic(out+".bin",current_wire)
 # Lawful same-row operation-off intervention. Reset0 + identity maps
 # means only learned row0 reachable. Full row bank and compact exact
 # equivalent both actual CPs, not an independently optimized COPY
 # baseline. No repurposed hidden state labels.
 try:
  off=current.identity_arm(False);compact=current.identity_arm(True);u=off.wire();v=compact.wire();U=Model.read(u);V=Model.read(v)
  if U.base!=V.base or U.rows[0]!=V.rows[0]or U.ops!=(tuple(range(U.K)),)or V.ops!=((0,),)or U.dispatch or V.dispatch:raise AssertionError("actual identity CP equivalence")
  # Structural exact law proof, no redundant source replay: identity
  # action leaves state0, same base/readout0, identical all histories.
  atomic(out+".operation_off.bin",u);atomic(out+".identity.bin",v)
  identity=dict(scope="all learned state actions disabled, default identity, reset0; same learned row0, other rows unreachable. Full-row and compact CP exact same law. Strong independently optimized causal COPY baseline separate.",
    operation_off_cp_bytes=len(u),operation_off_cp_sha256=digest(u),identity_cp_bytes=len(v),identity_cp_sha256=digest(v),
    source_score_status="not separately scored by default")
  if a.score_identity and T is not None and W is not None:
   try:
    lo,hi=T.score(current,compact,bits,W);fee=8*scale*(len(v)-len(current_wire))
    identity.update(source_score_status="actual full source relative final PST",raw_gain_lo=lo,raw_gain_hi=hi,fee=fee,paid_gain_lo=lo-fee,paid_gain_hi=hi-fee,bits=bits,relative_initial_raw_gain_lo=accum_lo+lo,relative_initial_raw_gain_hi=accum_hi+hi)
   except (Refused,Unresolved,MemoryError)as e:identity["source_score_status"]="resource refused; exact identity CP retained: "+str(e)
 except MemoryError:identity=dict(scope="operation-off optional finalization",status="AS refused; final verified PST CP retained")
 finalization_seconds=perf_counter()-t
 wall=perf_counter()-START
 report=dict(scope="source-only joint predictive-state operation learning, ordinary raw byte law; strict actual all-use code-paid epochs; finite offered structures/rates not global optimum",
  source=source,source_binding=binding,base_cp_bytes=len(base),base_cp_sha256=digest(base),initial_cp_bytes=len(first),initial_cp_sha256=initial_sha,
  cp_bytes=len(current_wire),cp_sha256=digest(current_wire),states=current.K,library_maps=len(current.ops),guards=len(current.dispatch),
  status=status,strict_epochs=len(epochs),verified_alternative_callbacks=intermediate_count,epochs=epochs,epoch_reports=epoch_reports,last_offer=last_outer,
  bits=bits,raw_gain_ticks_lo=accum_lo,raw_gain_ticks_hi=accum_hi,fee_ticks=accum_fee,paid_gain_ticks_lo=accum_lo-accum_fee,paid_gain_ticks_hi=accum_hi-accum_fee,
  raw_gain_bits_display_lo=accum_lo/scale,paid_gain_bits_display_lo=(accum_lo-accum_fee)/scale,
  identity=identity,actual_as_limit_bytes=aslim,seconds_contract=a.seconds,soft_deadline_overrun=max(0,wall-a.seconds),
  named_work_contract=a.work,named_records_contract=a.records,physical_cp_cap=a.cp_cap,denominator_cap_offers=a.denominator_cap,
  named_work=None if W is None else W.n,peak_named_records=None if W is None else W.peak,named_work_by_kind=None if W is None else dict(W.stats),
  import_as_setup_seconds=import_seconds,source_read_sha_seconds=source_read_s,preparation=prep,finalization_seconds=finalization_seconds,
  elapsed_seconds_before_final_report=wall,**nowusage())
 atomic_json(out+".json",report)
 return report

def main():
 p=argparse.ArgumentParser();S=p.add_subparsers(dest="cmd",required=True);a=S.add_parser("fit")
 for k in ("raw","metadata","base","out"):a.add_argument("--"+k,required=True)
 a.add_argument("--inc");a.add_argument("--inc-metadata");a.add_argument("--seconds",type=float,required=True);a.add_argument("--as-limit",type=int,required=True)
 a.add_argument("--work",type=int);a.add_argument("--records",type=int);a.add_argument("--cp-cap",type=int)
 a.add_argument("--denominator-cap",type=int,action="append");a.add_argument("--score-identity",action="store_true")
 x=p.parse_args()
 if x.inc_metadata and not x.inc:raise ValueError("inc metadata only with actual incumbent")
 print(json.dumps(fit(x),separators=(",",":")),flush=True)
if __name__=="__main__":main()

