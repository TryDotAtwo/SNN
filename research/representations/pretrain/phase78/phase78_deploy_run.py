from semantic_online_barrier import *
from phase78_tracker import PreviewTracker,BarrierExactFilter
from phase78_barrier_model import BarrierModel
from phase74_context_router import ContextRoute
from mixed_frame_phase73_model import NL
from mixed_frame_phase73_score import h,avail
from semantic_prefix_cuts import mulr,ep
from time import perf_counter
import json,resource

def exact_replay(M,raw,mem,seconds):
 E=BarrierExactFilter(M.base,M.gate,mem,seconds);T=PreviewTracker(M)
 for c in raw:E.launch(T.law);p=T.preview(c);E.observe(c,T.barrier(p));T.commit(c,p)
 assert E.raw==raw;return E

def majority(G,M,L,cap):
 A,T=G.mass();q=divr(A,T);half=(1<<63,-64)
 for w,p in L:
  if len(w)>cap or not w.endswith(b'\n\n')or b'\n\n'in w[:-2] or len(w)>2 and w[-3]==10:continue
  a=F(M.gate[1],sum(M.gate))*p;r=mulr(q,(ep(a,False),ep(a,True)))
  if cmp(r[0],half)>0:return w
 return None

def main(manifest,arm):
 t=perf_counter();J=json.load(open(manifest));assert J['test_not_generated'] and arm in J['models'];
 for f,s in J['runtime_sha'].items():assert h(Path(f).read_bytes())==s,(f,s)
 V=Path('phase78_deploy_prompts.json').read_bytes();M0=json.load(open('phase78_deploy_meta.json'));assert h(V)==M0['prompts_sha'];P=[bytes.fromhex(x)for x in json.loads(V)];r=J['models'][arm];W=Path(r['path']).read_bytes();assert h(W)==r['sha'];M=BarrierModel.read(W)if W[:4]==b'BRS1'else ContextRoute.read(W);d,cap,K,a,b=parse_base(M.base);mem=min(J['memory'],avail());budget=J['seconds'];deadline=t+budget;longest=K
 for q in P:
  T=PreviewTracker(M)
  for c in q+b'\n':T.append(c)
  longest=max(longest,max((len(w)for w,p in T.law),default=0))
  if perf_counter()>=deadline:raise Unresolved('model-only preflight budget')
 for Q in M.frame.decoded_modules:
  if isinstance(Q,NL):longest=max(longest,max(map(len,Q.A)))
 horizon=sum(len(q)+1 for q in P)+len(P)*longest;u=perf_counter();G=OnlineBarrier('./libsemantic_online_barrier.so',M.base,M.gate,horizon,mem);T=PreviewTracker(M);E=None;records=[];external_s=0.;generate_s=0.;fallback_s=0.;cert=fast=words=fallback=exact_refusal=hit_count=0;stop=None;generated=external=attempt=0
 for i,q in enumerate(P):
  if perf_counter()>=deadline:stop='overall source-derived time budget';break
  s=perf_counter();E=None
  try:
   for c in q+b'\n':
    p=T.preview(c);x=T.barrier(p);G.launch(T.law);G.observe(c,x);T.commit(c,p);external+=1;hit_count+=x
  except (Unresolved,MemoryError,RecursionError):stop='external observation resource refusal';external_s+=perf_counter()-s;break
  external_s+=perf_counter()-s;cap0=max(K,max((len(w)for w,p in T.law),default=0));B=bytearray();attempt+=1;status='cap';s=perf_counter()
  if cap0>longest:status='model-only horizon refusal';records.append(dict(index=i,output='',status=status,model_only_cap=cap0));stop=status;break
  w=majority(G,M,T.law,cap0);at=0
  if w is not None:words+=1
  for _ in range(cap0):
   if perf_counter()>=deadline:status='time';break
   try:G.launch(T.law);c=w[at]if w is not None and at<len(w) else G.greedy()
   except (Unresolved,MemoryError,RecursionError):status='native resource refusal';break
   if w is not None and at<len(w):kind='word';at+=1;E=None
   elif c<0:
    q0=perf_counter()
    try:
     if E is None:E=exact_replay(M,T.raw,min(mem,avail()),max(0,deadline-perf_counter()))
     E.launch(T.law);Z=E.weights();c=max(range(256),key=lambda x:(Z[x],-x));kind='fallback'
    except (Unresolved,MemoryError,RecursionError):exact_refusal+=1;status='exact fallback unresolved';fallback_s+=perf_counter()-q0;break
    fallback_s+=perf_counter()-q0
   else:kind='byte';E=None
   try:
    p=T.preview(c);x=T.barrier(p);G.observe(c,x);T.commit(c,p);B.append(c);generated+=1;hit_count+=x
    if kind=='word':fast+=1
    elif kind=='byte':cert+=1
    else:fallback+=1
    if E is not None:E.observe(c,x)
   except (Unresolved,MemoryError,RecursionError):status='native/precise update refusal';break
   if B.endswith(b'\n\n'):status='terminated';break
  generate_s+=perf_counter()-s;records.append(dict(index=i,output=bytes(B).hex(),status=status,model_only_cap=cap0));
  if status!='terminated':stop=status;break
  if (i+1)%100==0:print(arm,'deployed',i+1,'generated',generated,'elapsed',perf_counter()-t,flush=True)
 X=G.stats();G.close();z=json.dumps(records);Path('phase78_deploy_'+arm+'_answers.json').write_text(z);A=dict(scope='actual continuous free-running paired deployment, own histories; no gold or reset',arm=arm,prompts_sha=h(V),answers_sha=h(z.encode()),model_sha=h(W),offered=len(P),attempted=attempt,terminated=sum(r['status']=='terminated'for r in records),generated_bytes=generated,external_bytes=external,stream_sha=h(T.raw),native_runtime=X,online_dispatch_calls=T.calls,online_dispatch_active=T.active,barrier_hits=hit_count,whole_word_certificates=words,whole_word_certified_bytes=fast,interval_certified_bytewise=cert,exact_fallback_bytes=fallback,exact_refusals=exact_refusal,stop=stop,unattempted=len(P)-attempt,preflight_seconds=u-t,external_observe_seconds=external_s,generation_seconds=generate_s,exact_fallback_seconds=fallback_s,total_seconds=perf_counter()-t,generated_bytes_per_second=generated/generate_s if generate_s else None,full_output_bytes_per_second=generated/(perf_counter()-t),horizon=horizon,preflight_longest_model_cap=longest,memory_budget=mem,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,time_budget=budget);Path('phase78_deploy_'+arm+'_run_result.json').write_text(json.dumps(A,indent=2));print(A,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
