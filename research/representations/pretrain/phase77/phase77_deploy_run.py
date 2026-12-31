"""Actual free-running online model; reads external prompt packet ONLY.
Gold/evaluator lives separately. No history repair, no reset of stream.
"""
from semantic_online_generation import *
from phase74_context_router import ContextRoute
from mixed_frame_phase73_model import NL
from mixed_frame_phase73_score import h,avail
from time import perf_counter
import json,resource

def exact_replay(M,raw,mem,seconds):
 E=ExactFilter(M.base,M.gate,mem,seconds);F0=FrameTracker(M)
 for c in raw:E.launch(F0.law);E.observe(c);F0.append(c)
 assert E.raw==raw;return E

def main(manifest):
 t=perf_counter();J=json.load(open(manifest));assert J['test_not_generated'];# immutable source package
 for f,s in J['source_sha'].items():assert h(Path(f).read_bytes())==s,(f,s)
 V=Path('phase77_deploy_prompts.json').read_bytes();M0=json.load(open('phase77_deploy_meta.json'));assert h(V)==M0['prompts_sha'];P=[bytes.fromhex(x)for x in json.loads(V)];W=Path(J['model']['path']).read_bytes();assert h(W)==J['model']['sha'];M=ContextRoute.read(W);d,cap,K,a,b=parse_base(M.base);mem=min(J['memory'],avail());budget=J['seconds'];deadline=t+budget;longest=K
 # Pure model-only preflight with each externally supplied prompt, no gold.
 for q in P:
  T=FrameTracker(M)
  for c in q+b'\n':T.append(c)
  longest=max(longest,max((len(w)for w,p in T.law),default=0))
 for Q in M.frame.decoded_modules:
  if isinstance(Q,NL):longest=max(longest,max(map(len,Q.A)))
 horizon=sum(len(q)+1 for q in P)+len(P)*longest;u=perf_counter();G=OnlineGen('./libsemantic_online_generation.so',M.base,M.gate,horizon,mem);T=FrameTracker(M);E=None;records=[];external_s=0.;generate_s=0.;fallback_s=0.;cert=0;fallback=0;exact_refusal=0;stop=None;generated=0;external=0;attempt=0
 for i,q in enumerate(P):
  if perf_counter()>=deadline:stop='overall source-derived time budget';break
  s=perf_counter();E=None
  try:
   for c in q+b'\n':G.launch(T.law);G.observe(c);T.append(c);external+=1
  except Unresolved as e:stop='external observation resource refusal';break
  external_s+=perf_counter()-s;cap0=max(K,max((len(w)for w,p in T.law),default=0));assert cap0<=longest,(cap0,longest);B=bytearray();attempt+=1;status='cap';s=perf_counter()
  for _ in range(cap0):
   if perf_counter()>=deadline:status='time';break
   try:G.launch(T.law);c=G.greedy()
   except Unresolved:status='native resource refusal';break
   if c<0:
    q0=perf_counter()
    try:
     if E is None:E=exact_replay(M,T.raw,min(mem,avail()),max(0,deadline-perf_counter()))
     E.launch(T.law);Z=E.weights();c=max(range(256),key=lambda x:(Z[x],-x));fallback+=1
    except (Unresolved,MemoryError,RecursionError):exact_refusal+=1;status='exact fallback unresolved';fallback_s+=perf_counter()-q0;break
    fallback_s+=perf_counter()-q0
   else:cert+=1;E=None
   try:
    G.observe(c);T.append(c);B.append(c);generated+=1
    if E is not None:E.observe(c)
   except Unresolved:status='native/precise update refusal';break
   if B.endswith(b'\n\n'):status='terminated';break
  generate_s+=perf_counter()-s;records.append(dict(index=i,output=bytes(B).hex(),status=status,model_only_cap=cap0));
  if status!='terminated':stop=status;break
  if (i+1)%100==0:print('deployed',i+1,'generated',generated,'elapsed',perf_counter()-t,flush=True)
 # Gold never read by this process.
 X=G.stats();G.close();z=json.dumps(records);Path('phase77_deploy_answers.json').write_text(z);A=dict(scope='actual continuous free-running source-frozen model; externally provided prompts; no reset/gold/repair; no test-driven tuning',prompts_sha=h(V),answers_sha=h(z.encode()),model_sha=h(W),offered=len(P),attempted=attempt,terminated=sum(r['status']=='terminated'for r in records),generated_bytes=generated,external_bytes=external,stream_sha=h(T.raw),native_runtime=X,online_dispatch_calls=T.calls,online_dispatch_active=T.active,interval_certified_bytes=cert,exact_fallback_bytes=fallback,exact_refusals=exact_refusal,stop=stop,unattempted=len(P)-attempt,preflight_seconds=u-t,external_observe_seconds=external_s,generation_seconds=generate_s,exact_fallback_seconds=fallback_s,total_seconds=perf_counter()-t,generated_bytes_per_second=generated/generate_s if generate_s else None,full_output_bytes_per_second=generated/(perf_counter()-t),horizon=horizon,preflight_longest_model_cap=longest,memory_budget=mem,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,time_budget=budget);Path('phase77_deploy_run_result.json').write_text(json.dumps(A,indent=2));print(A,flush=True)
if __name__=='__main__':main(sys.argv[1])
