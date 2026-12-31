"""Read-only prospective evaluation of frozen PCFG checkpoints.
Exact semantics via lazy output DAG; optional input-only nearest fallback.
"""
from pathlib import Path
from collections import Counter
from pcfg_protocol import pairs,digest
from nominal_grammar import read
from rope_slice import LazyNominal
from scan_protocol import Nearest
import argparse,time,json,resource,subprocess

def eval_all(src,tgt,out,nearest_seconds,backend):
 out=Path(out);subprocess.run(['sha256sum','-c',str(out/'FROZEN.sha256')],check=True)
 data=pairs(src,tgt);models={};V=None
 for n in ('raw','orbit','orbit_copy','copy_only','nominal'):
  v,G=read((out/(n+'.ngp')).read_bytes());assert V is None or V==v;V=v;models[n]=G
 I={t:i for i,t in enumerate(V)};cases=[]
 for x,y in data:
  x0=tuple(I[t]for t in x)if all(t in I for t in x)else None
  y0=tuple(I[t]for t in y)if all(t in I for t in y)else None
  cases.append((x0,y0))
 R={};nominal_classes=[];nominal_lens=[]
 def classify(z,y):
  if z is None:return 'none'
  if y is None:return 'wrong'
  return 'exact' if z==y else 'wrong'
 def measure(n,fn,rope=False):
  t=time.perf_counter();c=Counter();length=0;largest=0;classes=[]
  for x,y in cases:
   z=None if x is None else fn(x)
   if z is None:q='none';m=0
   elif rope:q='exact' if y is not None and z.equals(y) else 'wrong';m=z.n
   else:q=classify(z,y);m=len(z)
   c[q]+=1;length+=m;largest=max(largest,m);classes.append(q)
  R[n]=dict(c,semantic_comparison_seconds=time.perf_counter()-t,emitted_token_length_sum=length,max_emitted_length=largest,full_rows=len(cases))
  print(n,R[n],flush=True)
  return classes
 for n in ('raw','orbit','orbit_copy','copy_only'):measure(n,models[n].decode)
 O=models['orbit'].O
 measure('raw_mobile_copy',lambda x:tuple(t for t in x if t in O.mobile))
 # Output length is derived without target; equality only uses target in evaluator.
 t=time.perf_counter();H=LazyNominal(models['nominal']);R['lazy_prep_sec']=time.perf_counter()-t
 nominal_classes=measure('nominal',H.decode,True)
 # Same nearest policy computed once per canonical input, reused by fallback.
 t=time.perf_counter()
 if backend=='native':
  from native_nearest import NativeNearest
  N=NativeNearest(models['orbit'].L)
 else:N=Nearest(models['orbit'].L)
 prep=time.perf_counter()-t;deadline=t+nearest_seconds
 cache={};cls=[];Ncount=Counter();Fcount=Counter();done=0
 for j,(x,y) in enumerate(cases):
  if time.perf_counter()>=deadline:break
  if x is None:z=None
  else:
   a,names,_=O.input(x)
   if a not in cache:cache[a]=N.decode(a)
   z=cache[a]
   if z is not None and not any(q>=O.base+len(names)for q in z):z=O.expand(z,names)
   else:z=None
  c=classify(z,y);Ncount[c]+=1
  f=c if nominal_classes[j]=='none' else nominal_classes[j];Fcount[f]+=1
  done+=1
 dt=time.perf_counter()-t
 if done==len(cases):
  R['orbit_nearest']=dict(Ncount,seconds_including_prep=dt,full_rows=done)
  R['nominal_then_orbit_nearest']=dict(Fcount,combined_scan_seconds=R['nominal']['semantic_comparison_seconds']+dt,full_rows=done,storage_bytes=sum((out/(n+'.ngp')).stat().st_size for n in ('nominal','orbit')))
 else:
  R['orbit_nearest']=dict(status='unresolved_resource',rows_completed=done,full_rows=len(cases),seconds_including_prep=dt)
  R['nominal_then_orbit_nearest']=dict(status='unresolved_resource',rows_completed=done,full_rows=len(cases),seconds_including_prep=dt)
 R['nearest_prep_seconds']=prep;R['nearest_backend']=backend
 if backend=='native':R['nearest_native_ledger']=N.ledger()
 R['canonical_orbit_overlap_rows']=sum(x is not None and O.input(x)[0] in models['orbit'].L for x,y in cases)
 R['canonical_orbit_unique_known_inputs']=len({O.input(x)[0] for x,y in cases if x is not None})
 R['canonical_orbit_overlap_unique']=len({O.input(x)[0] for x,y in cases if x is not None}&set(models['orbit'].L))
 R.update(rows=len(cases),unique_raw_input=len({x for x,y in data}),train_overlap=len({x for x,y in cases if x is not None}&set(models['raw'].L)),oov_input_rows=sum(x is None for x,y in cases),oov_output_rows=sum(y is None for x,y in cases),test_src_sha256=digest(src),test_tgt_sha256=digest(tgt),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,timing_scope='semantic comparison; lazy nominal output length from model, exact symbol iteration for equal-length candidate, wrong length need not materialize; not full output token throughput')
 (out/'eval2.json').write_text(json.dumps(R,indent=2));print(json.dumps(R),flush=True)
 subprocess.run(['sha256sum','-c',str(out/'FROZEN.sha256')],check=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('src');p.add_argument('tgt');p.add_argument('out');p.add_argument('--nearest-seconds',type=float,required=True);p.add_argument('--nearest-backend',choices=('native','python'),required=True);a=p.parse_args();eval_all(a.src,a.tgt,a.out,a.nearest_seconds,a.nearest_backend)
