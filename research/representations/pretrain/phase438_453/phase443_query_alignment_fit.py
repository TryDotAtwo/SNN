"""Actual finite-source discrete coherent query pointer rates. Native
positive rank-one/permutation likelihood encloses every offered point.
Numerical bounded scalar search only proposes rational rates with
actual source-count denominators; complete physical code paid before
admission. Same independent reset control, no answer or DEV access.
"""
from pathlib import Path
from fractions import Fraction as F
from recovered_source_base import dy,u
from phase402_raw_observer_panel import blob
from directed_source_score import ticks
from scipy.optimize import minimize_scalar
import hashlib,json,time,subprocess,sys,resource

def main(sec):
 t=time.monotonic();p='phase441_query_alignment.private.bin';meta=json.loads(Path('phase441_natural_query_alignment_source.json').read_text());N=meta['query_events'];M=N-meta['frames'];S=1<<24;sha=hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha==meta['tape_sha256'];avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024;cache={};best=None
 def run(l,e):
  nonlocal best
  l,e=F(l),F(e);assert 0<=l<1 and 0<=e<=1
  if not l:e=F(0)
  if (l,e)in cache:return cache[l,e]
  if time.monotonic()-t>=sec:raise TimeoutError('actual source wall')
  R=subprocess.run(['./causal_pointer_alignment',p,str(l.numerator),str(l.denominator),str(e.numerator),str(e.denominator),'auto',str(2**64-1),str(avail),str(max(1,sec-(time.monotonic()-t)))],capture_output=True,text=True,check=True);x=json.loads(R.stdout.splitlines()[-1]);assert x['complete']and x['completed_frames']==meta['frames'];a=ticks(dy(x['lo_m'],x['lo_e']),24)[0]/S;b=ticks(dy(x['hi_m'],x['hi_e']),24)[1]/S
  w=b'HQP1'+u(l.numerator)+u(l.denominator)+u(e.numerator)+u(e.denominator)if l else b'';fee=8*len(blob(w))if w else 0
  r=dict(lam=[l.numerator,l.denominator],eta=[e.numerator,e.denominator],raw=[a,b],paid=[a-fee,b-fee],code_bytes=len(w),fee_bits=fee,native_seconds=x['seconds'],native_work=x['work'],sparse_fields=x['sparse_fields'],dense_fields=x['dense_fields']);cache[l,e]=(r,w)
  if best is None or r['paid'][0]>best[0]['paid'][0]:best=(r,w)
  print(json.dumps(r),flush=True);return r,w
 l0=F(*meta['independent_best_rate']);e0=F(*meta['greedy_eta']);lg=F(*meta['greedy_lambda']);run(0,0);d=run(l0,0);run(lg,e0);run(l0,e0)
 stop=None;rounds=0
 try:
  # Actual independent-lambda and actual source run-retention are the
  # two starting structures. Adapt coordinate from best paid/raw actual
  # neighbor; no arbitrary parameter grid. All finite points exact.
  l,e=l0,e0
  while True:
   rounds+=1;old=max(cache.values(),key=lambda q:q[0]['raw'][0])[0]['raw'][0]
   # Numerical one-dimensional candidate selection; quantized actual
   # denominator resolution from number of corresponding observations.
   def f0(x):q=F(float(x)).limit_denominator(N);q=min(q,F(N-1,N));return -sum(run(q,e)[0]['raw'])/2
   q=minimize_scalar(f0,bounds=(0,float(F(N-1,N))),method='bounded',options={'xatol':1/N});l=F(float(q.x)).limit_denominator(N);l=min(l,F(N-1,N));run(l,e)
   def f1(x):return -sum(run(l,F(float(x)).limit_denominator(M))[0]['raw'])/2
   q=minimize_scalar(f1,bounds=(0,1),method='bounded',options={'xatol':1/M});e=F(float(q.x)).limit_denominator(M);run(l,e);run(l,0);run(l,1)
   new=max(cache.values(),key=lambda q:q[0]['raw'][0])[0]['raw'][0]
   if new-old<=8:stop='actual maximum offered raw gain changes by at most one physical code byte';break
   q=max(cache.values(),key=lambda q:q[0]['raw'][0])[0];l=F(*q['lam']);e=F(*q['eta'])
 except TimeoutError:stop='actual source resource cap; finite offered points only'
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha
 r,w=best;R=dict(scope='actual natural TRAIN coherent latent query pointer only, exact native directed all-use discrete finite rate offers, numerical scalar proposal, independent reset matched control, no response/DEV or global optimum',source_events=N,frames=meta['frames'],source_sha256=sha,offers=len(cache),rounds=rounds,best=r,independent=d[0],best_raw=max(cache.values(),key=lambda q:q[0]['raw'][0])[0],accepted=r['paid'][0]>0,reason=stop,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase443_query_alignment_fit.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
 if R['accepted']:Path('phase443_query_alignment.cp.private.bin').write_bytes(w)
if __name__=='__main__':main(float(sys.argv[1]))
