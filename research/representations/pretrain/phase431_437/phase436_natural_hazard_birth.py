"""Actual raw emitted-prefix STOP operation birth for proper span donor.
All actual prior suffix contexts of the observed output prefix, not an
arbitrary depth/mask. Exact code-price upper for all single-row hazard
values, posterior expected stop/continue tickets propose rational
rates, exact complete all-use stopped raw likelihood acceptance.
Full uniform prior starts, fixed old PPM reserve, no query/offset labels.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase402_raw_observer_panel import blob
from recovered_source_base import u
from directed_source_score import ticks
from fractions import Fraction as F
from collections import defaultdict,Counter
import pickle,json,time,resource,sys

def main(sec):
 t=time.monotonic();I=fields();Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);h=F(1000,20519);alpha=F(999,1000);S=1<<24;X=[];C={};vis=0
 for i,f in enumerate(I):
  w=f[-1];p,q,_,_,U=Y[-1][i];lo=alpha*U/((1-alpha)*q+alpha*U);hi=alpha*U/((1-alpha)*p+alpha*U);a=b=0
  for s in f[:-1]:
   k=s.find(w)
   while k>=0:
    b+=k+len(w)==len(s);a+=k+len(w)<len(s)
    k=s.find(w,k+1)
  assert a+b>0;X.append((lo,hi,a,b))
  for k in range(len(w)+1):
   for l in range(k+1):
    key=w[k-l:k];q=C.setdefault(key,{});v=q.setdefault(i,[0,0]);v[k==len(w)]+=1;vis+=1
 # Free per-use donor likelihood upper for ANY new row hazard in [0,1],
 # full old reserve ratio ≤max(1,donor ratio), even terminal hits.
 lc=ticks(1/(1-h),24)[1];ls=ticks(1/h,24)[1];stats=Counter();R={};global0=None;best=None;best_by_actual=-1;done=True;winners=[];rawmax=None
 for key,P in C.items():
  if time.monotonic()-t>sec:done=False;break
  stats['processed']+=1;nc=sum(r[0]for r in P.values());ns=sum(r[1]for r in P.values());fee0=8*len(blob(b'RSH1'+blob(key)+u(0)+u(1)));U=(nc*lc+ns*ls)/S
  if U<=fee0:stats['all_rate_price_pruned']+=1;continue
  # Existing actual posterior copy branch and conditional terminal
  # reserve, source-only numerical rate proposals; score every offer.
  a0=b0=0.
  for i,(c,s)in P.items():
   l,u0,A0,B0=X[i];w=float((l+u0)/2);a0+=w*s*float(h*A0/(h*A0+B0));b0+=w*c
  offers={F(0),F(1),h}
  if a0+b0>0:offers.add(F(a0/(a0+b0)).limit_denominator(nc+ns));offers.add(F(round(a0/(a0+b0)*(nc+ns)),nc+ns))
  stats['fit']+=1;winner=None
  for r in sorted(offers):
   if r==h:continue
   a=b=0
   for i,(c,s)in P.items():
    l,u0,A0,B0=X[i];v=((1-r)/(1-h))**c
    if s:v*=F(r*A0+B0,h*A0+B0)
    d=v-1;x=min(1+l*d,1+u0*d);y=max(1+l*d,1+u0*d);assert 0<x<=y
    a+=ticks(x,24)[0];b+=ticks(y,24)[1]
   w=b'RSH1'+blob(key)+u(r.numerator)+u(r.denominator);fee=8*len(blob(w));z=(a/S-fee,b/S-fee,a/S,b/S,r,w);stats['points']+=1
   if winner is None or z[0]>winner[0]:winner=z
  if winner is None:continue
  if winner[0]>0:stats['positive']+=1
  v=dict(key_bytes=len(key),affected_frames=len(P),continue_events=nc,stop_events=ns,rate=[winner[4].numerator,winner[4].denominator],raw_gain=list(winner[2:4]),paid_gain=list(winner[:2]),cp_bytes=len(winner[5]),free_all_rate_raw_upper=U)
  if not key:global0=v
  else:
   if best is None or winner[0]>best[0][0]:best=(winner,v)
  if rawmax is None or winner[2]>rawmax['raw_gain'][0]:rawmax=v
  if stats['processed']%10000==0:print('processed',stats['processed'],'of',len(C),'fit',stats['fit'],flush=True)
 R=dict(scope='actual all observed emitted-prefix suffix contexts, single causal stop operation row with uniform geometric copy and strict old reserve; exact all-use source fit finite rates and free all-rate price prune, no complete family/multiple rows or independent quality',frames=len(I),actual_prefix_suffix_visits=vis,actual_context_cells=len(C),stats=dict(stats),complete=done and stats['processed']==len(C),global_hazard=global0,best_nonempty=best[1]if best else None,raw_largest=rawmax,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase436_natural_hazard_birth.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
 if best and best[0][0]>max(0,global0['paid_gain'][1]if global0 else 0):Path('phase436_natural_hazard_birth.cp.private.bin').write_bytes(best[0][-1])
if __name__=='__main__':main(float(sys.argv[1]))
