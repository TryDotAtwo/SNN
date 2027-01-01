"""Proper variable-length donor duration operation and answer-MAP guard.
Actual raw source lengths only, no gold span offsets. Uniform starts
unchanged. Fit whole source mixture relative strongest geometric span
law. Two native representations: actual minimal shift geometric from
observed length mean, and complete empirical duration histogram.
Exact upper certificate that uniform geometric source emits empty MAP
whenever strict uniform copy lower beats every nonempty law including
full old reserve. No answer content used in MAP certificate.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from phase429_natural_raw_ppm import fields
from phase402_raw_observer_panel import blob
from recovered_source_base import u
from directed_source_score import fit_rate,score,ticks
import pickle,json,time,resource

def main():
 t=time.monotonic();I=fields();YY,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);Y=YY[-1];h=F(1000,20519);alpha=F(999,1000);N=len(I);S=1<<24;C=Counter(len(f[-1])for f in I);m=min(C);hshift=F(N,N+sum(k*c for k,c in C.items())-m*N);H1=b'RDU1'+bytes((0,))+u(m)+u(hshift.numerator)+u(hshift.denominator);H2=b'RDU1'+bytes((1,))+u(len(C))+b''.join(u(k)+u(C[k])for k in sorted(C))
 R=[[],[]];cert=0;min_gap=None;hits=0;term=0
 for i,f in enumerate(I):
  prior=f[:-1];w=f[-1];l=len(w);p,q,_,_,U=Y[i];n=sum(len(x)+1 for x in prior);K=len(prior);hist=Counter(y for x in prior for y in x);M=max(hist.values(),default=0)
  empty=(h*(n-K)+K)/n;other=(1-h)*(h*M+K)/n;gap=alpha*empty-(1-alpha+alpha*other);cert+=gap>0;min_gap=gap if min_gap is None else min(min_gap,gap)
  a=b=0
  for x in prior:
   if not w:a+=len(x);b+=1;continue
   j=x.find(w)
   while j>=0:
    if j+l==len(x):b+=1
    else:a+=1
    j=x.find(w,j+1)
  hits+=a+b;term+=b;assert U==(1-h)**l*(h*a+b)/n and U>0
  B0=(1-alpha)*p+alpha*U;B1=(1-alpha)*q+alpha*U
  survival=(1-hshift)**max(0,l-m);pmf=hshift*survival if l>=m else F(0)
  V=(pmf*a+survival*b)/n;W=(F(C[l],N)*a+F(sum(v for k,v in C.items()if k>=l),N)*b)/n
  for H,Z in zip(R,(V,W)):
   # New full field branches share same actual old probability.
   # Ratio =1+alpha*(new donor-old donor)/full old accepted law.
   d=alpha*(Z-U);L=min(d/B0,d/B1);U0=max(d/B0,d/B1);assert 0<1+L<=1+U0;H.append((1+L,1+U0))
 out=[]
 for k,Q in enumerate(R):
  wire=H1 if k==0 else H2;O=fit_rate(Q,24);upper=min(z[3]for z in O)/S;O.extend([(F(1),*score(Q,F(1),24),0),(F(0),0,0,0)]);best=None
  for r,a,b,_ in O:
   z=wire+u(r.numerator)+u(r.denominator)if r else b'';fee=8*len(blob(z))if z else 0;v=(a/S-fee,b/S-fee,r,a/S,b/S,z)
   if best is None or v[0]>best[0]:best=v
  d=dict(mode='minimum_shift_geometric'if k==0 else'empirical_duration',duration_wire_bytes=len(wire),rate=[best[2].numerator,best[2].denominator],raw_gain=best[3:5],paid_gain=best[:2],code_bytes=len(best[-1]),all_rate_raw_upper=upper);out.append(d)
  if best[0]>0:Path('phase435_duration_'+str(k)+'.cp.private.bin').write_bytes(best[-1])
 R0=dict(scope='actual natural TRAIN uniform-start geometric donor response MAP guard and two source-derived proper duration codecs, old reserve unchanged; exact whole response gains, no query-conditioned reasoning or independent quality',frames=N,empty_unique_MAP_certified=cert,minimum_empty_vs_all_nonempty_margin=float(min_gap),actual_duration_distinct=len(C),observed_min_length=m,observed_max_length=max(C),raw_hit_positions=hits,terminal_hit_positions=term,variants=out,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase435_natural_duration.json').write_text(json.dumps(R0,indent=2));print(json.dumps(R0))
if __name__=='__main__':main()
