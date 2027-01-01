"""Scalable directed all-target local mixture score with continuous gate upper.
Ledger actual same causal proper byte+STOP target ratios, not field-level.
Numeric priority only; all candidates exact positive native interval product.
No arbitrary rate cutoff: interval upper proof or actual resource deferral.
"""
import json,sys,time,math,subprocess,struct,resource
from pathlib import Path
from fractions import Fraction as F
from heapq import heappush,heappop
from itertools import count
from raw_lexical_odds import put
from phase165_joint_raw_grammar import blob
from big_factor_log_intervals import mantissa_bounds
import numpy as np

def bounds(r):
 a,b=mantissa_bounds(r['lo_m'],32)[0],mantissa_bounds(r['hi_m'],32)[1];return F(a,1<<32)+r['lo_e'],F(b,1<<32)+r['hi_e']
def wire(P,G,f):return b'JML1'+blob(P)+blob(G)+put(f.numerator)+put(f.denominator)

def fit(ledger,PPM,G,seconds):
 t=time.perf_counter();end=t+seconds;s=Path(ledger).read_bytes();assert s[:4]==b'RLI1';N=struct.unpack_from('<Q',s,4)[0];assert len(s)==12+32*N and N>0;D=np.frombuffer(s,offset=12,dtype=np.dtype([('lm','<u8'),('le','<i8'),('hm','<u8'),('he','<i8')]));v=(np.log2(D['lm'].astype(float))+D['le']+np.log2(D['hm'].astype(float))+D['he'])*.5;minfee=8*(len(wire(PPM,G,F(1,2)))-len(PPM));calls=0;hist=[];best=(F(0),F(0),F(0),PPM);visited=set();Q=[];seq=count();reason=None;active=None;root=None
 def native(kind,a,b=None):
  nonlocal calls
  dt=end-time.perf_counter()
  if dt<=0:raise TimeoutError
  cmd=['./phase187_local_rate',ledger,kind,str(a.numerator),str(a.denominator)]
  if b is not None:cmd += [str(b.numerator),str(b.denominator)]
  q=json.loads(subprocess.check_output(cmd,text=True,timeout=dt));calls+=1;return bounds(q)
 def trial(a):
  nonlocal best
  if a==0 or a in visited or a.denominator>=1<<64:return
  visited.add(a);z=wire(PPM,G,a);fee=8*(len(z)-len(PPM));l,h=native('score',a);l-=fee;h-=fee;hist.append(dict(bytes=len(z),paid=[float(l),float(h)]))
  if l>best[0]:best=(l,h,a,z)
 def upper(a,b):return native('upper',a,b)[1]-minfee
 try:
  root=upper(F(0),F(1))
  if root<=0:return dict(scope='actual local next-target byte+STOP gate, fixed observer laws; no paid gate',events=N,oracle_paid_upper=float(root),all_rates_excluded=True,seconds=time.perf_counter()-t,native_calls=calls),PPM
  # Stable numeric derivative only to choose first physical rate offers.
  def der(a):
   z=v>=0;u=np.exp2(-np.minimum(v[z],1074));r=np.exp2(np.maximum(v[~z],-1074));return float(np.sum((1-u)/(a+(1-a)*u))+np.sum((r-1)/(1-a+a*r)))
  a=0.;b=1.
  while (b-a)*N>1:
   m=(a+b)/2
   if der(m)>0:a=m
   else:b=m
  m=(a+b)/2;rates={F(1,N),F(N-1,N),F(1),F(max(1,min(N-1,round(m*N))),N)};k=127
  while k<N:rates.add(F(m).limit_denominator(k));k=(k+1)*128-1
  for q in sorted(rates):trial(q)
  heappush(Q,(-root,next(seq),F(0),F(1)))
  # Exact upper for every real rate in a surviving interval. Actual
  # physical minimum fee is valid even if the real rate is not encodable.
  while Q:
   u,_,a,b=heappop(Q);u=-u;active=(u,a,b)
   if u<=best[0]:active=None;continue
   m=(a+b)/2
   if m.denominator>=1<<64:heappush(Q,(-u,next(seq),a,b));active=None;reason='actual native integer rate ABI';break
   trial(m)
   for l,h in ((a,m),(m,b)):
    q=upper(l,h)
    if q>best[0]:heappush(Q,(-q,next(seq),l,h))
   active=None
 except (TimeoutError,subprocess.TimeoutExpired,subprocess.CalledProcessError)as e:
  reason=type(e).__name__
  if active is not None:
   u,a,b=active;heappush(Q,(-u,next(seq),a,b))
  elif root is not None and not Q:heappush(Q,(-root,next(seq),F(0),F(1)))
 R=dict(scope='actual local proper next-byte+STOP mixture, exact source rate scores and continuous upper; no TEST',events=N,offers=len(hist),native_calls=calls,best_bytes=len(best[3]),best_paid=[float(best[0]),float(best[1])],paid_winner=best[0]>0,unresolved_intervals=len(Q),remaining_upper=float(max(best[0],-Q[0][0]))if Q else None,reason=reason,complete=reason is None and not Q,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return R,best[3]
if __name__=='__main__':
 R,z=fit(sys.argv[1],Path(sys.argv[2]).read_bytes(),Path(sys.argv[3]).read_bytes(),float(sys.argv[4]));Path(sys.argv[5]+'.json').write_text(json.dumps(R,indent=2));Path(sys.argv[5]+'.private.bin').write_bytes(z);print(json.dumps(R))
