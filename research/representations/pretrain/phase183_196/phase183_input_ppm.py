"""Strong prequential byte PPM-C input comparator; proper field lengths.
All source/query fields in original chronological order, model shared and
adaptive across known decoded boundaries. No answers or TEST.
"""
import sys,json,base64,subprocess,time,resource
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from raw_lexical_odds import put
from big_factor_log_intervals import bounded,mantissa_bounds
from math import gcd

def run(inp,seconds):
 t=time.perf_counter();end=t+seconds;I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(inp)));N=sum(len(a)+len(b)for a,b in I);raw=Path('phase183_wikitext_input.private.raw');raw.write_bytes(b''.join(w for row in I for w in row));R=Counter();P=[]
 for j in range(2):
  a=len(I);b=sum(len(row[j])for row in I);g=gcd(a,b);a//=g;b//=g;P.extend((a,b));R[a+b]+=len(I)+sum(len(row[j])for row in I);R[a]-=len(I)
  if b:R[b]-=sum(len(row[j])for row in I)
 L,U,_=bounded(R.items(),F(1,128));depth=0;best=None;rows=[];prev=0;avail=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2
 while True:
  remain=end-time.perf_counter();cap=12*(2+N*(3*depth+1));
  if remain<=prev or cap+N*35>=avail or cap//12>=2**32:break
  tt=time.perf_counter()
  try:
   z=subprocess.check_output(['./ppm_interval_copy',str(raw),str(depth),str(cap),'base',str(remain)],text=True,timeout=remain+1);a,b=map(json.loads,z.splitlines());x,y=mantissa_bounds(int(a['lo_m']),32)[0],mantissa_bounds(int(a['hi_m']),32)[1];l=F(x,1<<32)+int(a['lo_e'])+L;h=F(y,1<<32)+int(a['hi_e'])+U
  except (subprocess.CalledProcessError,subprocess.TimeoutExpired):break
  cp=b'JPP1'+put(depth)+put(cap)+b''.join(put(n)for n in P);fee=8*len(cp);q=dict(depth=depth,raw_NLL=[float(l),float(h)],paid_NLL=[float(l)+fee,float(h)+fee],bytes=len(cp),state=b,seconds=time.perf_counter()-tt);rows.append(q);prev=q['seconds']
  if best is None or h+fee<best[0]:best=(h+fee,cp,q)
  depth+=1
 if best is None:raise RuntimeError('no complete input baseline')
 Path('phase183_wikitext_input_ppm.private.bin').write_bytes(best[1]);return dict(scope='actual TRAIN input-only proper prequential byte law + geometric field lengths; no answer/test',frames=len(I),raw_bytes=N,length_NLL=[float(L),float(U)],rows=rows,best=best[2],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 R=run(sys.argv[1],float(sys.argv[2]));Path('phase183_wikitext_input_ppm.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
