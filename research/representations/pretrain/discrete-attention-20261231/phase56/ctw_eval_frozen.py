"""One-shot frozen CTP comparison and primary exact causal bit ledger.
This consumes an externally materialized approved panel only. No fetch,
fit, model selection or reset other than fresh document initialization."""
import argparse,hashlib,json,resource,struct
from pathlib import Path
from time import perf_counter
from collections import defaultdict
from ctw_mdl import Model,Scorer,bits,Refuse,F
from ctw_ac import Compiled

def read_frozen(path,sha):
 w=Path(path).read_bytes()
 if hashlib.sha256(w).hexdigest()!=sha:raise ValueError("frozen checkpoint SHA")
 M=Model(w)
 if w[:4]!=b"CTP1":raise ValueError("expected frozen CTP1")
 return w,M
def eval_panel(raw_path,expected_sha,expected_length,base_path,base_sha,expanded_path,expanded_sha,out_prefix):
 t0=perf_counter();raw=Path(raw_path).read_bytes();N=8*len(raw)
 if len(raw)!=expected_length or hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError("approved panel digest/length")
 w0,M0=read_frozen(base_path,base_sha);w1,M1=read_frozen(expanded_path,expanded_sha)
 if len(w1)<len(w0):raise ValueError("expanded size")
 mem=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 t=perf_counter();routes=[];Ms=[]
 # Compile only immutable frozen CPs. Shared resource cap is a named
 # array cap (not RSS); exact direct route remains safe fallback.
 for M in (M0,M1):
  try:
   C=Compiled(M,mem);mem-=C.log["packed_runtime_arrays"]
   routes.append(dict(selected="AC",compiler=C.log));Ms.append(C)
  except Refuse:
   routes.append(dict(selected="direct",reason="compiled payload cap"));Ms.append(M)
  Ms[-1].reset()
 prep=perf_counter()-t;C0,C1=(defaultdict(lambda:[0,0])for _ in range(2));M,E=Ms
 path=out_prefix+".events";H=b"CTE1"+struct.pack("<QI",N,2*len(M0.ids))+bytes.fromhex(base_sha);h=hashlib.sha256()
 t=perf_counter()
 with open(path,"xb")as f:
  f.write(H);h.update(H);B=bytearray();z=8192*12
  for b in bits(raw):
   i,c=M.context();_,p=E.context();C0[c][b]+=1;C1[p][b]+=1
   n,d=2*c[1]+1,2*(sum(c)+1);B+=struct.pack("<III",i,n,d)
   M.observe_bit(b);E.observe_bit(b)
   if len(B)>=z:f.write(B);h.update(B);B.clear()
  if B:f.write(B);h.update(B)
 replay=perf_counter()-t;t=perf_counter();S=Scorer(N);Q=[]
 for C,w,sha in ((C0,w0,base_sha),(C1,w1,expanded_sha)):
  assert sum(sum(x)for x in C.values())==N
  q=S.combine(tuple(S.local(tuple(v),p)for p,v in C.items()),len(w));Q.append(q)
 score_s=perf_counter()-t;a,b=Q
 def arm(q,w,sha,C):
  return dict(checkpoint_sha256=sha,checkpoint_bytes=len(w),raw_loss_ticks=[q.lo,q.hi],tick_bits=S.b,raw_loss_bits_interval=[q.lo/S.Q,q.hi/S.Q],paid_loss_bits_interval=[q.lo/S.Q+8*len(w),q.hi/S.Q+8*len(w)],distinct_probability_rows=len(C))
 R=dict(scope="one frozen external-length document; fresh BOS/phase reset; no online adaptation/no fit",input_sha256=expected_sha,input_bytes=len(raw),raw_bits=N,bit_order="MSB first",base=arm(a,w0,base_sha,C0),expanded=arm(b,w1,expanded_sha,C1),expanded_raw_gain_interval=[(a.lo-b.hi)/S.Q,(a.hi-b.lo)/S.Q],expanded_paid_gain_interval=[(a.lo-b.hi)/S.Q-8*(len(w1)-len(w0)),(a.hi-b.lo)/S.Q-8*(len(w1)-len(w0))],events=path,events_bytes=Path(path).stat().st_size,events_sha256=h.hexdigest(),events_header=48,events_record="little-endian <III> ctx,n1,den",contexts=2*len(M0.ids),routes=routes,times=dict(compile=prep,replay_both_and_ledger=replay,score=score_s,total=perf_counter()-t0),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact_positive_factor_bounds=True)
 assert R["events_bytes"]==48+12*N
 with open(out_prefix+".json","x")as f:json.dump(R,f,sort_keys=True)
 return R
def main():
 p=argparse.ArgumentParser();p.add_argument("--raw",required=True);p.add_argument("--raw-sha",required=True);p.add_argument("--raw-bytes",required=True,type=int);p.add_argument("--base",required=True);p.add_argument("--base-sha",required=True);p.add_argument("--expanded",required=True);p.add_argument("--expanded-sha",required=True);p.add_argument("--out",required=True);a=p.parse_args()
 print(json.dumps(eval_panel(a.raw,a.raw_sha,a.raw_bytes,a.base,a.base_sha,a.expanded,a.expanded_sha,a.out)),flush=True)
if __name__=="__main__":main()

