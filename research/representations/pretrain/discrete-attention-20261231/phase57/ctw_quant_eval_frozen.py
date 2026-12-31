"""Generic frozen CTM/CTP/CTQ multi-arm evaluation plus ONE primary
causal CTE1 ledger. Exact arbitrary integer mass consumers. Caller
supplies pre-frozen arm manifests and approved raw path/digest/length;
this source never fetches data or chooses an arm."""
import argparse,hashlib,json,struct,resource
from pathlib import Path
from time import perf_counter
from collections import defaultdict
from ctw_mdl import Model,bits,Refuse
from ctw_quant_joint import QModel,ScaledScorer,row_score,F
from ctw_quant_ac import QCompiled
from ctw_ac import Compiled

def load_model(w):
 if not w or w[:4]==b"CTQ1":return QModel(w),QCompiled
 if w[:4]in(b"CTM1",b"CTP1"):return Model(w),Compiled
 raise ValueError("unknown frozen model magic")
def frozen_eval(raw_path,expected_sha,expected_bytes,primary,arms,out_prefix):
 start=perf_counter();X=Path(raw_path).read_bytes();N=8*len(X)
 if len(X)!=expected_bytes or hashlib.sha256(X).hexdigest()!=expected_sha:raise ValueError("approved panel digest/length")
 A=(primary,)+tuple(arms);models=[];names=set();mem=next(int(x.split()[1])*1024 for x in Path("/proc/meminfo").read_text().splitlines()if x.startswith("MemAvailable:"))//2
 t=perf_counter()
 for name,path,sha in A:
  if not name or name in names:raise ValueError("unique arm name")
  names.add(name);w=Path(path).read_bytes()
  if hashlib.sha256(w).hexdigest()!=sha:raise ValueError("frozen arm SHA")
  M,C=load_model(w)
  # Primary ledger u32 contract checked for every reachable installed row,
  # not dependent on actual observed future bytes.
  if not models:
   if 2*len(M.ids)>=1<<32:raise Refuse("primary CTE1 context u32")
   Q=list(M.roots)
   while Q:
    z=Q.pop()
    for v in(z.counts,z.term):
     if v is not None:
      d=sum(v)if isinstance(M,QModel)else 2*(sum(v)+1)
      if d>=1<<32:raise Refuse("primary CTE1 probability u32")
    Q.extend(v for b,k,L,v in z.children)
  try:E=C(M,mem);route=dict(selected="AC",compiler=E.log);mem-=E.log["packed_runtime_arrays"]
  except Refuse:E=M;route=dict(selected="direct",reason="compiled payload cap")
  E.reset();models.append((name,w,sha,M,E,route,defaultdict(lambda:[0,0])))
 prep=perf_counter()-t;path=out_prefix+".events";M=models[0][3];H=b"CTE1"+struct.pack("<QI",N,2*len(M.ids))+bytes.fromhex(models[0][2]);h=hashlib.sha256();t=perf_counter()
 with open(path,"xb")as f:
  f.write(H);h.update(H);B=bytearray();limit=8192*12
  for y in bits(X):
   for i,(name,w,sha,M,E,route,C)in enumerate(models):
    j,n,d=E.prob_n_d();assert 0<n<d;C[(n,d)][y]+=1
    if not i:B+=struct.pack("<III",j,n,d)
    E.observe_bit(y)
   if len(B)>=limit:f.write(B);h.update(B);B.clear()
  if B:f.write(B);h.update(B)
 replay=perf_counter()-t;t=perf_counter();S=ScaledScorer(N,0);Q=[];R={}
 for name,w,sha,M,E,route,C in models:
  assert sum(sum(v)for v in C.values())==N;q=S.combine(tuple(row_score(S,tuple(c),(d-n,n))for (n,d),c in C.items()),len(w));Q.append(q)
  R[name]=dict(checkpoint_sha256=sha,checkpoint_bytes=len(w),raw_loss_ticks=[q.lo,q.hi],tick_bits=S.b,raw_loss_bits_interval=[q.lo/S.Q,q.hi/S.Q],paid_loss_bits_interval=[q.lo/S.Q+8*len(w),q.hi/S.Q+8*len(w)],distinct_probability_rows=len(C),route=route)
 q0=Q[0];compare={}
 for (name,w,sha,M,E,route,C),q in zip(models[1:],Q[1:]):
  lo=(q0.lo-q.hi)/S.Q;hi=(q0.hi-q.lo)/S.Q;fee=8*(q.byte-q0.byte);compare[name]=dict(raw_gain_vs_primary_interval=[lo,hi],paid_gain_vs_primary_interval=[lo-fee,hi-fee],same_code_cap=bool(q.byte==q0.byte))
 ans=dict(scope="one complete external-length document, each pre-frozen arm fresh BOS/phase; no fit/selection/adaptation",input_sha256=expected_sha,input_bytes=len(X),raw_bits=N,bit_order="MSB first",primary=models[0][0],base=R[models[0][0]],arms=R,compare=compare,events=path,events_bytes=Path(path).stat().st_size,events_sha256=h.hexdigest(),events_header=48,events_record="little-endian <III> ctx,n1,den",contexts=2*len(models[0][3].ids),times=dict(compile=prep,replay_all_and_ledger=replay,score=perf_counter()-t,total=perf_counter()-start),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact_positive_factor_bounds=True)
 assert ans["events_bytes"]==48+12*N
 with open(out_prefix+".json","x")as f:json.dump(ans,f,sort_keys=True)
 return ans
def main():
 p=argparse.ArgumentParser();p.add_argument("--raw",required=True);p.add_argument("--raw-sha",required=True);p.add_argument("--raw-bytes",required=True,type=int);p.add_argument("--primary",nargs=3,metavar=("NAME","CP","SHA"),required=True);p.add_argument("--arm",nargs=3,metavar=("NAME","CP","SHA"),action="append",default=[]);p.add_argument("--out",required=True);a=p.parse_args()
 print(json.dumps(frozen_eval(a.raw,a.raw_sha,a.raw_bytes,a.primary,a.arm,a.out)),flush=True)
if __name__=="__main__":main()

