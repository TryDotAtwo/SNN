"""Fresh raw rule14 WSC support-birth proposals. All literal inferred
matches only, no official gold labels. Full raw renewal score still needed."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as F
from time import perf_counter
import json,sys,hashlib
from raw_semantic_heads import read_contexts,prepare
from raw_semantic_context import ContextModel
from weighted_composition_chart import Weighted,WeightedRules
from weighted_success_composition import WSC,WSCChart
from weighted_success_fit import candidates
from wsc_witness import candidate_masks
from raw_graph_role_fit import rscore
from big_factor_log_intervals import bounded
from raw_record_schema import field
def main(rawfile,ctxfile,contextrows,head,out,seconds):
 t=perf_counter();end=t+float(seconds);raw=Path(rawfile).read_bytes();C=ContextModel.read(Path(ctxfile).read_bytes());E=read_contexts(contextrows);S,Z,dep,s,A,Y,menu=prepare(raw,E,C);W=Weighted.read(Path(head).read_bytes());assert W.model.symbols==S
 D=defaultdict(lambda:[0]*len(S));N=0
 for (i,d,f),j in zip(Z,Y):
  if j is not None:D[d][j]+=1;N+=1
 D={d:tuple(c)for d,c in D.items()};P0=WeightedRules(W).laws(D,end);L0=rscore(D,P0,W.model,A,N);base=len(field(W.wire()))
 Q=candidates(W,D);full=tuple(range(len(S)));best=None;rows=[];seen=set();W0=WSC(W,1,{})
 def eval(X,k,meta=None):
  nonlocal best
  if perf_counter()>=end:return False
  X=WSC.read(X.wire());z=X.wire()
  if z in seen:return True
  seen.add(z);V=WSCChart(X).laws(D,end)
  if V is None:return False
  P={d:q for d,(q,s,S)in V.items()};L=rscore(D,P,W.model,A,N);g=L0.copy();g.subtract(L);g[2]-=8*(len(field(z))-base);l,u,_=bounded(g.items(),F(1,4));w=sum(s*sum(D[d])for d,(q,s,S)in V.items())/sum(sum(c)for c in D.values())
  row=dict(kind=k,bytes=len(z),mask_pairs=len(X.masks),default=X.default,paid_vs_WCA=[str(l),str(u)],display=[float(l),float(u)],mean_success=float(w),proposal=meta);rows.append(row)
  if best is None or l>best[0][1]:best=((l,u),X,row)
  return True
 # Data-derived complete pair/argmax/observed supports, both defaults.
 for default in (0,1):
  d0=full if default else ()
  for k in ('all stored pair outcomes','argmax stored outcome','observed direct support'):
   R={}
   for p,V in Q.items():
    if k=='all stored pair outcomes':q=full
    elif k=='argmax stored outcome':q=(max(range(len(S)),key=lambda c:(W.model.law(*p)[c],-c)),)
    else:q=max((z for z in V if z and z!=full),key=len,default=full)
    if q!=d0:R[p]=q
   if not eval(WSC(W,default,R),k):break
 # Global witness union and ranked cumulative joint-support birth,
 # no per-example mask at deployment. All safely offered before cap.
 start=perf_counter();stream,G,stats=candidate_masks(W0,D,deadline=end)
 for X,k,meta in stream:
  if not eval(X,k,meta):break
 O=dict(scope='fresh raw inferred targets conditional proposal only, whole raw acceptance required',raw_sha=hashlib.sha256(raw).hexdigest(),rows=rows,completed=len(rows),witness=stats,best=None if best is None else best[2],seconds=perf_counter()-t,witness_seconds=perf_counter()-start,budget=float(seconds))
 Path(out+'_result.json').write_text(json.dumps(O,indent=2))
 if best:Path(out+'_weighted_success.bin').write_bytes(best[1].wire())
 print({k:v for k,v in O.items()if k!='rows'})
if __name__=='__main__':main(*sys.argv[1:])
