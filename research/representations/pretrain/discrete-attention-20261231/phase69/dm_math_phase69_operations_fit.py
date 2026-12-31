from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from time import perf_counter
import json
from dm_math_phase69_schema import Grammar,records,discover
from dm_math_phase69_representation import fieldvec,radix_proof
from dm_math_phase69_polynomial import fit,read
raw=Path('dm_math_phase69_fit.raw').read_bytes();R=list(records(raw));Q=discover(R);T0={G.wire().hex():(G,T,j)for G,T,j in Q};J=json.load(open('dm_math_phase69_representation_candidates.json'));t=perf_counter();end=t+83.846;out=[]
for h,rep in enumerate(J['offers']):
 G,T,j=T0[rep['grammar']];B=rep['radix'];rev=rep['reverse'];D=tuple(rep['digit_map']);cache={}
 def val(n):
  if n not in cache:cache[n]=sum(a*b for a,b in zip(fieldvec(G,n,B,rev),D))
  return cache[n]
 A=[];M={};known=0;rows=[];deadline=perf_counter()+(end-perf_counter())/(len(J['offers'])-h)
 for k,V in sorted(T.items(),key=lambda x:(-len(x[1]),x[0])):
  if perf_counter()>=deadline:break
  X=[(val(x),val(y),val(z))for i,x,y,z in V];p,meta=fit(X,deadline);m=dict(template=[x.hex()for x in k],records=len(V),fit=meta,bytes=len(p.wire())if p else None);rows.append(m)
  if p is not None:M[k]=p;known+=len(V)
  print(h,m['records'],meta['status'],m['bytes'],flush=True)
 A=dict(grammar=rep['grammar'],radix=B,reverse=rev,digit_map=list(D),templates=len(T),known_records=known,known_templates=len(M),rows=rows,operation_codes=[dict(template=[x.hex()for x in k],cp=p.wire().hex())for k,p in sorted(M.items())]);out.append(A)
 if perf_counter()>=end:break
# Symbolic radix proof for the selected source representation proposal
# with greatest actual algebraic coverage. No target-map access.
A=max(out,key=lambda a:(a['known_records'],-sum(len(bytes.fromhex(x['cp']))for x in a['operation_codes']),-len(bytes.fromhex(a['grammar']))));h=next(x for x in J['offers']if x['grammar']==A['grammar']and x['digit_map']==A['digit_map']and x['reverse']==A['reverse']);G,T,_=T0[h['grammar']];key=tuple(bytes.fromhex(x)for x in h['template']);P=radix_proof(G,T[key],h['reverse'],*h['relation_coeff'],h['radix'],perf_counter()+83.846);A['radix_proof']=P;print('SELECT',A['known_records'],A['known_templates'],P,flush=True)
Path('dm_math_phase69_operations_result.json').write_text(json.dumps(dict(scope='exact source polynomial/learned piecewise op hypotheses, source selected by actual coverage and code; no test',offers=out,best=A,seconds=perf_counter()-t),indent=2))
