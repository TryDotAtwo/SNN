"""Exact gate-ratio bound and code-price reuse for positive renewal.
Source only. Each path uses at most one gate per actual active onset,
so P_g/P_h<=max(g/h,(1-g)/(1-h),1)^A. Never assumes concavity with COPY.
"""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from collections import defaultdict
import json,hashlib
from clutrr_phase68_compact import Compact
from semantic_shared_renewal_io import Prepared,Unresolved
from raw_semantic_gate_select_world import logR,logS
from raw_semantic_prompt_affine_assay import logb
from semantic_shared_renewal_io import nsl_counts
from raw_lexical_odds import put
raw=Path('clutrr_phase68_fit.raw').read_bytes();P=json.load(open('clutrr_phase68_raw_ppm_result.json'));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();d=P['base'];k=P['best'];J=json.load(open('clutrr_phase68_compact_score.json'));rows=list(J['rows']);best=dict(J['best']);O=defaultdict(list)
for q in rows:O[q['mode'],q['stage']].append(q)
# All previously measured positive gate ratios provide data-derived
# candidates; cheaply extreme ticket ratios per actual ULEB byte class.
G={(1,1)}|{tuple(q['gate'])for q in best.values()}
for z in range(1,10):a=(1<<(7*z))-1;G|={(1,a),(a,1)}
# Canonical cheapest representation of each identical gate ratio.
H={}
for a,b in G:
 g=F(b,a+b);q=(len(put(a))+len(put(b)),a,b)
 if g not in H or q<H[g]:H[g]=q
G=[(a,b)for fee,a,b in sorted(H.values())]
R=json.load(open('clutrr_phase68_heads_result.json'));M=[]
for mode,v in R.items():
 for q in v['stages']:
  p=f"clutrr_phase68_{mode}_{q['stage']}";m=Compact.read(Path(p+'.compact').read_bytes());ns=Path(p+'.nsl').read_bytes();M.append((mode,q['stage'],m,ns,q['conditional_nll']+8*len(m.wire())))
S={k:sorted([q for q in M if q[0]==k],key=lambda q:q[-1])for k in R};t=perf_counter();end=t+83.846;prep=Prepared('./libsemantic_shared_renewal_io.so',raw,d['depth'],d['capacity'],k['K'],k['a'],k['b'],4175235072,83.846);bounds=[];excluded=[];ops=0;status='complete offered source gate refinement'
def ub(anchor,a,b,cp,A):
 h=F(anchor['gate'][1],sum(anchor['gate']));g=F(b,a+b);m=max(g/h,(1-g)/(1-h),F(1));return F(anchor['paid_exact'][1])+8*(anchor['bytes']-len(cp))+A*logb(m)[1]
while any(S.values())and perf_counter()<end:
 for mode in S:
  if not S[mode]or perf_counter()>=end:continue
  mode,i,m,ns,proxy=S[mode].pop(0);m.gate=(1,1);A,_=nsl_counts(ns)
  try:q=prep.oracle(ns,len(m.wire())-len(B),max(.001,end-perf_counter()));up=logS(q['relative_paid_upper'],True)
  except Unresolved:status='unresolved resource';break
  bounds.append(dict(mode=mode,stage=i,upper_exact=str(up),upper=float(up)))
  L=F(best[mode]['paid_exact'][0])
  if up<=L:excluded.append(dict(mode=mode,stage=i,kind='all gate oracle',upper=str(up)));continue
  # Prefer already observed best gate then low-cost candidates. Actual
  # ratio-bound exclusion is exact and uses actual CP fee.
  G0=sorted(G,key=lambda p:(p!=tuple(best[mode]['gate']),len(put(p[0]))+len(put(p[1])),p))
  for a,b in G0:
   if perf_counter()>=end:status='unresolved resource';break
   m.gate=(a,b);cp=m.wire();L=F(best[mode]['paid_exact'][0]);anchors=O[mode,i];other=next((q for q in anchors if F(q['gate'][1],sum(q['gate']))==F(b,a+b)),None)
   if other is not None:
    iv=[F(x)+8*(other['bytes']-len(cp))for x in other['paid_exact']];reuse=True;sec=0.
   else:
    upper=min([up-8*(len(cp)-len(Compact(m.base,m.schema,m.A,m.mode,m.T,(1,1)).wire()))]+[ub(q,a,b,cp,A)for q in anchors]);
    if upper<=L:excluded.append(dict(mode=mode,stage=i,gate=[a,b],kind='positive path ratio upper',upper=str(upper)));continue
    try:q=prep.score(ns,a,b,len(cp)-len(B),max(.001,end-perf_counter()));iv=logR(q['relative_paid']);reuse=False;sec=q['seconds'];ops+=1
    except Unresolved:status='unresolved resource';break
   q=dict(mode=mode,stage=i,gate=[a,b],bytes=len(cp),paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),reused=reuse,seconds=sec,sha=hashlib.sha256(cp).hexdigest());rows.append(q);anchors.append(q)
   if iv[0]>F(best[mode]['paid_exact'][1]):best[mode]=q;Path(f'clutrr_phase68_{mode}_refined.bin').write_bytes(cp);print('improve',q,flush=True)
  if status!='complete offered source gate refinement':break
 if status!='complete offered source gate refinement':break
if any(S.values()):status='unresolved resource limit'
prep.close();O=dict(scope='positive path gate ratio exact upper + arbitrary-gate oracle, no raw rerun for lossless codes',status=status,actual_new_scores=ops,excluded=len(excluded),exclude_records=excluded,bounds=bounds,best=best,rows=rows,seconds=perf_counter()-t);Path('clutrr_phase68_refine_result.json').write_text(json.dumps(O,indent=2));print({k:v['paid_gain']for k,v in best.items()},status,ops,len(excluded),flush=True)
