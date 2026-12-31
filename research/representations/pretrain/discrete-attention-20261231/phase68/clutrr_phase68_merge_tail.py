"""Merge same-frozen nonoverlapping prompt assay chunks. Counts exact;
display interval endpoints widened outward before/after weighted merging.
No model or raw score rerun."""
import json,math
from fractions import Fraction as F
from pathlib import Path
A=json.load(open('clutrr_phase68_test_result.json'));B=json.load(open('clutrr_phase68_tail_result.json'));assert B['continuation']['first_case']==1100 and B['records']==46;X=A['prompt']['aggregate'];Y=B['prompt']['aggregate'];
def outward(v,side):return F.from_float(math.nextafter(float(v),math.inf if side else -math.inf))
def disp(v,side):return math.nextafter(float(v),math.inf if side else -math.inf)
def mean(a,n,b,m,prob=False):
 if not n:return b
 if not m:return a
 v=[disp((outward(a[i],i)*n+outward(b[i],i)*m)/(n+m),i)for i in (0,1)]
 return [max(0.,v[0]),min(1.,v[1])]if prob else v
C={}
for g,D in X.items():
 C[g]={}
 for k,a in D.items():
  if g not in Y or k not in Y[g]:C[g][k]=a;continue
  b=Y[g][k];n=a['evaluated'];m=b['evaluated'];j={};
  for q in set(a)|set(b):
   if q in ('requested','uncompleted','correct_upper_requested')or isinstance(a.get(q),list)or isinstance(b.get(q),list):continue
   if isinstance(a.get(q,0),int)and isinstance(b.get(q,0),int):j[q]=a.get(q,0)+b.get(q,0)
  j['requested']=a['requested'];j['uncompleted']=j['requested']-j['evaluated'];j['correct_upper_requested']=j['correct_upper']+j['uncompleted'];assert j['uncompleted']>=0
  for q in ('mean_valid_bank_mass','mean_raw_correct'):j[q]=mean(a[q],n,b[q],m,True)
  j['mean_correct_given_bank']=mean(a['mean_correct_given_bank'],a['conditional_known'],b['mean_correct_given_bank'],b['conditional_known'],True)
  j['mean_iid_attempts_known_answer']=mean(a['mean_iid_attempts_known_answer'],a['positive_cylinder'],b['mean_iid_attempts_known_answer'],b['positive_cylinder'])
  q='correct_cylinder_nll_known';j[q]=[disp(outward(a[q][i],i)+outward(b[q][i],i),i)for i in (0,1)]
  j['capped_oracle_curve']=[dict(k=x['k'],success=mean(x['success'],n,y['success'],m,True),attempts=mean(x['attempts'],n,y['attempts'],m))for x,y in zip(a['capped_oracle_curve'],b['capped_oracle_curve'])];C[g][k]=j
A['prompt']['aggregate']=C;A['prompt']['continuation']=dict(first_case=1100,remaining=46,tail_compiled=B['prompt']['compiled'],tail_native=B['prompt']['native_final'],tail_exit_code=B['prompt']['exit_code'],tail_seconds=B['prompt']['seconds'],tail_setup=B['prompt']['setup_seconds'],previous_prefix_timeout=True,raw_full_score_repeated=False,display_intervals='outward float widening per chunk, exact counts');A['prompt']['seconds']+=B['prompt']['seconds'];A['seconds']+=B['seconds'];Path('clutrr_phase68_final_test_result.json').write_text(json.dumps(A,indent=2));print({k:(v['evaluated'],v['correct_lower'],v['correct_upper'],v['mean_raw_correct'])for k,v in C['all'].items()})
