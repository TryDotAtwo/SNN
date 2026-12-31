"""Source-only empirical representation collision / reuse diagnostic.
No test prompts, labels or tuned models. Report aggregate counts only.
"""
from collections import Counter,defaultdict
from pathlib import Path
from math import log2
from time import perf_counter
import json
from clutrr_phase68_schema import Schema,records
from clutrr_phase68_heads import features,predict
from clutrr_phase68_compact import Compact
from clutrr_phase68_additive import lexical,Head as Additive
from clutrr_lexical_compact import CompactLatent
from clutrr_lexical import path_features

def sig_counts(G):
 N=sum(sum(c.values())for c in G.values());acc=0;repeated=conflicted=conflict_cells=single=lo=hi=0;h=0.;repeat_errors=0
 for c in G.values():
  n=sum(c.values());m=max(c.values());acc+=m;h+=sum(v*log2(n/v)for v in c.values())
  if n==1:single+=1;continue
  repeated+=n;repeat_errors+=n-m
  if len(c)>1:conflict_cells+=1;conflicted+=n
  # Empirical leave-one-out plurality; no claim statistical cert or test.
  for y,v in c.items():
   d=Counter(c);d[y]-=1;m0=max(d.values());L=[k for k,w in d.items()if w==m0 and w>0];lo+=v*(L==[y]);hi+=v*(y in L)
 return dict(records=N,distinct=len(G),singleton_records=single,repeated_records=repeated,conflicting_cells=conflict_cells,conflicting_records=conflicted,oracle_correct=acc,unavoidable_fit_errors=N-acc,empirical_entropy_bits=h,repeat_oracle_errors=repeat_errors,repeat_loo_plurality_lower=lo,repeat_loo_plurality_upper=hi)

def main():
 t=perf_counter();R=list(records(Path('clutrr_phase68_fit.raw').read_bytes()));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());G=defaultdict(lambda:defaultdict(Counter));M={k:Compact.read(Path('clutrr_phase68_'+k+'_compact_selected.bin').read_bytes())for k in ('global','path','bag')};A=Additive.read(Path('clutrr_phase68_additive_newselected.bin').read_bytes());L=CompactLatent.read(Path('clutrr_phase68_latent_compact_selected.bin').read_bytes());no=0
 for i,w,q,y in R:
  paths,k=S.parse(w,q);no+=paths is None
  O={}
  for m in M:
   x=features(S,w,q,m);O[m+'_full']=x;O[m+'_selected_law']=predict(M[m].T,x)
  a=lexical(S,w,q);O['additive_full']=tuple(sorted(a.items()));O['additive_active']=tuple((f,a.get(f,0))for f in sorted(A.rows));O['additive_selected_law']=A.predict(a)
  if paths is None:O['ordered_full']=None
  else:O['ordered_full']=tuple(sorted(path_features(p)for p in paths))
  O['latent_selected_law']=L.laws([(w,q)])[0]
  for m,z in O.items():G[m][z][y]+=1
 J=dict(scope='empirical source only, exact feature signature equivalence and in-sample upper ceiling; unseen signatures unknown; repeat LOOC plurality not independent test',records=len(R),disconnected=no,rows={m:sig_counts(v)for m,v in G.items()},seconds=perf_counter()-t);Path('clutrr_phase71_collision.json').write_text(json.dumps(J,indent=2));print({k:(v['distinct'],v['repeated_records'],v['conflicting_records'],v['oracle_correct'],v['repeat_loo_plurality_lower'],v['repeat_loo_plurality_upper'])for k,v in J['rows'].items()},flush=True)
if __name__=='__main__':main()
