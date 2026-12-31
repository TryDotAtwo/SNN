"""Source-only whole raw loss/physical code gate selection, single vs consensus."""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
import json,hashlib
from dm_math_phase70_model import Composition
from semantic_shared_renewal_io import Prepared,nsl_counts
from raw_semantic_gate_select_world import logR,logS
from raw_semantic_prompt_affine_assay import logb
raw=Path('dm_math_phase70_fit.raw').read_bytes();P=json.load(open('dm_math_phase70_raw_ppm_result.json'));d=P['base'];k=P['best'];B=Path('dm_math_phase70_raw_ppm_copy.bin').read_bytes()if P['accepted']else Path('dm_math_phase70_raw_ppm_base.bin').read_bytes();M=Composition.read(Path('dm_math_phase70_single_compact.head').read_bytes());C=Composition.read(Path('dm_math_phase70_consensus_compact.head').read_bytes());M.base=C.base=B;z=M.wire();ns=Path('dm_math_phase70_single.nsl').read_bytes();assert ns==Path('dm_math_phase70_consensus.nsl').read_bytes();A,_=nsl_counts(ns);assert A==11187
# Available memory measured at runtime; reuse actual completed native budget.
avail=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;old=json.load(open('dm_math_phase69_frozen.json'));mem=min(avail,old.get('native_memory',4175235072));sec=old.get('native_seconds',83.846);u=perf_counter();N=Prepared('./libsemantic_shared_renewal_io.so',raw,d['depth'],d['capacity'],k['K']if P['accepted']else 1,k['a']if P['accepted']else 1,k['b']if P['accepted']else 0,mem,sec);t=perf_counter();end=t+sec;R=[];E=[];best=None
G=[(1,127),(1,16383),(1,1)]+[(1,(1<<(7*i))-1)for i in range(3,10)];seen=set();M.gate=(1,1);q=N.oracle(ns,len(M.wire())-len(B),end-perf_counter());upper=logS(q['relative_paid_upper'],True)
for a,b in G:
 if (a,b)in seen:continue
 seen.add((a,b));M.gate=(a,b);cp=M.wire();v=upper-8*(len(cp)-len(z));g=F(b,a+b)
 for r in R:
  h=F(r['gate'][1],sum(r['gate']));w=max(g/h,(1-g)/(1-h),F(1));v=min(v,F(r['paid_exact'][1])+8*(r['bytes']-len(cp))+A*logb(w)[1])
 if best and v<=F(best['paid_exact'][0]):E.append(dict(gate=[a,b],upper=str(v)));continue
 if perf_counter()>=end:break
 q=N.score(ns,a,b,len(cp)-len(B),end-perf_counter());v=logR(q['relative_paid']);r=dict(gate=[a,b],bytes=len(cp),paid_exact=list(map(str,v)),paid_gain=list(map(float,v)),seconds=q['seconds'],sha=hashlib.sha256(cp).hexdigest());R.append(r);print(r,flush=True)
 if best is None or v[0]>F(best['paid_exact'][1]):best=r;Path('dm_math_phase70_selected.bin').write_bytes(cp)
N.close();assert best;C.gate=tuple(best['gate']);cp=C.wire();Path('dm_math_phase70_consensus.bin').write_bytes(cp);dr=len(cp)-best['bytes'];F0=[F(x)-8*dr for x in best['paid_exact']];O=dict(scope='source equal raw law, single shortest vs complete version-space consensus, physical CP fee',baseline_bytes=len(B),single_bytes=best['bytes'],consensus_bytes=len(cp),source_matches=A,rows=R,excluded=E,best=best,consensus_paid=list(map(float,F0)),consensus_paid_exact=list(map(str,F0)),seconds=perf_counter()-t,full_seconds=perf_counter()-u,native_memory=mem,native_seconds=sec);Path('dm_math_phase70_score.json').write_text(json.dumps(O,indent=2));print('BEST',best,'consensus',O['consensus_paid'],flush=True)
