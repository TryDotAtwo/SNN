"""FIT-only dynamic answer emission, exact shared whole raw score.
Lexical classifiers have same raw source law; actual code fee separately.
"""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
import json,hashlib
from dm_math_phase69_model import Model
from dm_math_phase69_lexical import read as lexread
from semantic_shared_renewal_io import Prepared,Unresolved,nsl_counts
from raw_semantic_gate_select_world import logR,logS
from raw_semantic_prompt_affine_assay import logb
from raw_lexical_odds import put
raw=Path('dm_math_phase69_fit.raw').read_bytes();P=json.load(open('dm_math_phase69_raw_ppm_result.json'));d=P['base'];k=P['best'];B=Path('dm_math_phase69_raw_ppm_copy.bin').read_bytes()if P['accepted']else Path('dm_math_phase69_raw_ppm_base.bin').read_bytes();M=Model.read(Path('dm_math_phase69_direct.head').read_bytes());M.base=B;D=M.wire();J=json.load(open('dm_math_phase69_operations_result.json'))['best'];w=Path('dm_math_phase69_lexical_tree.bin').read_bytes();T,p=lexread(w);assert p==len(w);Y=[tuple(bytes.fromhex(v)for v in x['template'])for x in J['operation_codes']];assert all(T.pred(q)==M.ops.index(bytes.fromhex(x['cp']))for q,x in zip(Y,J['operation_codes']));M.lexical=b'\x01'+w;M.__dict__.pop('lexical_model',None);z=M.wire();assert Model.read(z).wire()==z;ns=Path('dm_math_phase69_direct.nsl').read_bytes();A,_=nsl_counts(ns);assert A==12260;# same causal semantics for all observed template keys, exact table reuse
N=Prepared('./libsemantic_shared_renewal_io.so',raw,d['depth'],d['capacity'],k['K']if P['accepted']else 1,k['a']if P['accepted']else 1,k['b']if P['accepted']else 0,4175235072,83.846);t=perf_counter();end=t+83.846;R=[];E=[];best=None
G=[(1,127),(1,16383),(1,1)]+[(1,(1<<(7*i))-1)for i in range(3,10)];seen=set();M.gate=(1,1);q=N.oracle(ns,len(M.wire())-len(B),end-perf_counter());upper=logS(q['relative_paid_upper'],True)
for a,b in G:
 if (a,b)in seen:continue
 seen.add((a,b));M.gate=(a,b);cp=M.wire();u=upper-8*(len(cp)-len(z));g=F(b,a+b)
 for r in R:
  h=F(r['gate'][1],sum(r['gate']));v=max(g/h,(1-g)/(1-h),F(1));u=min(u,F(r['paid_exact'][1])+8*(r['bytes']-len(cp))+A*logb(v)[1])
 if best and u<=F(best['paid_exact'][0]):E.append(dict(gate=[a,b],upper=str(u)));continue
 if perf_counter()>=end:break
 q=N.score(ns,a,b,len(cp)-len(B),end-perf_counter());v=logR(q['relative_paid']);r=dict(gate=[a,b],bytes=len(cp),paid_exact=list(map(str,v)),paid_gain=list(map(float,v)),seconds=q['seconds'],sha=hashlib.sha256(cp).hexdigest());R.append(r);print(r,flush=True)
 if best is None or v[0]>F(best['paid_exact'][1]):best=r;Path('dm_math_phase69_selected.bin').write_bytes(cp)
N.close();M.gate=tuple(best['gate']);M.lexical=Model.read(D).lexical;cp=M.wire();delta=len(cp)-best['bytes'];Path('dm_math_phase69_direct_control.bin').write_bytes(cp);F0=[F(x)-8*delta for x in best['paid_exact']];O=dict(scope='source dynamic raw exact law, same template groundings; direct vs learned lexical tree code, NSL byte-equivalent by classification on all source templates',baseline_bytes=len(B),tree_bytes=best['bytes'],direct_bytes=len(cp),source_matches=A,rows=R,excluded=E,best=best,direct_paid=list(map(float,F0)),direct_paid_exact=list(map(str,F0)),seconds=perf_counter()-t);Path('dm_math_phase69_score.json').write_text(json.dumps(O,indent=2));print('BEST',best,flush=True)
