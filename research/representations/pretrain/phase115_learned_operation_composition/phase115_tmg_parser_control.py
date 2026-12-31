"""Strong grammar-compiled operation map inside proper TMG language model.
Map learned from raw source TCB1, never hidden evaluator oracle.
Source actual rate and whole raw replay; separate from generic learner."""
from pathlib import Path
from fractions import Fraction as F
import json,time,hashlib,resource
from phase112_multitransducer import *
from phase115_public_compiler import read as parser_read
from multi_transducer_select_v2 import Summary,candidate
from phase79_context_fit import disp
from phase100_neutral_lift_check import ep
def fit():
 t=perf_counter();inc=Path('phase109_root_direct_candidate.bin').read_bytes();base,*_=fields(inc);parser=Path('phase115_public_compiler.bin').read_bytes();sep,T=parser_read(parser)
 mp=tuple(sorted((a,b)for a,b in T.items()if a!=b));m=json.load(open('phase115_control_train_meta.json'));raw=Path('phase115_control_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];P=NativeMulti('./libmultitransducer.so',inc,raw,m['offsets'],mem,300.);q=P.query(mp);terms=P.terms(mp,q.terms)
 S=Summary(tuple(map(ep,q.D.pair())),tuple(map(ep,q.debit.M.pair())),tuple(map(ep,q.debit.E.pair())),q.terms)
 def wire(p,q):return tmg_wire(inc,p,q.numerator,q.denominator)
 row=candidate(mp,S,terms,wire,len(inc),deadline=t+300,certificate=False);P.close()
 if row['status']!='proposed':raise Unresolved(('grammar-compiled map source rate',row['status']))
 q=row['rate'];cp=wire(mp,q);Path('phase115_parser_tmg.bin').write_bytes(cp)
 s=score_multi('./libmultitransducer.so',inc,mp,q.numerator,q.denominator,raw,m['offsets'],mem,300.-(perf_counter()-t),fee=len(cp)-len(base),code=cp)
 out={'scope':'Strong raw task grammar compiled map inside same proper TMG direct operation law, actual rate source-only, no oracle, not generic raw learner','source_sha':m['sha'],'parser_sha':hashlib.sha256(parser).hexdigest(),'cp_sha':hashlib.sha256(cp).hexdigest(),'cells':len(mp),'rate':str(q),'code_bytes':len(cp),'source_raw_gain':disp(s['relative']),'source_paid_gain':disp(s['paid']),'numeric_wis_proposal':row['numeric_wis'],'native':s,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};Path('phase115_parser_tmg_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='native'})
if __name__=='__main__':fit()
