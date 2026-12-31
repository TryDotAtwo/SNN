from pathlib import Path
from semantic_shared_renewal_io import Prepared,Unresolved
from semantic_context_copy_dual import RankBank
from phase80_directional_model import Directional
from phase79_context_fit import disp,parse_base
from phase79_context_attention_model import ContextAttention
import json,time,resource
def run():
 prop=json.load(open('phase80_directional_proposal.json'));hist=json.load(open('phase79_pg244_ppm_result.json'))
 raw=Path('phase79_pg244_fit.raw').read_bytes();base=Path('phase79_pg244_ppm_copy.bin').read_bytes();eq=Path('phase79_context_attention_selected.bin').read_bytes()
 q=ContextAttention.read(eq);d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(q.base)
 budget=hist['full_seconds'];mem=hist['AS_cap'];t=time.monotonic();remaining=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_copy_dual.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remaining());R=RankBank(P,lib,q.depth,mem,remaining())
 # Exact reference same full source model with frozen previously selected gate, ticket.
 X=R.context(q.depth,mem,remaining());v,s=X.score([(q.ticket,ga,gb,len(eq)-len(base))],mem,remaining());ref=disp(v[0]['relative_paid']);X.close()
 rows=[]
 for c in prop['candidates']:
  wire=bytes.fromhex(c['wire_hex']);m=Directional.read(wire);queries,donors=m.keys(raw)
  X=R.context_dual(list(map(int,donors)),list(map(int,queries)),mem,remaining())
  vv,s=X.score([(q.ticket,ga,gb,len(wire)-len(base))],mem,remaining());X.close()
  z=disp(vv[0]['relative_paid']);rows.append({'count':c['count'],'code_bytes':len(wire),'paid_gain_vs_uniform_original':z,'paid_gain_vs_equality':[z[0]-ref[1],z[1]-ref[0]],'exact_relative':vv[0]['relative_paid'],'stats':s})
  print(c['count'],rows[-1]['paid_gain_vs_equality'],flush=True)
 out={'scope':'root already-exposed FIT book only, exact full raw source score over seven source-proposed sparse asymmetric maps, fixed learned suffix/outer gate/ticket; no holdout evaluation','reference':ref,'rows':rows,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase80_directional_fit_result.json').write_text(json.dumps(out,indent=2));R.close();P.close()
if __name__=='__main__':run()
