from pathlib import Path
import numpy as np,json,time,resource,hashlib
from semantic_shared_renewal_io import Prepared,Unresolved
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from phase82_multikey_model import MultiKey,Feature
from phase79_context_fit import disp,parse_base
def run():
 m=json.load(open('phase82_feature_menu.json'));hist=json.load(open('phase79_pg244_ppm_result.json'))
 raw=Path('phase79_pg244_fit.raw').read_bytes();base=Path('phase79_pg244_ppm_copy.bin').read_bytes();eq=MultiKey.read(Path('phase79_context_attention_selected.bin').read_bytes())
 d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(eq.base);f0,u0=eq.heads[0];assert f0.d==1
 budget=hist['full_seconds'];mem=hist['AS_cap'];t=time.monotonic();remaining=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_multi.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remaining());R=RankBank(P,lib,1,mem,remaining())
 X0=R.context(1,mem,remaining())
 w=np.frombuffer(raw,dtype=np.uint8);L=np.arange(256,dtype=np.uint32)
 for x,y in m['q_donor_equal_map']:L[x]=NIL if y==256 else y
 keys=[NIL]+list(map(int,L[w[:-1]]));X1=R.context_keys(keys,mem,remaining())
 M=MultiIndex([X0,X1]);offers=[((u0,0),ga,gb,len(eq.wire())-len(base))]
 offers.extend(((u0,int(c['u'])),ga,gb,c['code_bytes']-len(base))for c in m['offers'])
 Z,stats=M.score(offers,mem,remaining());ref=disp(Z[0]['relative_paid']);rows=[]
 for c,z in zip(m['offers'],Z[1:]):
  q=disp(z['relative_paid']);rows.append({'u':c['u'],'code_bytes':c['code_bytes'],'relative_paid':z['relative_paid'],'gain_vs_original':q,'gain_vs_equality':[q[0]-ref[1],q[1]-ref[0]]})
 best=max(rows,key=lambda x:x['gain_vs_equality'][0]);sel=next(x for x in m['offers'] if x['u']==best['u'])
 if best['gain_vs_equality'][0]>0:Path('phase82_preliminary_selected.bin').write_bytes(bytes.fromhex(sel['wire_hex']))
 out={'scope':'FIT only actual full causal latent raw mass for 20 multihead candidates, fixed incumbent and gate; actual code fee, no test','reference':ref,'best':best,'rows':rows,'stats':stats,'prep':P.plan,'index0':X0.plan,'index1':X1.plan,'elapsed_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase82_feature_fit_result.json').write_text(json.dumps(out,indent=2));print(best,out['elapsed_s'],flush=True)
 X1.close();X0.close();R.close();P.close()
if __name__=='__main__':run()
