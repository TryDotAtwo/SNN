from pathlib import Path
import json,time,resource,hashlib,numpy as np
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from phase84_rectangle_model import Rectangle
from phase79_context_attention_model import ContextAttention
from phase79_context_fit import disp,parse_base,lg
def run():
 j=json.load(open('phase85_transformer_result.json'));raw=Path('phase85_transformer_common_prefix.raw').read_bytes()
 assert len(raw)==j['common_bytes']and hashlib.sha256(raw).hexdigest()==j['common_sha']
 base=Path('phase79_pg244_ppm_copy.bin').read_bytes();old=ContextAttention.read(Path('phase79_context_attention_selected.bin').read_bytes());sel=Rectangle.read(Path('phase84_preliminary_selected.bin').read_bytes())
 d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(old.base);_,_,_,ra,rb=parse_base(sel.base);mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];budget=j['budget_s'];t=time.monotonic();remain=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_multi.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remain());R=RankBank(P,lib,1,mem,remain());X0=R.context(1,mem,remain())
 W=np.empty(len(raw),np.uint32);W[0]=NIL;W[1:]=np.frombuffer(raw,dtype=np.uint8)[:-1]
 q=np.where(np.isin(W,np.array(sel.query,np.uint32)),1,NIL);k=np.where(np.isin(W,np.array(sel.donor,np.uint32)),1,NIL)
 X1=R.context_dual(list(map(int,k)),list(map(int,q)),mem,remain());M=MultiIndex([X0,X1])
 Z,S=M.score([((old.ticket,0),ga,gb,len(old.wire())-len(base)),((sel.old_ticket,sel.ticket),ra,rb,len(sel.wire())-len(base))],mem,remain())
 inv=disp(P.plan['base_inverse'])
 def nll(z):
  z=disp(z);return [inv[0]-z[1],inv[1]-z[0]]
 arms=[('original AIPC',nll(P.plan['baseline']),len(base)),('frozen KAT1',nll(Z[0]['raw']),len(old.wire())),('frozen RKT1',nll(Z[1]['raw']),len(sel.wire()))]
 rows=[{'model':name,'raw_NLL_bits':v,'raw_bpb':[x/len(raw)for x in v],'checkpoint_bytes':n,'full_checkpoint_paid_bpb':[(x+8*n)/len(raw)for x in v]}for name,v,n in arms]
 out={'scope':'same exact byte prefix of already-scored Darwin, causal adaptive state vs pretrained canonical-token path; no matched training or prior-exposure claim','raw_bytes':len(raw),'sha':j['common_sha'],'transformer_canonical_bpb':j['canonical_bpb'],'byte_models':rows,'exact':Z,'stats':S,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase85_common_byte_score_result.json').write_text(json.dumps(out,indent=2));print(rows)
 X1.close();X0.close();R.close();P.close()
if __name__=='__main__':run()
