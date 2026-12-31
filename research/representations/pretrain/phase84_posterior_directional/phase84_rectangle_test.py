from pathlib import Path
import json,time,resource,hashlib,numpy as np
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from phase84_rectangle_model import Rectangle
from phase79_context_attention_model import ContextAttention
from phase79_context_fit import disp,parse_base,lg
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
 m=json.load(open('phase84_frozen_manifest.json'))
 for p,h in m['files'].items():assert sha(p)==h,p
 raw=Path('phase84_pg1342_test.raw').read_bytes();base=Path('phase79_pg244_ppm_copy.bin').read_bytes();old=ContextAttention.read(Path('phase79_context_attention_selected.bin').read_bytes());selected=Rectangle.read(Path('phase84_preliminary_selected.bin').read_bytes());strong=ContextAttention.read(bytes.fromhex(json.load(open('phase83_split_fit_result.json'))['best_uniform']['wire_hex']))
 d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(old.base);_,_,_,sa,sb=parse_base(strong.base);_,_,_,ra,rb=parse_base(selected.base)
 h=json.load(open('phase79_pg244_ppm_result.json'));budget=h['full_seconds']*len(raw)/248996;mem=h['AS_cap'];t=time.monotonic();remain=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_multi.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remain());R=RankBank(P,lib,1,mem,remain());X0=R.context(1,mem,remain())
 Q=np.empty(len(raw),np.uint32);Q[0]=NIL;Q[1:]=np.frombuffer(raw,dtype=np.uint8)[:-1]
 q=np.where(np.isin(Q,np.array(selected.query,np.uint32)),1,NIL);k=np.where(np.isin(Q,np.array(selected.donor,np.uint32)),1,NIL)
 X1=R.context_dual(list(map(int,k)),list(map(int,q)),mem,remain());M=MultiIndex([X0,X1])
 C=[((old.ticket,0),ga,gb,len(old.wire())-len(base)),((strong.ticket,0),sa,sb,len(strong.wire())-len(base)),((selected.old_ticket,selected.ticket),ra,rb,len(selected.wire())-len(base))]
 Z,S=M.score(C,mem,remain());g=[disp(z['relative_paid'])for z in Z];rawg=[disp(z['raw'])for z in Z]
 nll=[lg(P.plan['base_inverse'][0])-disp(P.plan['baseline'])[1],lg(P.plan['base_inverse'][1])-disp(P.plan['baseline'])[0]]
 out={'scope':'actual fresh frozen independent author test; no new fit, three physically priced arms and original AIPC baseline','raw_bytes':len(raw),'raw_sha':hashlib.sha256(raw).hexdigest(),'freeze_sha':sha('phase84_frozen_manifest.json'),'AIPC_raw_NLL':nll,'old_paid_gain':g[0],'strong_uniform_paid_gain':g[1],'rectangle_paid_gain':g[2],'rectangle_vs_strong_paid':[g[2][0]-g[1][1],g[2][1]-g[1][0]],'rectangle_vs_old_paid':[g[2][0]-g[0][1],g[2][1]-g[0][0]],'rectangle_vs_strong_raw':[rawg[2][0]-rawg[1][1],rawg[2][1]-rawg[1][0]],'old_raw_NLL':[lg(P.plan['base_inverse'][0])-rawg[0][1],lg(P.plan['base_inverse'][1])-rawg[0][0]],'stats':S,'prep':P.plan,'exact':Z,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase84_rectangle_test_result.json').write_text(json.dumps(out,indent=2));X1.close();X0.close();R.close();P.close()
if __name__=='__main__':run()
