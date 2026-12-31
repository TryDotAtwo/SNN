"""Frozen Phase79 architecture transfer test on a distinct author/genre, no fitting."""
from pathlib import Path
import json,hashlib,time,resource
from semantic_shared_renewal_io import Prepared
from semantic_context_copy import RankBank
from phase79_context_attention_model import ContextAttention,parse_base
from phase79_context_fit import disp,lg
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
 m=json.load(open('phase81_transfer_freeze.json'))
 for p,h in m['files'].items():assert sha(p)==h,p
 raw=Path('phase81_pg1228_test.raw').read_bytes()
 base=Path('phase79_pg244_ppm_copy.bin').read_bytes();wire=Path('phase79_context_attention_selected.bin').read_bytes()
 q=ContextAttention.read(wire);d,cap,K,a,b=parse_base(base);d2,cap2,K2,a2,b2=parse_base(q.base);assert(d,cap,K)==(d2,cap2,K2)
 h=json.load(open('phase79_pg244_ppm_result.json'));budget=h['full_seconds']*len(raw)/248996;mem=h['AS_cap']
 t=time.monotonic();remain=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_copy.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remain());R=RankBank(P,lib,q.depth,mem,remain());X=R.context(q.depth,mem,remain())
 offers=[(q.ticket,a2,b2,len(wire)-len(base)),(0,a2,b2,len(q.base)-len(base))]
 Z,S=X.score(offers,mem,remain())
 nll=[lg(P.plan['base_inverse'][0])-disp(P.plan['baseline'])[1],lg(P.plan['base_inverse'][1])-disp(P.plan['baseline'])[0]]
 out={'scope':'fresh independent author and genre; frozen Phase79 model & original baseline, causal scores only, no re-fit','raw_bytes':len(raw),'raw_sha':hashlib.sha256(raw).hexdigest(),'baseline_raw_NLL':nll,'baseline_log_mass':disp(P.plan['baseline']),'selected_log_mass':disp(Z[0]['raw']),'paid_gain':disp(Z[0]['relative_paid']),'gate_only_paid_gain':disp(Z[1]['relative_paid']),'freeze_sha':sha('phase81_transfer_freeze.json'),'prep':P.plan,'rank':R.plan,'index':X.plan,'score':S,'exact':Z,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase81_transfer_result.json').write_text(json.dumps(out,indent=2));X.close();R.close();P.close()
if __name__=='__main__':run()
