from pathlib import Path
import json,hashlib,time,resource
from semantic_shared_renewal_io import Prepared
from semantic_context_copy import RankBank
from phase79_context_attention_model import ContextAttention,parse_base
from phase79_context_fit import disp
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
 m=json.load(open('phase79_frozen_manifest.json'))
 for p,h in m['files'].items():
  assert sha(p)==h,p
 raw=Path('phase79_pg2097_test.raw').read_bytes()
 base=Path('phase79_pg244_ppm_copy.bin').read_bytes(); wire=Path('phase79_context_attention_selected.bin').read_bytes()
 q=ContextAttention.read(wire);d,cap,K,a,b=parse_base(base);d2,cap2,K2,a2,b2=parse_base(q.base)
 assert (d,cap,K)==(d2,cap2,K2)
 hist=json.load(open('phase79_pg244_ppm_result.json'))
 # Same measured source resource budget, scaled only by actual holdout length.
 budget=hist['full_seconds']*len(raw)/json.load(open('phase79_pg244_fit_meta.json'))['fit_bytes']
 mem=hist['AS_cap']; t=time.monotonic();remaining=lambda:max(0.,budget-(time.monotonic()-t))
 lib='./libsemantic_context_copy.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remaining())
 R=RankBank(P,lib,q.depth,mem,remaining())
 X=R.context(q.depth,mem,remaining())
 # Control: same learned outer gate but no context weighting.
 offers=[(q.ticket,a2,b2,len(wire)-len(base)),(0,a2,b2,len(q.base)-len(base))]
 Z,S=X.score(offers,mem,remaining())
 out=dict(scope='Frozen two book holdout raw likelihood, fresh BOS; no model or gate selection',raw_bytes=len(raw),raw_sha=hashlib.sha256(raw).hexdigest(),baseline_log_mass=disp(P.plan['baseline']),selected_log_mass=disp(Z[0]['raw']),gate_control_log_mass=disp(Z[1]['raw']),paid_gain=disp(Z[0]['relative_paid']),gate_control_paid_gain=disp(Z[1]['relative_paid']),frozen_manifest_sha=sha('phase79_frozen_manifest.json'),prep=P.plan,rank=R.plan,index=X.plan,score=S,certified=Z,seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase79_context_test_result.json').write_text(json.dumps(out,indent=2))
 X.close();R.close();P.close()
if __name__=='__main__':run()
