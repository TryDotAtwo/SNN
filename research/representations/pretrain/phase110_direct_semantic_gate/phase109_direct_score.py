from phase109_direct_provider import *
from phase79_context_fit import disp
import json,time,hashlib,resource
def fit(cp_path,out):
 t=perf_counter();cp=Path(cp_path).read_bytes();w,dn,dd=direct_read(cp);base,_,_=provider_read(w);m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];s=run('./libdirect_provider.so',w,dn,dd,raw,m['offsets'],mem,bud,fee=len(cp)-len(base))
 r={'scope':'FIT-only actual direct+relative gate same causal writer, exact full raw marginal and code fee, no test','direct_num':dn,'direct_den':dd,'cp_bytes':len(cp),'cp_sha':hashlib.sha256(cp).hexdigest(),'writer_sha':hashlib.sha256(w).hexdigest(),'raw_gain':disp(s['relative']),'paid_gain':disp(s['paid']),'stats':s,'source_sha':m['sha'],'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};Path(out).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k!='stats'})
if __name__=='__main__':
 import sys
 fit(*sys.argv[1:])
