from phase107_public_store import *
from pathlib import Path
import json,time,hashlib,resource
from phase79_context_fit import disp
def fit(cp_path,out):
 t=perf_counter();cp=Path(cp_path).read_bytes();writer,mode,rn,rd=public_read(cp);base,_,_=provider_read(writer);m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];s,_=run('./libpublic_store.so',writer,mode,rn,rd,raw,m['offsets'],mem,300.,fee=len(cp)-len(base))
 z={'scope':'FIT-only matched deterministic public-store PMR1 actual same law score and code fee; no test','mode':mode,'reader_num':rn,'reader_den':rd,'code_bytes':len(cp),'cp_sha':hashlib.sha256(cp).hexdigest(),'writer_sha':hashlib.sha256(writer).hexdigest(),'raw_gain':disp(s['relative']),'paid_gain':disp(s['paid']),'stats':s,'source_sha':m['sha'],'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};Path(out).write_text(json.dumps(z,indent=2));print({k:v for k,v in z.items()if k!='stats'})
if __name__=='__main__':
 import sys
 fit(*sys.argv[1:])
