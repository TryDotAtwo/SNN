from mixed_frame_phase73_known_control import *
from mixed_frame_phase73_score import BatchPrepared,Unresolved,logR,h,avail
from mixed_frame_phase73_discover import module_cps
from pathlib import Path
from time import perf_counter
import json
if __name__=='__main__':
 t=perf_counter();raw=Path('mixed_frame_phase73_fit.raw').read_bytes();J=json.load(open('mixed_frame_phase73_raw_ppm_result.json'));d=J['base'];k=J['best'];B=Path('mixed_frame_phase73_raw_ppm_copy.bin').read_bytes();M=KnownFrame(B,tuple(sorted(module_cps())),(1,1));ns,meta=M.table(raw);led=perf_counter()-t;P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,d['depth'],d['capacity'],k['K'],k['a'],k['b'],avail(),83.846*len(raw)/435204);u=perf_counter();G=((1,1),(1,127),(1,16383),(127,1));C=[(0,a,b,len(KnownFrame(B,M.modules,(a,b)).wire())-len(B))for a,b in G];R,S=P.batch([ns],C,avail(),83.846*len(raw)/435204,'auto');P.close();best=None;rows=[]
 for (i,a,b,f),v in zip(C,R):
  z=KnownFrame(B,M.modules,(a,b)).wire();g=logR(v['relative_paid']);r=dict(gate=[a,b],bytes=len(z),paid_exact=list(map(str,g)),paid_gain=list(map(float,g)),sha=h(z));rows.append(r)
  if best is None or g[0]>F(best['paid_exact'][1]):best=r;Path('mixed_frame_phase73_known_selected.bin').write_bytes(z)
 O=dict(scope='explicit known Q/A frame control source, no learner/oracle, same base/modules and actual code',source=meta,best=best,rows=rows,batch=S,ledger_seconds=led,prepare_seconds=u-t-led,seconds=perf_counter()-t);Path('mixed_frame_phase73_known_score_result.json').write_text(json.dumps(O,indent=2));print(O['best'],meta,O['seconds'],flush=True)
