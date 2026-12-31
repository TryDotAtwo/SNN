from pathlib import Path
import json,time,hashlib,resource,math,numpy as np
from phase89_smoothing import exact_score
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from phase84_rectangle_model import Rectangle
from phase79_context_fit import disp,parse_base
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def adaptive(raw,base,cp):
 q=Rectangle.read(cp);d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(q.base);mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];budget=json.load(open('phase79_pg244_ppm_result.json'))['full_seconds'];t=time.monotonic();remain=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_multi.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remain());R=RankBank(P,lib,1,mem,remain());X0=R.context(1,mem,remain());x=np.empty(len(raw),np.uint32);x[0]=NIL;x[1:]=np.frombuffer(raw,dtype=np.uint8)[:-1]
 D=np.where(np.isin(x,np.array(q.donor,np.uint32)),1,NIL);Q=np.where(np.isin(x,np.array(q.query,np.uint32)),1,NIL);X1=R.context_dual(list(map(int,D)),list(map(int,Q)),mem,remain());M=MultiIndex([X0,X1]);Z,S=M.score([((q.old_ticket,q.ticket),ga,gb,len(cp)-len(base))],mem,remain())
 inv=disp(P.plan['base_inverse']);z=disp(Z[0]['raw']);n=[inv[0]-z[1],inv[1]-z[0]];X1.close();X0.close();R.close();P.close();return n,time.monotonic()-t
def run():
 m=json.load(open('phase90_frozen_manifest.json'))
 for p,h in m['files'].items():assert sha(p)==h,p
 raw=Path('phase90_pg84_test.raw').read_bytes();frozen=Path('phase89_smoothed_selected.bin').read_bytes();base=Path('phase79_pg244_ppm_copy.bin').read_bytes();cp=Path('phase84_preliminary_selected.bin').read_bytes()
 # Fixed cold-start length comes from actual prior Qwen common-byte comparison.
 cold=json.load(open('phase85_transformer_result.json'))['common_bytes'];out=[];t=time.monotonic()
 for z in (raw[:cold],raw):
  ft=time.monotonic();f=exact_score(frozen,z);fs=time.monotonic()-ft;a,dt=adaptive(z,base,cp)
  x=(a[0]+a[1])/2;y=min(x,f);mix=y+1-math.log2(1+2**(-abs(x-f)))
  out.append({'bytes':len(z),'sha':hashlib.sha256(z).hexdigest(),'frozen_raw_NLL_numeric':f,'frozen_bpb':f/len(z),'adaptive_raw_NLL':a,'adaptive_bpb':[v/len(z)for v in a],'equal_model_mixture_raw_NLL_numeric':mix,'equal_mixture_bpb':mix/len(z),'frozen_score_s':fs,'adaptive_score_s':dt,'frozen_vs_adaptive_raw_bits':x-f,'frozen_code_paid_bpb_single_doc':(f+8*len(frozen))/len(z)});print(out[-1],flush=True)
 result={'scope':'fresh separate author, frozen persistent source-trained law and fixed adaptive donor baseline; no test model selection or count adaptation in frozen branch; exact rational frozen law/numerical logs, outward adaptive mass; equal document model mixture is theoretical proper code law','full_raw_sha':hashlib.sha256(raw).hexdigest(),'persistent_checkpoint_bytes':len(frozen),'adaptive_checkpoint_bytes':len(cp),'freeze_sha':sha('phase90_frozen_manifest.json'),'rows':out,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase90_frozen_persistent_test_result.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
