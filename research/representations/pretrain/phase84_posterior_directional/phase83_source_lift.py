from pathlib import Path
import json,time,resource,hashlib
import numpy as np
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from semantic_context_posterior import Posterior
from semantic_context_lift import lift
from phase79_context_fit import disp,parse_base
from phase79_context_attention_model import ContextAttention
def mid(a):
 v=np.ctypeslib.as_array(a)
 lo=np.ldexp(v['lo']['m'].astype(np.float64),v['lo']['e'].astype(np.int64))
 hi=np.ldexp(v['hi']['m'].astype(np.float64),v['hi']['e'].astype(np.int64))
 return (lo+hi)/2
def run():
 raw=Path('phase79_pg244_fit.raw').read_bytes();base=Path('phase79_pg244_ppm_copy.bin').read_bytes();eq=ContextAttention.read(Path('phase79_context_attention_selected.bin').read_bytes())
 d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(eq.base);assert eq.depth==1
 hist=json.load(open('phase79_pg244_ppm_result.json'));budget=hist['full_seconds'];mem=hist['AS_cap'];t=time.monotonic();remain=lambda:max(0.,budget-(time.monotonic()-t))
 lib='./libsemantic_context_posterior.so';P=Prepared(lib,raw,d,cap,K,a,b,mem,remain());R=RankBank(P,lib,1,mem,remain());X=R.context(1,mem,remain());M=MultiIndex([X])
 post=Posterior(M,(eq.ticket,),ga,gb,mem,remain());E=post.export(mem,remain(),counts=False,arc_posterior=False,literal=False)
 off=np.ctypeslib.as_array(E.off);cnt=np.diff(off);flat=mid(E.lambda_complete);Ld=mid(E.lambda_denom);Ls=mid(E.lambda_strict)
 N=len(raw);L=np.zeros((K,N),np.float64)
 for l in range(1,K+1):
  ix=np.flatnonzero(cnt>=l);L[l-1,ix]=flat[(off[ix]+l-1).astype(np.int64)]
 Q=np.empty(N,np.uint32);Q[0]=NIL;Q[1:]=np.frombuffer(raw,dtype=np.uint8)[:-1]
 # Explicit combined named cap: resident prepared/rank/index and posterior/export excluded from lift's own named scratch.
 resident=R.plan['named']+R.index_named+R.aux_named+P.plan['copy_named_peak']+P.plan['ppm_capacity']
 W,stats=lift(R,'./libsemantic_context_lift.so',Q,Q,256,256,L,Ld,Ls,mem-resident,remain())
 np.save('phase83_lift_matrix.npy',W)
 out={'scope':'FIT only exact all-use current posterior R32 enclosures and exact grouped causal donor counts; FP midpoint derivative proposal, not exact acceptance','source_sha':hashlib.sha256(raw).hexdigest(),'model_sha':hashlib.sha256(eq.wire()).hexdigest(),'posterior':post.plan,'export':E.stats,'lift':stats,'resident_bound':resident,'shape':list(W.shape),'lambda_complete_entries':len(flat),'nonzero':int(np.count_nonzero(W)),'diagonal_sum':float(np.trace(W)),'maxdiag':float(np.max(np.diag(W))),'mindiag':float(np.min(np.diag(W))),'elapsed_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase83_source_lift_result.json').write_text(json.dumps(out,indent=2));print({k:out[k]for k in ('lambda_complete_entries','nonzero','diagonal_sum','maxdiag','mindiag','elapsed_s','peak_rss_kib')})
 del off,cnt,flat,Ld,Ls,L,Q,W
 E.close();post.close();X.close();R.close();P.close()
if __name__=='__main__':run()
