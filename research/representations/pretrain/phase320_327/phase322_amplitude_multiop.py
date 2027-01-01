"""Same actual multi-operation candidate, stronger general amplitude chart.
No new code predicates, no source/architecture replay, no heldout.
"""
from pathlib import Path
import json,hashlib,time,resource,sys
from latent_stack_content import Model
from latent_free_terms import head_model
from sparse_relative_heads import PackedSource,decoded_color_score
from sparse_relative_heads_native import Native
from sparse_amplitude_bins import Fit
from joint_latent_parse import Limits
from predictive_state_operations import Work
from phase315_content_source import read

def main(seconds,cells,out):
 t=time.perf_counter();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());R=json.loads(Path('phase320_multiop_fit.json').read_text());N=J['events'];assert R['events']==N and R['candidate'];cp=Path('phase320_multiop_fit.proposal.private.bin').read_bytes();assert hashlib.sha256(cp).hexdigest()==R['candidate']['cp_sha256'];M=Model.read(cp);Z=head_model(M,{});C=Path('phase320_multiop_fit.colors.private.bin').read_bytes();assert len(C)==4*N;Y=read(J['columns']['y']);I=read(J['columns']['inverse']);s=bytes.fromhex(J['binding']['source_jsonl_sha256']);o=bytes.fromhex(J['binding']['old_sha256']);assert hashlib.sha256(M.old).digest()==o;D=1+3*N*258//16;cap=N*(16*D.bit_length()*(D*258).bit_length()+64*258);L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);P=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True);S=P.S;req=int(R['reference_paid'][1]*S);assert req/S==R['reference_paid'][1];lib='./libsparse_relative_heads_bins.so'
 with Fit(P,lib,owner_certified=True)as F:
  Q=F.fit(Z,C,required=req,owner_certified=True,refit_sparse=True);b=Q['best'];stats=dict(Q['amplitude']);stats['uniform_gap_bits']=stats.pop('uniform_gap')/S;r=dict(scope='actual same fixed multi-op structure and source trajectory; general amplitude envelope with exact native source points; no new architecture or heldout',events=N,reference_paid=R['reference_paid'],previous_candidate_paid=R['candidate']['paid'],neutral_bytes=len(Z.wire()),paid_upper=Q['paid_upper']/S,excluded=Q['excluded'],amplitude=stats,offers=len(Q['offers']),new_candidate=None)
  if b:
   X=Model.read(b['cp']);assert X.structural()==Z.structural() and X.ops==Z.ops and X.prior==Z.prior;q=decoded_color_score(P,X,C,owner_certified=True,native=Native(lib));assert q['raw']==b['raw'] and q['paid']==b['paid'];r['new_candidate']=dict(cp_bytes=len(b['cp']),cp_sha256=hashlib.sha256(b['cp']).hexdigest(),raw=[v/S for v in q['raw']],paid=[v/S for v in q['paid']],strictly_better=q['paid'][0]>req)
   if q['paid'][0]>req:Path(out+'.proposal.private.bin').write_bytes(b['cp'])
  r.update(seconds=time.perf_counter()-t,named_work=W.n,limits=L.receipt(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out+'.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
