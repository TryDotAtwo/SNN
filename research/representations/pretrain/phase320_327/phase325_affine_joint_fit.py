"""Actual TRAIN joint affine GF(2) content-conditioned operation family.
One exact shared-coefficient residual objective optimum, then full paid
head fit on its actual complete point; no independent validation feedback.
"""
import json,time,hashlib,resource,sys
from pathlib import Path
from array import array
from phase315_content_source import KeyModel,rebase_model,ContentModel,read,PackedSource,Tangent,Limits,Work,decoded_color_score
from lcp_geometry_packet import restore,bind_reference
from latent_content_terms import interpret
from latent_source_residual import demand_chart
from latent_affine_cocycle import source_family,Chart,optimize,materialize
from latent_free_terms import head_model
from sparse_amplitude_bins import Fit
from sparse_relative_heads_native import Native
from joint_latent_parse import Refused

def main(seconds,cells,out):
 t=time.perf_counter();J=Path('phase314_global_target_ledger.private.json');B=json.loads(J.read_text());G=json.loads(Path('phase319_content_geometry_packet.geometry.private.json').read_text());A=json.loads(Path('phase319_content_geometry_packet.reference.private.json').read_text());N=B['events'];s=bytes.fromhex(G['source_token']);o=bytes.fromhex(G['old_token']);k=bytes.fromhex(G['schedule_token']);target=hashlib.sha256(J.read_bytes()).digest();assert s.hex()==B['binding']['source_jsonl_sha256']and o.hex()==B['binding']['old_sha256'];old=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(old).digest()==o;M=rebase_model(KeyModel.read(Path('phase306_natural_key_geometry.0.cp.private.bin').read_bytes()),old);refcp=Path('phase316_content_birth_fit.proposal.private.bin').read_bytes();F=ContentModel.read(refcp);C=Path('phase317_content_runtime.colors.private.bin').read_bytes();Y=read(B['columns']['y']);I=read(B['columns']['inverse']);D0=1+3*N*258//16;cap=N*(16*D0.bit_length()*(D0*258).bit_length()+64*258);L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);P=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True);S=P.S;lib='./libsparse_relative_heads_bins.so';result=None
 with restore(G['path'],M,L,W,G,source_token=s,old_token=o,schedule_token=k,target_token=target,owner_certified=True)as D:
  R=bind_reference(D,A,G,refcp,C,owner_certified=True);I0=interpret(D,F)
  O=tuple(sum(x.dim for x in F.types[:i])for i in range(len(F.types)));assert array('I',(O[D.terms[j].type]+I0.colors[j]for j in D.events)).tobytes()==C
  with Tangent(P,F,C,'./libsparse_relative_heads_native.so',owner_certified=True)as T:
   U=demand_chart(T,D.events.tobytes(),C,owner_certified=True);dm=tuple((a.priority,a.term,a.opponent,a.literal)for a in U)
  family,info=source_family(D,F,I0,dm,records=len(D.terms),owner_certified=True,all_source=False,local_rows=False);r=dict(scope='actual same TRAIN joint affine coefficients on fitted demand ancestor cone, exact weighted residual separation proposal not likelihood optimum; no heldout',events=N,reference_paid=[v/S for v in R['paid']],family=info,variable_keys=[str(x)for x in family.keys]);records=max(2,(L.cells-L.live-len(D.terms))//8);H=None
  try:
   H=Chart(D,F,I0,family,records,owner_certified=True);q=optimize(H,dm,records);r['optimization']={k:(str(v)if k in ('priority','upper')else v)for k,v in q.items()};r['bdd_nodes']=len(H.B.nodes);r['universal_observed_classes']=len({(D.terms[j].type,I0.colors[j],H.roots[j])for j in D.events});v=q['assignment']
   if q['edits']:
    X,stats=materialize(F,family,v,L,records);Z=head_model(X,{});cp=Z.wire();Z=ContentModel.read(cp);O=tuple(sum(x.dim for x in Z.types[:i])for i in range(len(Z.types)));Q=H.point(v);J0=array('I',(O[D.terms[j].type]+Q[j]for j in D.events)).tobytes();r['candidate_structure']=dict(neutral_bytes=len(cp),states=[a.dim for a in Z.types],materialize=stats)
    with Fit(P,lib,owner_certified=True)as T:
     x=T.fit(Z,J0,required=R['paid'][1],owner_certified=True,refit_sparse=True);b=x['best'];a=dict(x['amplitude']);a['uniform_gap_bits']=a.pop('uniform_gap')/S;r['fit']=dict(paid_upper=x['paid_upper']/S,excluded=x['excluded'],amplitude=a,offers=len(x['offers']))
     if b:
      Z0=ContentModel.read(b['cp']);assert Z0.structural()==Z.structural() and Z0.ops==Z.ops and Z0.prior==Z.prior;q0=decoded_color_score(P,Z0,J0,owner_certified=True,native=Native(lib));assert q0['raw']==b['raw']and q0['paid']==b['paid'];r['fit']['point']=dict(cp_bytes=len(b['cp']),cp_sha256=hashlib.sha256(b['cp']).hexdigest(),raw=[u/S for u in q0['raw']],paid=[u/S for u in q0['paid']],strictly_better=q0['paid'][0]>R['paid'][1]);
      if q0['paid'][0]>R['paid'][1]:Path(out+'.proposal.private.bin').write_bytes(b['cp']);Path(out+'.colors.private.bin').write_bytes(J0)
   r['complete']=True
  except Refused as e:r.update(complete=False,reason=str(e))
  finally:
   if H:H.close()
  r.update(seconds=time.perf_counter()-t,limits=L.receipt(),named_work=W.n,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);result=r
 Path(out+'.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
