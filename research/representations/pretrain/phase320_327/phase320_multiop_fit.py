"""One actual next content operation learned jointly with the active one.
Reusable sealed source geometry; actual fitted reference residuals follow
exact typed copy-ancestry paths (not immediate constructor matching).
Select strongest supported offer on a previously unrouted structural op;
selection works toward a multi-operation model, not a global mask search.
"""
import json,time,hashlib,resource,sys
from pathlib import Path
from phase315_content_source import KeyModel,rebase_model,ContentModel,read,PackedSource,Native,Tangent,Limits,Work,ColorPanel,decoded_color_score
from lcp_geometry_packet import restore,bind_reference
from lcp_linked_execution import Session
from lcp_linked_native import Native as LNative
from latent_content_lineage import Lineage,proposals,birth
from latent_source_residual import demand_chart
from latent_free_terms import head_model

def main(seconds,cells,out):
 t=time.perf_counter();J=Path('phase314_global_target_ledger.private.json');B=json.loads(J.read_text());G=json.loads(Path('phase319_content_geometry_packet.geometry.private.json').read_text());A=json.loads(Path('phase319_content_geometry_packet.reference.private.json').read_text());N=B['events'];s=bytes.fromhex(G['source_token']);o=bytes.fromhex(G['old_token']);k=bytes.fromhex(G['schedule_token']);target=hashlib.sha256(J.read_bytes()).digest();assert s.hex()==B['binding']['source_jsonl_sha256']and o.hex()==B['binding']['old_sha256']
 old=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(old).digest()==o;M=rebase_model(KeyModel.read(Path('phase306_natural_key_geometry.0.cp.private.bin').read_bytes()),old);refcp=Path('phase316_content_birth_fit.proposal.private.bin').read_bytes();F=ContentModel.read(refcp);C=Path('phase317_content_runtime.colors.private.bin').read_bytes();Y=read(B['columns']['y']);I=read(B['columns']['inverse']);D0=1+3*N*258//16;cap=N*(16*D0.bit_length()*(D0*258).bit_length()+64*258);L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);P=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True);V=Native('./libsparse_relative_heads_native.so');S=P.S;native=LNative('./liblcp_linked_native.so')
 with restore(G['path'],M,L,W,G,source_token=s,old_token=o,schedule_token=k,target_token=target,owner_certified=True)as D:
  R=bind_reference(D,A,G,refcp,C,owner_certified=True);base=R['paid'][0];session=Session(D,F,native=native)
  try:
   with session.evaluate(F,route='native')as E:
    assert E.trajectory()==C;baseline_stats=dict(E.stats);I0=E.interpretation()
    # Actual source gradient demands, no source observer rerun.
    with Tangent(P,F,C,'./libsparse_relative_heads_native.so',owner_certified=True)as T:
     U=demand_chart(T,D.events.tobytes(),C,owner_certified=True);dm=tuple((a.priority,a.term,a.opponent,a.literal)for a in U)
    X=Lineage(D,F,interpretation=I0)
    try:
     # All actual supported native predicates and both directions;
     # source argument slots derive from actual current Op arities.
     maxb=max(len(__import__('causal_native_package').u(int(y)))for y in P.y);q=(2*(1+16*maxb)*len(F.code.labels)+len(F.code.labels)+1);records=q*sum(1+len(a.inputs)for a in D.M.ops);Q=proposals(X,dm,records=records)
    finally:X.close()
   # Only newly routed physical constructor (not another refinement
   # of the incumbent one-op predicate), highest actual support.
   offers=[a for a in Q['offers'] if a.op not in F.D];chosen=None;candidate=None
   if offers:
    a=offers[0];z=birth(D,F,a,L,records);assert z is not None;Z=head_model(z['model'],{});cp=Z.wire();Z=ContentModel.read(cp)
    chosen=dict(structural_op=a.op,argument=a.position,support_demands=a.demands,priority_ticks=a.priority,condition=dict(leaf=a.condition.leaf,test=None if a.condition.test is None else dict(kind=a.condition.test.kind,ref=a.condition.test.ref,args=a.condition.test.args),branch=a.condition.branch,label=a.condition.label),neutral_bytes=len(cp),states=[x.dim for x in Z.types],physical_op=z['physical_op'])
    with session.evaluate(Z,route='auto')as E:
     J0=E.trajectory();chosen['executor']=dict(E.stats)
     with ColorPanel(P)as panel:
      H=panel.fit(Z,J0,owner_certified=True,native=V);b=H['best'];candidate=dict(paid_upper=H['paid_upper']/S,offers=len(H['offers']))
      if b:
       C0=ContentModel.read(b['cp']);assert C0.structural()==Z.structural()and C0.ops==Z.ops and C0.prior==Z.prior;r=decoded_color_score(P,C0,J0,owner_certified=True,native=V);assert r['raw']==b['raw']and r['paid']==b['paid'];candidate.update(cp_bytes=len(b['cp']),cp_sha256=hashlib.sha256(b['cp']).hexdigest(),raw=[v/S for v in r['raw']],paid=[v/S for v in r['paid']]);Path(out+'.proposal.private.bin').write_bytes(b['cp']);Path(out+'.colors.private.bin').write_bytes(J0)
   result=dict(scope='actual same RSG TRAIN; one strongest source-supported copy-lineage condition on a newly routed physical operation; all heads jointly refit, no heldout/runtime claim',events=N,reference_paid=[v/S for v in R['paid']],geometry=D.summary(),baseline_native=baseline_stats,session=session.receipt(),fitted_demands=len(U),lineage_offers=len(Q['offers']),new_op_offers=len(offers),lineage_complete=Q['reason'] is None,lineage_receipt=Q['receipt'],chosen=chosen,candidate=candidate,seconds=time.perf_counter()-t,named_work=W.n,limits=L.receipt(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  finally:session.close()
 Path(out+'.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
