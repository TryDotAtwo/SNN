"""Actual current LCP deterministic physical operation learning.
Same immutable natural TRAIN source and fixed fitted heads. All actual
encountered row output and native coordinate offers from current carrier;
one downstream linked barrier menu only if no positive single. No
external validation data read and no arbitrary code masks.
"""
import json,hashlib,time,resource,sys
from pathlib import Path
from math import prod
from phase315_content_source import KeyModel,rebase_model,ContentModel,read,PackedSource,Native,Limits,Work,decoded_color_score
from lcp_geometry_packet import restore,bind_reference
from lcp_linked_execution import Session
from lcp_linked_native import Native as LN
from latent_operation_edits import offers,linked_rows
from latent_paired_score import Epoch
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused

def main(seconds,cells,out):
 t=time.perf_counter();J=Path('phase314_global_target_ledger.private.json');B=json.loads(J.read_text());G=json.loads(Path('phase319_content_geometry_packet.geometry.private.json').read_text());A=json.loads(Path('phase319_content_geometry_packet.reference.private.json').read_text());N=B['events'];s=bytes.fromhex(G['source_token']);o=bytes.fromhex(G['old_token']);k=bytes.fromhex(G['schedule_token']);target=hashlib.sha256(J.read_bytes()).digest();assert s.hex()==B['binding']['source_jsonl_sha256']and o.hex()==B['binding']['old_sha256']
 old=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(old).digest()==o;M=rebase_model(KeyModel.read(Path('phase306_natural_key_geometry.0.cp.private.bin').read_bytes()),old);refcp=Path('phase316_content_birth_fit.proposal.private.bin').read_bytes();F=ContentModel.read(refcp);C=Path('phase317_content_runtime.colors.private.bin').read_bytes();Y=read(B['columns']['y']);I=read(B['columns']['inverse']);S0=1<<24;records=0
 for op in F.ops:
  K=F.types[op.output].dim;d=prod(F.types[j].dim for j in op.inputs);records+=d*(K-1)
  if op.default is None:
   A0=tuple(q for j in op.inputs for q in F.types[j].axes)
   records+=sum(q+sum(v==q for v in A0) for q in F.types[op.output].axes)
 records=max(records,max(prod(F.types[j].dim for j in op.inputs)for op in F.ops));cap=N*(len(F.ops)+1)**4*(records+1);L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);P=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True);lib='./libsparse_relative_heads_paired.so';native=LN('./liblcp_linked_native.so');base=None;rows=[];second=[];best=None;link_best=None;complete=True;reason=None
 with restore(G['path'],M,L,W,G,source_token=s,old_token=o,schedule_token=k,target_token=target,owner_certified=True)as D:
  ref=bind_reference(D,A,G,refcp,C,owner_certified=True);session=Session(D,F,native=native)
  try:
   with session.evaluate(F,route='native')as E:
    assert E.trajectory()==C;I0=E.interpretation();O=offers(D,F,I0,records,owner_certified=True);I0=I0 # retained through E lease
    with Epoch(P,F,C,lib,owner_certified=True)as ep:
     for a in O['offers']:
      try:
       with session.evaluate(a.model,route='auto')as e:
        x=ep.trial(a.model,e.trajectory(),owner_certified=True);r=dict(op=a.op,row=a.row,output=a.output,kind=a.kind,exposure=a.exposure,cp_bytes=len(x.cp),delta_raw=[v/S0 for v in x.raw],delta_paid=[v/S0 for v in x.paid],changed_colors=x.changed_colors,changed_rows=x.changed_rows,paired_route=x.route,execution=dict(e.stats));rows.append(r);print(json.dumps({k:r[k] for k in ('op','kind','delta_paid','changed_colors')}),flush=True)
        if best is None or x.paid[0]>best[0].paid[0]:best=x,a
      except (Refused,WorkRefused) as e:complete=False;reason=str(e);break
     # If no strict positive single, investigate ONE best actual edit's
     # newly reached downstream row whose output stayed the same.
     if best and best[0].paid[0]<=0 and complete:
      x,a=best
      with session.evaluate(a.model,route='auto')as e:
       keys=linked_rows(D,I0,e.interpretation(),owner_certified=True);J0=offers(D,a.model,e.interpretation(),records,only_rows=keys,owner_certified=True)if keys else {'offers':(), 'complete_offered':True,'reason':None}
       for b in J0['offers']:
        try:
         with session.evaluate(b.model,route='auto')as z:
          q=ep.trial(b.model,z.trajectory(),owner_certified=True);r=dict(first_op=a.op,first_row=a.row,second_op=b.op,second_row=b.row,second_output=b.output,cp_bytes=len(q.cp),delta_raw=[v/S0 for v in q.raw],delta_paid=[v/S0 for v in q.paid],changed_colors=q.changed_colors,changed_rows=q.changed_rows,execution=dict(z.stats));second.append(r)
          if link_best is None or q.paid[0]>link_best.paid[0]:link_best=q
        except (Refused,WorkRefused) as er:complete=False;reason=str(er);break
     final=best[0] if best and (link_best is None or best[0].paid[0]>=link_best.paid[0])else link_best;accepted=None
     if final and final.paid[0]>ref['paid'][1]-ref['paid'][0]:
      Z=ContentModel.read(final.cp);assert Z.structural()==final.model.structural() and Z.ops==final.model.ops and Z.heads==F.heads;v=decoded_color_score(P,Z,final.colors,owner_certified=True,native=Native(lib));assert v['paid'][0]>ref['paid'][1] and v['raw'][0]<=ref['raw'][1]+final.raw[1] and v['raw'][1]>=ref['raw'][0]+final.raw[0];accepted=dict(cp_bytes=len(final.cp),cp_sha256=hashlib.sha256(final.cp).hexdigest(),raw=[q/S0 for q in v['raw']],paid=[q/S0 for q in v['paid']]);Path(out+'.proposal.private.bin').write_bytes(final.cp);Path(out+'.colors.private.bin').write_bytes(final.colors)
    result=dict(scope='actual natural TRAIN fixed-head deterministic all-use physical single edit menu; one best first edit downstream barrier menu if no positive single; no arbitrary joint/all-architecture exclusion',events=N,reference_paid=[v/S0 for v in ref['paid']],single_offers=len(O['offers']),single_completed=len(rows),menu_complete=O['complete_offered'],menu_reason=O['reason'],actual_search_complete=complete,reason=reason,records_upper=records,single=rows,linked=second,accepted=accepted,session=session.receipt(),seconds=time.perf_counter()-t,named_work=W.n,limits=L.receipt(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  finally:session.close()
 Path(out+'.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
