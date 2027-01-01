"""Actual complete declared affine family source decision via universal
response/class-amplitude sufficient chart and exact physical code quotient.
No new model family, raw observer replay, or independent validation reuse.
"""
import json,time,hashlib,resource,sys,struct
from pathlib import Path
from latent_stack_content import Model
from sparse_relative_heads import PackedSource,decoded_color_score
from sparse_relative_heads_native import Native
from latent_amplitude_coarsening import Universal
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WorkRefused
from phase315_content_source import read

def main(seconds,cells,out):
 t=time.perf_counter();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());R=json.loads(Path('phase328_affine_catalogue.private.json').read_text());A=json.loads(Path('phase327_affine_reference.private.json').read_text());N=J['events'];s=bytes.fromhex(J['binding']['source_jsonl_sha256']);o=bytes.fromhex(J['binding']['old_sha256']);assert R['source_token']==s.hex()and R['old_token']==o.hex()and R['events']==N and R['catalogue']['complete'] and A['geometry_sha256']==R['geometry_sha256'];Y=read(J['columns']['y']);I=read(J['columns']['inverse']);C=read(R['class_ids']);K=R['observed_universal_classes'];D0=1+3*N*258//16;cap=N*(len(R['rows'])*8*D0.bit_length()*(D0*258).bit_length()+64*258);L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);P=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True);S=P.S;lib='./libsparse_relative_heads_coarsened.so';refs=tuple(A['paid']);best=refs[0];bestcp=None;bestcolors=None;rows=[];complete=True;reason=None
 with Universal(P,C,lib,owner_certified=True)as U:
  assert U.classes==tuple(range(K));bank=[]
  for r in R['rows']:
   cp=Path(r['cp_path']).read_bytes();assert hashlib.sha256(cp).hexdigest()==r['cp_sha256'];M=Model.read(cp);assert hashlib.sha256(M.old).digest()==o and len(cp)==r['floor_bytes'];z=Path(r['class_states_path']).read_bytes();assert len(z)==4*K and hashlib.sha256(z).hexdigest()==r['class_states_sha256'];m=struct.unpack('<'+str(K)+'I',z)
   try:
    q=U.upper(m,owner_certified=True);u=q['upper']-8*S*(len(cp)-len(M.old));a=dict(id=r['id'],members=r['members'],floor_bytes=len(cp),upper_paid=u/S,merged_bins=q['bins'],universal_cells=q['cells'],groups=len(q['groups']),bound_complete=True);rows.append(a);bank.append((u,M,m,a))
   except (Refused,WorkRefused)as e:complete=False;reason=str(e);break
  for u,M,m,a in sorted(bank,key=lambda q:(-q[0],q[3]['id'])):
   if u<=best:a['excluded_vs_feasible']=True;continue
   a['excluded_vs_feasible']=False
   try:
    X=U.fit(M,m,required=best,owner_certified=True);b=X['best'];a.update(fit_paid_upper=X['paid_upper']/S,fit_offers=len(X['offers']))
    if b:
     Z=Model.read(b['cp']);assert Z.structural()==M.structural() and Z.ops==M.ops and Z.prior==M.prior;q=decoded_color_score(P,Z,X['colors'],owner_certified=True,native=Native(lib));assert q['raw']==b['raw'] and q['paid']==b['paid'];a.update(cp_bytes=len(b['cp']),cp_sha256=hashlib.sha256(b['cp']).hexdigest(),raw=[v/S for v in q['raw']],paid=[v/S for v in q['paid']]);
     if q['paid'][0]>best:best=q['paid'][0];bestcp=b['cp'];bestcolors=X['colors']
    print(json.dumps({k:v for k,v in a.items()if k in ('id','upper_paid','paid','cp_bytes','fit_paid_upper')}),flush=True)
   except (Refused,WorkRefused)as e:complete=False;reason=str(e);break
  if bestcp and best>refs[1]:Path(out+'.proposal.private.bin').write_bytes(bestcp);Path(out+'.colors.private.bin').write_bytes(bestcolors)
  F=dict(scope='actual complete declared finite affine source response family; all-rate upper of each exact source-equivalence representative with physical code floor, finite actual head points only; no global architecture or heldout claim',events=N,reference_paid=[v/S for v in refs],declared_assignments=R['catalogue']['points'],representatives=len(R['rows']),bound_completed=len(rows),complete_bounds=len(rows)==len(R['rows']),complete_fit_pass=complete,reason=reason,universal_classes=K,sufficient_cells=U.M,rows=rows,best_paid_lower=best/S,global_family_paid_upper=max(max(min(a.get('fit_paid_upper',a['upper_paid']),a['upper_paid']),best/S)for a in rows)if len(rows)==len(R['rows'])else None,new_strict_point=best>refs[1],seconds=time.perf_counter()-t,named_work=W.n,limits=L.receipt(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out+'.json').write_text(json.dumps(F,indent=2));return F
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
