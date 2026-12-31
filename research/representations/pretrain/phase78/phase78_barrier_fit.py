"""Actual source causal barrier candidate score vs frozen unbarriered model."""
from phase78_barrier_model import *
from semantic_barrier_copy import BarrierPrepared,Unresolved
from mixed_frame_phase73_score import h,logR,avail
from time import perf_counter
import json

def main():
 t=perf_counter();raw=Path('mixed_frame_phase73_fit.raw').read_bytes();old=json.load(open('phase74_context_router_fit.json'));assert h(raw)==old['source_sha'];M=ContextRoute.read(Path('phase74_context_router_selected.bin').read_bytes());assert h(M.wire())==old['selected']['sha'];Q,C0=collect(raw,M.frame);ns,source=routed_ledger(Q,C0,M);assert json.loads(json.dumps(source))==old['actual'][0]['ledger'];markers=tuple(sorted(set(r.marker for r in M.frame.decoded_rules)));H1=tuple(sorted(set(i for m in markers for i in ends(raw,m))));H2=set(Q)
 # Last prefix N can hit native rule too; no unseen data, correct status.
 for j,r in enumerate(M.frame.decoded_rules):
  if not raw.endswith(r.marker):continue
  W=M.frame.decoded_modules[r.module]
  for i,c in captures(raw,ends(raw,r.marker),r.trim,r.mode,arity(W)):
   if i==len(raw)and native(W,c,r.app)is not None:H2.add(i)
 H2=tuple(sorted(H2));d=json.load(open('mixed_frame_phase73_raw_ppm_result.json'));a=d['base'];b=d['best'];mem=avail();budget=json.load(open('mixed_frame_phase73_byte_score_result.json'))['native_budget'];P=BarrierPrepared('./libsemantic_barrier_copy.so',raw,a['depth'],a['capacity'],b['K'],b['a'],b['b'],mem,budget);u=perf_counter();end=u+budget;oldr=old['selected'];best=oldr;chosen=M;V=[];unres=[]
 for m,H in ((1,H1),(2,H2)):
  for g in ((1,16383),(1,127),(1,1),(127,1)):
   Z=BarrierModel(M,m).with_gate(*g);cp=Z.wire();assert BarrierModel.read(cp).wire()==cp;fee=len(cp)-len(Z.base)
   rem=end-perf_counter()
   if rem<=0:unres.append((m,g));continue
   try:z,s=P.barrier(H,ns,*g,fee,min(mem,avail()),rem)
   except Unresolved:unres.append((m,g));continue
   iv=logR(z['relative_paid']);r=dict(policy=m,gate=list(g),bytes=len(cp),sha=h(cp),paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),raw_gain_before_fee=list(map(float,[x+8*fee for x in iv])),native=s);V.append(r);print(r,flush=True)
   if iv[0]>F(best['paid_exact'][1]):best=r;chosen=Z
 P.close();z=chosen.wire();assert h(z)==best['sha'];Path('phase78_barrier_selected.bin').write_bytes(z);R=dict(scope='proper COPY-only barrier source FIT actual code-paid likelihood; marker and native-availability policies, finite gates; no heldout',source_sha=h(raw),source_ledger=source,original=oldr,barriers=dict(marker=len(H1),activation=len(H2),marker_literals=[m.hex()for m in markers]),rows=V,unresolved=unres,selected=best,accepted=isinstance(chosen,BarrierModel),prepare_seconds=u-t,seconds=perf_counter()-t);Path('phase78_barrier_fit_result.json').write_text(json.dumps(R,indent=2));print('complete',best,'seconds',R['seconds'],flush=True)
if __name__=='__main__':main()
