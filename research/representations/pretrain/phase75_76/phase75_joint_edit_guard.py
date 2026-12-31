"""Joint source structure + exact low-bit edit, no additive-gain claim.
Any source-compatible derivation surviving deletion was already compatible
in old full grammar, hence original absent-edge guard preserves its
numerator too. Remap only physically removed rule indices; score joint.
"""
from phase75_root_type_guard import *
from mixed_frame_phase73_score import h,avail,BatchPrepared,logR
from time import perf_counter
import json

def main():
 t=perf_counter();raw=Path('phase75_scan_fit.raw').read_bytes();g=json.load(open('phase75_scan_type_guard_acquisition.json'));q=json.load(open('phase75_scan_tied_result.json'));assert h(raw)==g['source_sha']==q['source_sha'];S=GuardedModel.read(Path('phase75_scan_type_guard.head').read_bytes());M=WeightedModel.read(Path('phase75_scan_tied_selected.bin').read_bytes());assert h(S.wire())==g['sha']and h(M.wire())==q['selected']['sha'];R={v:j for j,v in enumerate(M.grammar.rules)};I={i:R[v]for i,v in enumerate(S.M.grammar.rules)if v in R};D={}
 for (j,i),V in S.forbidden.items():
  if j not in I:continue
  z=tuple(sorted(I[k]for k in V if k in I))
  if z:D[I[j],i]=z
 Q=GuardedModel.read(GuardedModel(M,D).wire());cp=Q.wire();mem=avail();budget=json.load(open('phase75_sync_acquisition.json'))['budget'];ns,meta=Q.table(raw,mem,budget);assert not meta['unresolved'];u=perf_counter();X=json.load(open('phase75_scan_ppm_result.json'));b=X['base'];k=X['best'];P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,b['depth'],b['capacity'],k['K'],k['a'],k['b'],mem,budget);v=perf_counter();z=P.score(ns,*Q.gate,len(cp)-len(Q.base),budget);P.close();iv=logR(z['relative_paid']);O=dict(scope='joint exact learned source guard and source-selected low-bit rule deletion, actual separate full paid score; no independent test',source_sha=h(raw),bytes=len(cp),sha=h(cp),guard_rows=len(D),paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),raw_gain_before_fee=list(map(float,[x+8*(len(cp)-len(Q.base))for x in iv])),vs_tied=list(map(float,[iv[0]-F(q['selected']['paid_exact'][1]),iv[1]-F(q['selected']['paid_exact'][0])])),meta=meta,ledger_seconds=u-t,prepare_seconds=v-u,seconds=perf_counter()-t);Path('phase75_scan_joint_edit_guard.bin').write_bytes(cp);Path('phase75_scan_joint_edit_guard_result.json').write_text(json.dumps(O,indent=2));print(O,flush=True)
if __name__=='__main__':main()
