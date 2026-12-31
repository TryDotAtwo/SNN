"""Exact source monotone deletion of all rules absent from every compatible
native derivation. Positive coefficients imply C_j(0)==C_j(1) iff no
compatible derivation uses j. Simultaneous deletion preserves all matching
numerators and shrinks partitions. Disabling an empty native event only
restores old gate. This is source dominance, not future equivalence.
"""
from phase75_tied_edit import *
from mixed_frame_phase73_score import avail,logR,BatchPrepared
import json

def main():
 t=perf_counter();raw=Path('phase75_scan_fit.raw').read_bytes();J=json.load(open('phase75_scan_score_result.json'));r=max((x for x in J['rows']if x['arm'].startswith('weighted_')),key=lambda x:F(x['paid_exact'][0]));src=WeightedModel.read(Path('phase75_sync_'+r['arm']+'.head').read_bytes());B=Path('phase75_scan_ppm_copy.bin').read_bytes();M=WeightedModel(Model(B,b'\n',src.grammar.rules,tuple(r['gate'])),src.weights);assert h(M.wire())==r['sha'];mem=avail();budget=json.load(open('phase75_sync_acquisition.json'))['budget'];rows,E=ledger_rows(raw,M,mem,budget);used=set()
 for i,z,v,k in rows:
  for j,(a,b)in v.diff.items():
   if a<v.base:used.add(j)
 dead=set(range(len(M.weights)))-used;print('compatible support',len(used),'dead',len(dead),flush=True);O=dict(scope='source-only simultaneous monotone deletion of all rules absent from every matching derivation; no future equivalence',source_sha=h(raw),baseline=r,used=len(used),dead=len(dead),dead_rule_indices=sorted(dead),proof=True,seconds=perf_counter()-t)
 if dead:
  Q=WeightedModel(Model(B,b'\n',tuple(z for j,z in enumerate(M.grammar.rules)if j not in dead),M.gate),tuple(1 for j in sorted(used)));ns,meta,P=Q.table(raw,mem,budget,return_inside=True);assert not meta['unresolved'];assert len(Q.wire())<len(M.wire());# Actual new code exact model sourced, no repeated old score.
  d=json.load(open('phase75_scan_ppm_result.json'));a=d['base'];c=d['best'];P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,a['depth'],a['capacity'],c['K'],c['a'],c['b'],mem,budget);z=P.score(ns,*Q.gate,len(Q.wire())-len(B),budget);P.close();iv=logR(z['relative_paid']);assert iv[0]>F(r['paid_exact'][1]);h0=Q.wire();Path('phase75_scan_support_prune_selected.bin').write_bytes(h0);O.update(selected=dict(bytes=len(h0),sha=h(h0),paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),meta=meta),seconds=perf_counter()-t)
 Path('phase75_scan_support_prune_result.json').write_text(json.dumps(O,indent=2));print('complete',O['seconds'],O.get('selected'),flush=True)
if __name__=='__main__':main()
