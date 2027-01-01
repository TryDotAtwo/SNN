"""General fixed span-content type-signature representation oracle.
Arbitrary per-frame target-aware positive class weights on the same
actual raw prior, known/OTHER/noncontext partition, real fixed other-
branch competitor. No deployable weights or general model claim.
"""
from pathlib import Path
from fractions import Fraction as F
from directed_source_score import fit_rate
import pickle,json,time
def main():
 t=time.monotonic();S,K,C=pickle.loads(Path('phase495_content_signature_chart.private.bin').read_bytes());_,P=pickle.loads(Path('phase472_matched_bank_packet.private.bin').read_bytes());M=pickle.loads(Path('phase460_raw_endpoint_marginal_upper.private.bin').read_bytes());raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));raw.pop(0)
 excluded=0;mean=0.;R=[]
 # Noncontext complement actual raw prior mass bound can be obtained
 # from full fine class native chart sums, not merely witnessed classes.
 from phase490_content_type_source_fit import charts
 for (i,Z,q,H),(j,a,b,z,h) in zip(C,charts(),strict=True):
  assert i==j;lo,hi=dict((k,(l,h))for k,l,h in Z)[q]
  U=min(F(1),H[1]*S/lo)if lo else F(1)
  r=P[i];_,eq,fixed,*_=M[i];U=max(U,min(F(1),r['raw'][1]))
  if any(f>0 for f,p in raw[i]['hits']):
   z0=max(F(0),1-F(sum(map(int,z[:,:,1].flat)),S));h1=max(F(0),r['raw'][1]-F(sum(map(int,h[:,:,0].flat)),S))
   U=max(U,min(F(1),h1/z0)if z0 else F(1)if h1 else F(0))
  excluded+=not eq and fixed+r['raw_weight']*U<0;mean+=float(U)
  v=(r['fixed'][1]+r['raw_weight']*U)/r['direct'][0];R.append((v,v))
 O=fit_rate(R,24);U=min(v[3]for v in O)/2**24
 D=dict(scope='actual all per-frame arbitrary type signature content class weights incl generic OTHER and noncontext complement, fixed other branches; real original free competitor MAP necessary upper, source all-outer rate raw U; not deployable or independent',frames=len(C),strict_excluded=excluded,upper_possible=len(C)-excluded,mean_raw_target_oracle_upper=mean/len(C),all_outer_raw_upper=U,seconds=time.monotonic()-t)
 Path('phase498_content_signature_oracle.json').write_text(json.dumps(D,indent=2));print(json.dumps(D))
if __name__=='__main__':main()
