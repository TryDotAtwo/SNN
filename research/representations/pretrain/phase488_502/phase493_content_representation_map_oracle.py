"""Any query-dependent class weights under fixed raw path representation:
target-aware per-frame optimistic MAP upper vs a real witnessed
competitor (old/segment branches unchanged). Includes noncontext
complement and exact inactive old fallback. Fine identity vs learned
type postmaps; no arbitrary weight/mask sweep or deployable claim.
"""
from pathlib import Path
from fractions import Fraction as F
from phase490_content_type_source_fit import charts,regrid
import pickle,json,time,resource,numpy as np
def main():
 t=time.monotonic();S,P=pickle.loads(Path('phase486_content_class_packet.private.bin').read_bytes());old=pickle.loads(Path('phase460_raw_endpoint_marginal_upper.private.bin').read_bytes())
 raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));raw.pop(0)
 L=pickle.loads(Path('phase485_contextual_types.private.bin').read_bytes());K=max(L)+1;L1=pickle.loads(Path('phase488_distributional_types.private.bin').read_bytes())
 O=[]
 for name,M in (('identity',None),('tree',tuple(L)+(K,K+1)),('distributional',tuple(L1)+(K,K+1))):
  excluded=same=unresolved=0;mean=0.
  for i,a,b,z,h in charts():
   r=P[i];_,eq,fixed,*_=old[i];a,b,z,h=regrid(a,b,z,h,M)
   U=F(0)
   for x,y in zip(*np.where(h[:,:,1]>0)):
    zl=int(z[x,y,0]);hh=int(h[x,y,1]);U=max(U,min(F(1),F(hh,zl))if zl else F(1))
   # Exact actual no query-field target support is independently
   # known from full prior raw hit roster; otherwise complement bound.
   if any(f>0 for f,j in raw[i]['hits']):
    zl=max(F(0),1-F(sum(map(int,z[:,:,1].flat)),S));hh=max(F(0),r['raw'][1]-F(sum(map(int,h[:,:,0].flat)),S))
    U=max(U,min(F(1),hh/zl)if zl else F(1)if hh else F(0))
   U=max(U,min(F(1),r['raw'][1]));mean+=float(U);same+=eq
   if not eq and fixed+r['raw_weight']*U<0:excluded+=1
  O.append(dict(mode=name,strict_excluded=excluded,upper_possible=len(P)-excluded,existing_witness_same=same,mean_raw_target_oracle_upper=mean/len(P)))
 R=dict(scope='necessary chosen first raw TRAIN MAP bound for arbitrary per-frame nonnegative reweighting of whole fine or coarsened endpoint class partition, unchanged old and segment branches, target-aware oracle, real free competitor from Phase456; no deployable or general model claim',frames=len(P),models=O,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase493_content_representation_map_oracle.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
