"""Portable exact complete RNS6 models for both direct Pareto points.
Actual whole reset/read/next-law and first source frame exact ratio
against same old RNS5, independently sourced directed raw likelihood.
No independent test or performance assertion.
"""
from pathlib import Path
from phase453_natural_full_reader import NaturalFull
from phase416_raw_gate_reader import KReader
from raw_boundary_conditioned_reader import NaturalBoundaryFull,Cut,CutMixture,read_cut,cut_rates
from phase429_natural_raw_ppm import fields
from phase462_joint_boundary_fit import active
from causal_native_package import blob
from joint_latent_parse import Limits
from fractions import Fraction as F
import pickle,json,time,sys,hashlib,resource
def main(sec):
 t=time.monotonic();old=Path('phase453_natural_full_portable.private.bin').read_bytes();assert old[:4]==b'RNS5'
 cp=[Path('phase462_joint.cp.private.bin').read_bytes(),Path('phase467_joint_boundary_bank.cp.private.bin').read_bytes()];L=Limits(sys.maxsize,sys.maxsize,sec)
 base=NaturalFull.read(old,L);A=base.base;P=[];Z=[];N=[]
 # The serialized portable snapshot contains the learned old PPM
 # counters. Source first-frame parity is a separate replay from
 # the same fresh KReader as Phase453, not that trained state.
 args=(A.gcp,A.scp,A.hw,A.ptrcp,A.segcp,A.segptrcp,base.qfc)
 B=NaturalFull(KReader(base.P.M),*args,L)
 for name,c in zip(('map','nll'),cp):
  z=b'RNS6'+old[4:]+blob(c);M=NaturalBoundaryFull.read(z,L,route='backward',cursor='cursor',fallback=False);assert M.snapshot()==z and M.law()==base.law()
  Path('phase469_'+name+'_portable.private.bin').write_bytes(z);P.append(NaturalBoundaryFull(KReader(base.P.M),*args,c,L,route='backward',cursor='cursor',fallback=False));M.close();del M;Z.append(z);N.append(dict(name=name,portable_bytes=len(z),incremental_bytes=len(z)-len(old),cp_bytes=len(c),sha256=hashlib.sha256(z).hexdigest(),canonical_restore=True,exact_reset_next_law=True))
 v=[F(1),F(1)];events=0
 for w in fields()[0]:
  for y in (*w,256):
   s=B.observe(y)
   for j,M in enumerate(P):v[j]*=M.observe(y)/s
   events+=1
 assert B.frame.reset_boundary() and all(M.frame.reset_boundary()for M in P)
 K,rows,panel=pickle.loads(Path('phase461_joint_boundary_panel.private.bin').read_bytes());geom,miss,hit=panel[0]
 for c,x,n in zip(cp,v,N):
  low=high=F(1)
  for a,b,r in cut_rates(read_cut(c)):
   if a==b==0:continue
   box=hit.get((a,b),miss if active(geom,a,b)else(0,0));low+=r*F(box[0],K);high+=r*F(box[1],K)
  print(n['name'],'source ratio',float(x),'bounds',float(low),float(high),flush=True);assert low<=x<=high
  n.update(first_frame_events=events,first_frame_exact_source_ratio=True)
 O=dict(scope='whole RNS6 both actual canonical direct Pareto models, exact full reset/restore & first TRAIN frame whole ratio parity to source panel, no independent quality or throughput',models=N,seconds=time.monotonic()-t,named=L.receipt(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase469_boundary_portable.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
