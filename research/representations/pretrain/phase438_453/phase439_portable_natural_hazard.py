"""Actual natural full portable learned STOP state; same learned PPM,
JLG, span gate, and exact first TRAIN frame stopped-law parity to
independent Phase437 field likelihood. No unseen validation.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase416_raw_gate_reader import KReader
from phase433_natural_raw_reader import NaturalOnline
from phase439_natural_hazard_reader import NaturalHazardOnline
from raw_prefix_hazard import Hazard
from joint_latent_parse import Limits
from fractions import Fraction as F
import sys,json,pickle,hashlib,time,resource
def main():
 t=time.monotonic();I=fields();L=Limits(sys.maxsize,sys.maxsize,360);q0=Path('phase433_natural_raw_portable.private.bin').read_bytes();B=NaturalOnline.read(q0,L);h=Path('phase437_natural_joint_stop.cp.private.bin').read_bytes();M=NaturalHazardOnline(B.P,B.gcp,B.scp,h,L);z=M.snapshot();Q=NaturalHazardOnline.read(z,L);assert Q.snapshot()==z and Q.law()==M.law();Path('phase439_natural_hazard_portable.private.bin').write_bytes(z)
 a=NaturalHazardOnline(KReader(M.P.M),M.gcp,M.scp,h,L);b=NaturalOnline(KReader(M.P.M),M.gcp,M.scp,L);v=F(1);n=0
 for w in I[0]:
  for y in (*w,256):v*=a.observe(y)/b.observe(y);n+=1
 assert a.P.reset_boundary()and b.P.reset_boundary()
 Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);w=I[0][-1];Plo,Phi,_,_,U=Y[-1][0];prior=I[0][:-1];j=len(prior);alpha=M.rates[j];hz=Hazard(h,M.P.M.h[j]);hits=[]
 for f,s in enumerate(prior):
  k=s.find(w)
  while k>=0:hits.append((f,k));k=s.find(w,k+1)
 D=hz.mass(w,prior,hits);d=alpha*(D-U);lo=min(d/((1-alpha)*Plo+alpha*U),d/((1-alpha)*Phi+alpha*U));hi=max(d/((1-alpha)*Plo+alpha*U),d/((1-alpha)*Phi+alpha*U));assert 1+lo<=v<=1+hi
 R=dict(scope='actual complete RNS2 natural model, learned raw common-prefix STOP, exact canonical restore and first actual TRAIN frame interval parity against independent full donor target formula; no independent quality',portable_bytes=len(z),old_portable_bytes=len(q0),incremental_bytes=len(z)-len(q0),hazard_cp_bytes=len(h),exact_restore=True,exact_next_law=True,first_frame_events=n,first_frame_exact_ratio_enclosed=True,portable_sha256=hashlib.sha256(z).hexdigest(),named=L.receipt(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase439_portable_natural_hazard.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
