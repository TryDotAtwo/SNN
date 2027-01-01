"""Actual full RNS5 portable model: old learned read+STOP+raw pointer,
learned segmented donor/positional operation, learned proper query
fragment copy. Exact reset restore and first actual TRAIN independent
source factor parity. Response same observable old shadow, no DEV.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase442_natural_pointer_reader import NaturalPointerOnline
from phase453_natural_full_reader import NaturalFull
from phase416_raw_gate_reader import KReader
from phase444_pointer_map_certificate import weight_boxes
from phase445_natural_segment_birth import segments
from raw_prefix_hazard import Hazard
from raw_pointer_overlay import Overlay
from raw_segment_pointer_overlay import SegmentOverlay
from causal_native_package import Reader
from joint_latent_parse import Limits
from fractions import Fraction as F
import sys,time,json,pickle,hashlib,resource
def main():
 t=time.monotonic();I=fields();L=Limits(sys.maxsize,sys.maxsize,360);old=Path('phase442_joint_portable.private.bin').read_bytes();B=NaturalPointerOnline.read(old,L);sc=Path('phase445_natural_segment_birth.cp.private.bin').read_bytes();sp=Path('phase447_joint.cp.private.bin').read_bytes();qfc=Path('phase449_fragment_query_origin.cp.private.bin').read_bytes();M=NaturalFull(B.P,B.gcp,B.scp,B.hw,B.ptrcp,sc,sp,qfc,L);z=M.snapshot();Q=NaturalFull.read(z,L);assert Q.snapshot()==z and Q.law()==M.law();Path('phase453_natural_full_portable.private.bin').write_bytes(z)
 a=NaturalFull(KReader(B.P.M),B.gcp,B.scp,B.hw,B.ptrcp,sc,sp,qfc,L);b=NaturalPointerOnline(KReader(B.P.M),B.gcp,B.scp,B.hw,B.ptrcp,L);v=F(1);n=0
 for w in I[0]:
  for y in (*w,256):v*=a.observe(y)/b.observe(y);n+=1
 assert a.frame.reset_boundary()and b.P.reset_boundary()
 # Independent actual source query fragment copy likelihood ratio.
 F0=pickle.loads(Path('phase449_fragment_origin.private.bin').read_bytes())[0];r=Reader(qfc);assert r.raw(4)==b'QFC1';lam=F(r.uint(),r.uint());g=F(1)
 for B0,D,ids,N,y in F0:g*=1-lam+lam*D/B0
 # Independent actual raw/fragment source target score intervals.
 raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H=raw[0];rr=raw[1];sf=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()))[1];S=1<<H['bits'];alpha=F(*H['alpha']);h=F(*H['hazard']);hz=Hazard(B.hw,h);pr=I[0][:-1];w=I[0][-1];r=Reader(sc);assert r.raw(4)==b'RSB1';d=r.uint();hs=F(r.uint(),r.uint());th=F(r.uint(),r.uint());G=[segments(s,d)for s in pr];rp,Rlo,Rhi=weight_boxes(pr,rr['anchors'],Overlay.read(B.ptrcp),S);sp0,Slo,Shi=weight_boxes(tuple(bytes(len(g)-1)for g in G),sf['anchors'],SegmentOverlay.read(sp),S);ri={p:i for i,p in enumerate(rp)};si={p:i for i,p in enumerate(sp0)};rlo=rhi=slo=shi=F(0)
 for f,p in rr['hits']:
  i=ri[f,p];a0=1 if p+len(w)==len(pr[f])else hz.rate(w);rlo+=F(Rlo[i],S)*a0;rhi+=F(Rhi[i],S)*a0
 for f,p in sf['hits']:
  i=si[f,p];a0=1 if p+sf['target_len']==sf['lengths'][f]else hs;slo+=F(Slo[i],S)*a0;shi+=F(Shi[i],S)*a0
 rl,rh=hz.survival(w)*rlo,hz.survival(w)*rhi;sl,sh=(1-hs)**sf['target_len']*slo,(1-hs)**sf['target_len']*shi
 Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);pl,ph,_,_,_=Y[-1][0];oldlo=(1-alpha)*pl+alpha*rl;oldhi=(1-alpha)*ph+alpha*rh;newlo=(1-alpha)*pl+alpha*((1-th)*rl+th*sl);newhi=(1-alpha)*ph+alpha*((1-th)*rh+th*sh);assert g*newlo/oldhi<=v<=g*newhi/oldlo
 O=dict(scope='actual full RNS5 natural learned query fragment, raw+fragment response and linked position, exact canonical reset restore/full next law and first TRAIN independent source ratio parity; response same observed shadow and previous source MAP certificates, no independent quality',portable_bytes=len(z),previous_RNS3_bytes=len(old),incremental_bytes=len(z)-len(old),segment_cp_bytes=len(sc),segment_pointer_bytes=len(sp),query_fragment_cp_bytes=len(qfc),exact_restore=True,exact_next_law=True,first_frame_events=n,first_frame_exact_source_ratio=True,portable_sha256=hashlib.sha256(z).hexdigest(),named=L.receipt(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase453_portable_natural_full.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
