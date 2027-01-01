"""Actual complete natural source-trained RNS3 plus detached control.
Exact frame reset restore and first TRAIN pointer/anchor parity vs
independent source packet and all-use source contrast. No DEV/test.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase416_raw_gate_reader import KReader
from phase439_natural_hazard_reader import NaturalHazardOnline
from phase442_natural_pointer_reader import NaturalPointerOnline
from raw_pointer_overlay import Overlay
from joint_latent_parse import Limits
from relative_pointer_packet import Packet,Budget,contrasts
from fractions import Fraction as F
import sys,json,hashlib,time,resource
def main():
 t=time.monotonic();I=fields();L=Limits(sys.maxsize,sys.maxsize,360);old=Path('phase439_natural_hazard_portable.private.bin').read_bytes();B=NaturalHazardOnline.read(old,L);P=B.P;packet='phase438_hazard_pointer.private.jsonl';X=Packet(packet,owner_certified=True);st=hashlib.sha256(Path(packet).read_bytes()).hexdigest();first=json.loads(Path(packet).read_text().splitlines()[1]);S=X.S;R=[]
 for mode in ('joint','detached'):
  cp=Path('phase440_'+mode+'.cp.private.bin').read_bytes();M=NaturalPointerOnline(P,B.gcp,B.scp,B.hw,cp,L);z=M.snapshot();Q=NaturalPointerOnline.read(z,L);assert Q.snapshot()==z and Q.law()==M.law();Path('phase442_'+mode+'_portable.private.bin').write_bytes(z)
  # Independent first TRAIN exact source probability and anchor box.
  a=NaturalPointerOnline(KReader(P.M),B.gcp,B.scp,B.hw,cp,L);b=NaturalHazardOnline(KReader(P.M),B.gcp,B.scp,B.hw,L);ratio=F(1);n=0
  for j,w in enumerate(I[0]):
   for y in (*w,256):ratio*=a.observe(y)/b.observe(y);n+=1
   if j==1 and a.linked:
    V={(f,k):p for f,k,p in a.last_anchor};Q0={(f,k):(F(lo,S),F(hi,S))for f,k,lo,hi in first['anchors']};assert set(V)==set(Q0)and all(Q0[q][0]<=V[q]<=Q0[q][1]for q in V)
  assert a.P.reset_boundary()and b.P.reset_boundary();F0=Overlay.read(cp);T=sum(w for c,w in F0.row);lo=hi=F(1);budget=Budget(sys.maxsize,sys.maxsize,20000,120)
  for c,w in F0.row:
   if c.kind==0:continue
   owner=contrasts(X,budget,c.offset,'linked'if c.kind==1 else 'detached',owner_certified=True);x,y=next(owner);owner.close();lo+=F(w,T)*x;hi+=F(w,T)*y
  assert lo<=ratio<=hi
  R.append(dict(mode=mode,portable_bytes=len(z),incremental_bytes=len(z)-len(old),pointer_cp_bytes=len(cp),learned_rows=len(F0.row),exact_restore=True,exact_next_law=True,first_frame_events=n,first_frame_ratio_enclosed=True,first_frame_anchor_parity=bool(a.linked),portable_sha256=hashlib.sha256(z).hexdigest()))
 assert hashlib.sha256(Path(packet).read_bytes()).hexdigest()==st
 O=dict(scope='actual natural RNS3 joint pointer plus detached control, canonical full frame-reset checkpoint and first actual TRAIN causal origin/target ratio parity against independent frozen source packet; no independent or generated answer quality',models=R,source_packet_sha256=st,named=L.receipt(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase442_portable_natural_pointer.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
