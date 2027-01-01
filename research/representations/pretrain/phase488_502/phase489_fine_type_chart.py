"""Actual complete fine raw content identity endpoint pair chart under
the entire strongest RBC2 context path measure. Positive directed
native scalar scan, all local active classes, exact fallback. Portable
finer chart permits any postmap learned type projection without raw replay.
Private packed chart only; no raw strings or heldout.
"""
from pathlib import Path
from raw_endpoint_type_pairs import Native,Packet,reference
from fractions import Fraction as F
from collections import Counter
import pickle,json,time,sys,resource,numpy as np
def main(sec):
 t=time.monotonic();S,frames=pickle.loads(Path('phase486_content_class_packet.private.bin').read_bytes());bits=S.bit_length()-1
 M=Native('./libraw_endpoint_type_pairs.so');C=Counter();Z=Path('phase489_fine_type_chart.private.bin');A=[]
 with Z.open('wb')as f:
  for i,r in enumerate(frames):
   remain=sec-(time.monotonic()-t);assert remain>0
   p=Packet(r,r['start_labels'],r['end_labels'],h0=F(0),in_bits=bits,out_bits=44,owner_certified=True)
   quote=p.quote();R=M.run(p,seconds=remain)
   k=p.cells;z=np.frombuffer(R.Z,dtype=np.uint64).reshape(len(R.sids),len(R.eids),2).copy();h=np.frombuffer(R.H,dtype=np.uint64).reshape(z.shape).copy()
   # Complete prior/target mass containment (context subprobability
   # of actual full raw donor).
   zl,zh,hl,hh=R.sums();assert 0<=zl<=zh and 0<=hl<=hh and zl<=1<<44 and hl<=zh
   assert F(hl,1<<44)<=r['raw'][1]
   if i==0:
    # Independent exact scalar all-cut reference (one class) on
    # same actual first context, independent of native per-class scan.
    q=Packet(r,(0,)*(r['length']+1),(0,)*(r['length']+1),h0=F(0),in_bits=bits,out_bits=44,owner_certified=True)
    X=reference(q,seconds=sec-(time.monotonic()-t));a,b,c,d=X.sums()
    assert max(a,zl)<=min(b,zh) and max(c,hl)<=min(d,hh)
    C['actual_scalar_reference_overlap']+=1
   pickle.dump((i,R.sids,R.eids,z,h),f,protocol=5);C['frames']+=1;C['potential_cells']+=k;C['nonzero_prior_cells']+=int(np.count_nonzero(z[:,:,1]));C['positive_hit_cells']+=int(np.count_nonzero(h[:,:,1]));C['named_work']+=R.stats['work'];C['boundary_visits']+=quote['boundary_visits'];C['full_chart_bytes']+=z.nbytes+h.nbytes
   if (i+1)%100==0:print(dict(C),'seconds',round(time.monotonic()-t,2),flush=True)
 O=dict(scope='actual complete fine content identity context raw endpoint mass Z/H chart, all raw boundaries and strongest RBC2 global component normalization, native exact directed positive + actual independent scalar parity, input-only raw classes. No answer quality or heldout.',counts=dict(C),grid_bits=44,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,private_packet_bytes=Z.stat().st_size)
 Path('phase489_fine_type_chart.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
