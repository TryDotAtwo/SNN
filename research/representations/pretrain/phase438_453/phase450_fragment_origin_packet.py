"""Actual query fragment-copy origin posterior on learned raw fragment
geometry. Same response source baseline/target hits as Phase446;
replace only causal query anchor provider with actual lexical fragment
copy posterior (no semantic names/answer offsets). Exact full raw
query law fitted in Phase449, no response use when building anchors.
"""
from pathlib import Path
from causal_native_package import Reader
from fractions import Fraction as F
from collections import defaultdict
import pickle,json,hashlib,time,resource
def main():
 t=time.monotonic();p=Path('phase446_segment_pointer.private.jsonl')
 raw=p.read_bytes();R=list(map(json.loads,raw.splitlines()));H=R.pop(0);S=1<<H['bits'];Z=pickle.loads(Path('phase449_fragment_origin.private.bin').read_bytes());c=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert c.raw(4)==b'QFC1';a,b=c.uint(),c.uint();r=F(a,b);assert 0<r<1 and c.i==len(c.z);assert len(Z)==len(R)==H['frames'];A=0;cnt=0;post=F(0)
 for row,ev in zip(R,Z):
  C=defaultdict(F)
  for B,D,ids,N,y in ev:
   assert 0<B<=1 and D==F(len(ids),N)and N==row['lengths'][0]+1
   if not ids:continue
   W=(1-r)*B+r*D;p0=r/N/W
   for j in ids:C[j]+=p0
  n=sum(C.values(),F(0));post+=n
  anchors=[]
  if n:
   A+=1
   for j,x in sorted(C.items()):
    q=x*S/n;lo=q.numerator//q.denominator;hi=-((-q.numerator)//q.denominator);anchors.append([0,j,lo,hi])
   assert sum(a for j,k,a,b in anchors)<=S<=sum(b for j,k,a,b in anchors)
  row['anchors']=anchors;cnt+=len(anchors)
 data=''.join(json.dumps(r)+'\n'for r in [H,*R]).encode();Path('phase450_fragment_origin_pointer.private.jsonl').write_bytes(data);O=dict(scope='actual TRAIN query fragment copy posterior projected directly to matched prior physical fragment indices, same raw answer source scoring only, same Phase446 baseline/no test',frames=len(R),active_anchor_frames=A,anchor_positions=cnt,expected_fragment_copy_parent_count=float(post),packet_sha256=hashlib.sha256(data).hexdigest(),baseline_packet_sha256=hashlib.sha256(raw).hexdigest(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase450_fragment_origin_packet.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
