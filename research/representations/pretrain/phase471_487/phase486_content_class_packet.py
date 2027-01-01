"""Actual complete raw cut-content fine labels, independent of learned
partition. A cut reads containing/next observed nonempty fragment at
START, containing/previous at END; physical sentinel at edges. All raw
boundaries retained, all source target hits, actual full RBC2 context
path components. Raw identity chart can be coarsened by any learned E.
"""
from pathlib import Path
from bisect import bisect_left,bisect_right
from collections import Counter
import pickle,json,time,resource
def main():
 t=time.monotonic();D=pickle.loads(Path('phase484_content_type_source.private.bin').read_bytes());S,P=pickle.loads(Path('phase472_matched_bank_packet.private.bin').read_bytes());assert len(D['frames'])==len(P)
 O=[];C=Counter()
 for (ctx,q,G),r in zip(D['frames'],P,strict=True):
  n=r['length'];assert len(ctx)==len(G);A=tuple(a for a,b in G);B=tuple(b for a,b in G)
  x=[];y=[]
  for k in range(n+1):
   i=bisect_right(B,k);j=bisect_left(A,k)-1
   x.append(ctx[i]if i<len(ctx)else D['eos']);y.append(ctx[j]if j>=0 else D['bos'])
  assert len(x)==len(y)==n+1
  r=dict(r,start_labels=tuple(x),end_labels=tuple(y),query_ids=q)
  C['frames']+=1;C['boundaries']+=n+1;C['local_fine_start_classes']+=len(set(x));C['local_fine_end_classes']+=len(set(y));C['potential_fine_class_cells']+=len(set(x))*len(set(y));C['query_events']+=len(q)
  O.append(r)
 Path('phase486_content_class_packet.private.bin').write_bytes(pickle.dumps((S,O)))
 R=dict(scope='actual complete contextual fine raw identity endpoint labels, candidate spans any raw cuts, observed input-only fragment code; all target raw inverse, strongest RBC2 path component prior. No independent evidence or learned semantic claim.',counts=dict(C),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase486_content_class_packet.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
