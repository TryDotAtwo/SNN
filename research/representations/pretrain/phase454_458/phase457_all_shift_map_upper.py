"""Entire declared physical shift convex family: exact necessary source MAP bound.
Private source witnesses generated before target comparison in Phase456.
No prediction texts, private rows, or heldout data written to result.
"""
from fragment_shift_map_upper import *
from fragment_shift_map_controls import run
from pathlib import Path
import pickle,json,time,sys
from collections import Counter
def main(sec):
 t=time.monotonic()
 rows=pickle.loads(Path('phase456_source_competitors.private.bin').read_bytes())
 a=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));H=a.pop(0)
 b=list(map(json.loads,Path('phase450_fragment_origin_pointer.private.jsonl').read_text().splitlines()));Q=b.pop(0);assert H==Q
 h=F(*H['hazard']);weight=F(*H['alpha']);S=1<<H['bits']
 # Actual source geometry gives conservative ledger capacity; each anchor has
 # at most 1 validity interval and all actual signed output start impulses.
 E=[(len(x['anchors'])+len(y['anchors'])+len(x['lengths'])+1)*(len(z['seg_target'])+len(z['seg_comp'])+1) for z,x,y in zip(rows,a,b)]
 bits=max(2*h.denominator.bit_length()*(max((k for key in ('seg_target','seg_comp') for f,j,k in z[key]),default=0)+1)+4*sum(x['lengths']).bit_length()+H['bits']+16 for z,x in zip(rows,a))
 # Work bound includes anchor validation, sorting scan, and signed endpoint closure.
 # Controls add 453 small instances; independent exact mathematical regression.
 B=Budget(64*(sum(E)+len(rows)+453*100),64*(max(E)+100),bits,sec)
 ctr=run(B);C=Counter();M=Counter();O=[]
 for z,x,y in zip(rows,a,b):
  assert x['lengths']==y['lengths']
  C['frames']+=1
  if z['same']:C['witness_same']+=1;continue
  lengths=tuple(x['lengths'])
  def out(key):
   return Output(tuple(sorted((f,j,(1-h)**k*(1 if j+k==lengths[f] else h)) for f,j,k in z[key])))
  R=max_margin(lengths,out('seg_target'),out('seg_comp'),{'byte':tuple(map(tuple,x['anchors'])),'lex':tuple(map(tuple,y['anchors']))},S,tuple(H['anchor_fields']),B,owner_certified=True)
  U=full_upper(R,z['fixed'],weight,owner_certified=True)
  C['excluded']+=U<0;C['nonnegative_upper']+=U>=0
  M[str(R.witness[0:2])]+=1
  O.append((z['index'],U,R.witness))
 assert C['frames']==H['frames']
 R=dict(scope='source first raw reference, same freely generated competitor; exact per-frame directed upper over all integer linked shifts of both actual origin providers, detached context shifts, uniform fallback, and arbitrary convex mixtures EVEN per frame. Fixed old and raw donor. Negative excludes reference MAP, nonnegative does not certify MAP or indicate a shared solution. No claim for arbitrary architecture.',counts=dict(C),upper_possible=H['frames']-C['excluded'],argmax_provider=dict(M),controls=ctr,budget=B.receipt(),seconds=time.monotonic()-t)
 Path('phase457_all_shift_map_upper.json').write_text(json.dumps(R,indent=2))
 Path('phase457_all_shift_map_upper.private.bin').write_bytes(pickle.dumps(O));print(json.dumps(R))
if __name__=='__main__':main(float(sys.argv[1]))
