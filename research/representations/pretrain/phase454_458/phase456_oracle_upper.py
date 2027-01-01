"""Witnessed MAP obstruction with unfettered per-frame fragment start probabilities.
Strongly relaxes shared transport and coding constraints. Never decodes from target.
Only raw selected TRAIN reference; no independent quality or general impossibility.
"""
import pickle,json
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
def main():
 C=Counter();rows=pickle.loads(Path('phase456_source_competitors.private.bin').read_bytes())
 data=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()))
 h=data.pop(0);hs=F(*h['hazard']);b=F(*h['alpha'])
 for row,geom in zip(rows,data):
  C['frames']+=1;C['witness_same']+=row['same'];C['source_aligned_reference']+=bool(row['seg_target'])
  if row['same']: continue
  D={}
  for sign,key in ((1,'seg_target'),(-1,'seg_comp')):
   for f,j,k in row[key]:
    p=(1-hs)**k*(1 if j+k==geom['lengths'][f] else hs)
    D[f,j]=D.get((f,j),F(0))+sign*p
  n=sum(s+1 for s in geom['lengths'])
  u=max(D.values(),default=F(0));u=max(u,F(0)) if n>len(D) else u
  C['excluded_arbitrary_start_fixed_STOP']+=row['fixed']+b*u<0
  C['excluded_arbitrary_aligned_span']+=row['fixed']+b*int(bool(row['seg_target']))<0
  if not row['seg_target']:C['nonaligned_fixed_negative']+=row['fixed']<0
 result=dict(scope='Exact per-frame relaxation on fixed RNS5 raw donor and old-model upper / competitor lower; arbitrary segment start distributions with fixed learned STOP or arbitrary aligned span probabilities. One witnessed competitor per frame, source only. No model/family global impossibility.',counts=dict(C),upper_fixed_STOP=C['frames']-C['excluded_arbitrary_start_fixed_STOP'],upper_arbitrary_aligned_span=C['frames']-C['excluded_arbitrary_aligned_span'])
 Path('phase456_oracle_upper.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
