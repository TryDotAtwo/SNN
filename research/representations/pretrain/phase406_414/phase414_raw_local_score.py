"""Full source local cache raw field mixture against actual strongest
raw field donor baseline. Same observed history and whole-field donor
state. Fixed proper field gate selected by actual concave source score,
low-bit physical code, no persistent local memory at true frame reset.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,blob
from recovered_source_base import u,dy
from directed_source_score import fit_rate,score,ticks
from fractions import Fraction as F
from collections import Counter
import json,struct,pickle,time,resource

def main():
 t=time.monotonic();I=fields();Y=tuple(w for f in I for w in f);B=pickle.loads(Path('phase412_raw_field_tape.private.bin').read_bytes());M=json.loads(Path('phase412_raw_field_direct.json').read_text());active=M['selected_active'];K=M['arity'];l=Path('phase414_local_field_ratio.private.bin').read_bytes();assert l[:4]==b'LCF1'and struct.unpack_from('<Q',l,4)[0]==len(Y)==len(B)and len(l)==12+32*len(Y);C=[Counter()for _ in range(K)];Q=[[]for _ in C];S=1<<24
 for i,(w,(j,plo,phi,blo,bhi))in enumerate(zip(Y,B)):
  n,e,m,d=struct.unpack_from('<QqQq',l,12+32*i);lo,hi=dy(n,e),dy(m,d);assert 0<lo<=hi
  if active[j]:
   c=C[j][w];q=((plo*lo+c)/(phi+c),(phi*hi+c)/(plo+c));
  else:q=(lo,hi)
  assert 0<q[0]<=q[1];Q[j].append(q);C[j][w]+=1
 # Physical incremental code has one shared actual local memory op
 # (depth8 inherited PPM, frame reset, actual STOP inclusion), per-phase
 # gate explicitly zero or positive rational, full source price.
 common=b'JLC1'+u(8)+bytes((1,1,1,1))+u(K);selected=[];rows=[];code=common;raw=[0,0]
 for j,R in enumerate(Q):
  best=None;offers=fit_rate(R,24)
  for r,a,b,U in offers:
   w=u(r.numerator)+u(r.denominator);fee=8*len(w);p=(a/S-fee,b/S-fee,a/S,b/S,r,w)
   if best is None or p[0]>best[0]:best=p
  assert best;pure=score(R,F(1),24); use=best[0]>0
  if use:code+=best[5];raw[0]+=best[2];raw[1]+=best[3]
  else:code+=u(0)+u(1)
  selected.append(use);rows.append(dict(phase=j,fields=len(R),pure_local_raw_gain=[q/S for q in pure],best_gate=[best[4].numerator,best[4].denominator],point_raw_gain=[best[2],best[3]],paid_gate_only=[best[0],best[1]],shared_gate_raw_upper=min(x[3]for x in offers)/S,active=use))
 R=dict(scope='actual TRAIN raw local associative suffix cache proper source whole-field mixture vs strongest same raw field donor baseline, fixed direct cache law not novel learned operation; no persistent local reset state/GPU/test',fields=len(Y),native=json.loads(Path('phase414_local_native.json').read_text()),incremental_cp_bytes=len(code),selected_active=selected,raw_gain=raw,paid=[x-8*len(code)for x in raw],phases=rows,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase414_raw_local_score.json').write_text(json.dumps(R,indent=2));Path('phase414_raw_local_cp.private.bin').write_bytes(code);Path('phase414_local_ratio_direct.private.bin').write_bytes(pickle.dumps(Q,protocol=5));print(json.dumps(R))
if __name__=='__main__':main()
