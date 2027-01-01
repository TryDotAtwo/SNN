"""Causal latent memory-selection bit per actual phase and raw read
address, reset at the true frame boundary. Posterior updates only from
observed symbols, using exact old/local mixture. This is not an arbitrary
read-feature catalogue: integrates over a two-mode latent operation,
and removes unsupported dynamic mode candidates by exact source bound.
All state writes independent of the selected mode. No validation access.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import struct,time,json,sys,resource
from recovered_source_base import u,dy
from phase402_raw_observer_panel import blob
from directed_source_score import ticks,score,fit_rate
from phase416_raw_gate_reader import Online

def main(cap):
 t=time.monotonic();M=Online.read(Path('phase416_raw_gate_portable.private.bin').read_bytes())
 z=Path('phase411_raw_event_tape.private.bin').read_bytes();q=Path('phase415_local_gate_tape.private.bin').read_bytes()
 K,T=struct.unpack_from('<QQ',z,4);assert z[:4]==b'RQT1' and q[:4]==b'LGT1' and struct.unpack_from('<Q',q,4)[0]==T
 cells=defaultdict(list);groups=defaultdict(dict);pos=12;frame=-1;S=1<<24
 for e in range(T):
  y,j,flags=struct.unpack_from('<HHB',z,20+37*e)
  if flags&1:frame+=1;continue
  j0,k=struct.unpack_from('<HB',q,pos);pos+=3;key=q[pos:pos+k];pos+=k
  N,D,a,b,c,d=struct.unpack_from('<QQQqQq',q,pos);pos+=48
  assert j==j0
  if M.A[j]:continue
  lo,hi=dy(a,b),dy(c,d);assert 0<lo<=hi
  cell=(j,key);cells[cell].append((lo,hi))
  p0,p1=groups[cell].get(frame,(F(1),F(1)));groups[cell][frame]=(p0*lo,p1*hi)
 assert pos==len(q)
 selected=[];delta=[0,0];raw_best=None;pruned=fit=processed=0
 for (j,key),R in cells.items():
  if time.monotonic()-t>cap:break
  processed+=1;Q=list(groups[j,key].values());prior=M.gate.rate(j,key)
  # Lower bound current gate only where nonzero; otherwise exact old law.
  oldlo,oldhi=score(R,prior,24) if prior else (0,0)
  fee0=8*(len(u(j))+len(blob(key))+2)
  # Per-frame free choice optimistic upper bound for ANY fixed prior.
  upper=sum(ticks(max(F(1),hi),24)[1]for lo,hi in Q)
  if upper-oldlo<=fee0*S:pruned+=1;continue
  fit+=1;O=fit_rate(Q,24)if len(Q)>1 else[(F(1,2),*score(Q,F(1,2),24),0)]
  O.extend((r,*score(Q,r,24),upper) for r in (F(0),F(1)))
  best=None
  for r,a,b,U in O:
   w=u(j)+blob(key)+u(r.numerator)+u(r.denominator);fee=8*len(w)
   v=((a-oldhi)/S-fee,(b-oldlo)/S-fee,r,a-oldhi,b-oldlo,w)
   if best is None or v[0]>best[0]:best=v
  if raw_best is None or best[0]>raw_best['paid_lower']:
   raw_best=dict(paid_lower=best[0],raw_delta=[best[3]/S,best[4]/S],frames=len(Q),events=len(R),key_bytes=len(key),phase=j)
  if best[0]>0:selected.append(best[-1]);delta[0]+=best[3];delta[1]+=best[4]
  if processed%512==0:print('cells',processed,'fit',fit,'selected',len(selected),flush=True)
 wire=b'JBG1'+u(len(selected))+b''.join(selected);pay=[x/S-8*len(wire)for x in delta]
 # No arbitrary new mutation accepted unless the complete physical extension pays.
 accepted=pay[0]>0
 r=dict(scope='actual complete causal raw training source; Bayesian latent old/local read mode per actual physical route within true frame, no cross-frame posterior, same accepted JLG1 static baseline, full additional code charge, output donor untouched; train only',frames=frame+1,events=T,eligible_cells=len(cells),processed=processed,pruned=pruned,fitted=fit,complete=processed==len(cells),selected_overrides=len(selected),candidate_extension_bytes=len(wire),raw_delta=[x/S for x in delta],paid_delta=pay,best=raw_best,accepted=accepted,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase418_bayes_raw_gate.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
 if accepted:Path('phase418_bayes_raw_gate.cp.private.bin').write_bytes(wire)
if __name__=='__main__':main(float(sys.argv[1]))
