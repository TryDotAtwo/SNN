"""Exact shared discrete source learning of causal local-memory read
operator: actual raw suffix address selects a rational gate between old
PPM and same observed local associative count law. Strong global
symbol-level gate control, exact disjoint all-use cell optimization,
full sparse physical CP cost; no GRA or semantic output labels.
"""
from pathlib import Path
from recovered_source_base import u,dy
from phase402_raw_observer_panel import blob
from directed_source_score import fit_rate,score,ticks
from fractions import Fraction as F
from collections import defaultdict,Counter
import struct,json,time,sys,resource,pickle

def main(sec):
 t=time.monotonic();z=Path('phase431_local_gate_tape.private.bin').read_bytes();assert z[:4]==b'LGT1';expected=struct.unpack_from('<Q',z,4)[0];pos=12;C=defaultdict(list);G=defaultdict(list);n=0;Nmax=Dmax=0;active=0;SC=1<<24
 while pos<len(z):
  j,k=struct.unpack_from('<HB',z,pos);pos+=3;key=z[pos:pos+k];pos+=k;N,D,a,e,b,f=struct.unpack_from('<QQQqQq',z,pos);pos+=48;n+=1;Nmax=max(Nmax,N);Dmax=max(Dmax,D);lo,hi=dy(a,e),dy(b,f);assert 0<lo<=hi
  # Current actual strong uniform substring donor phase stays unchanged.
  # This prospective symbol-level learned operator is active only on
  # phases whose direct baseline is PPM, not an all-phase exclusion.
  if j>=2:continue
  C[j,key].append((lo,hi));G[j].append((lo,hi));active+=1
 assert pos==len(z);meta=json.loads(Path('phase431_local_gate_native.json').read_text());assert n==meta['active']
 # Strong matched global symbol gate. Exact concave points and tangent;
 # actual positive rational gate selected only after its physical bytes.
 default={};raw=[0,0];cp0=b'JLG1'+u(8)+bytes((1,1,1,1))+u(len(G));rows=[]
 for j,R in sorted(G.items()):
  O=fit_rate(R,24);best=None
  for r,a,b,U in O:
   w=u(r.numerator)+u(r.denominator);fee=8*len(w);v=(a/SC-fee,b/SC-fee,r,a,b,w)
   if best is None or v[0]>best[0]:best=v
  if best[0]>0:default[j]=best[2];raw[0]+=best[3];raw[1]+=best[4];cp0+=u(j)+best[5]
  else:default[j]=F(0);cp0+=u(j)+u(0)+u(1)
  rows.append(dict(phase=j,events=len(R),best_gate=[best[2].numerator,best[2].denominator],raw_gain=[best[3]/SC,best[4]/SC],shared_rate_raw_upper=min(x[3]for x in O)/SC,active=default[j]>0))
  print('global phase',j,'seconds',round(time.monotonic()-t,2),flush=True)
 # Independent additive per-cell paid override: same actual local law,
 # target ratio only used in source scoring. Full positive source
 # physical key bytes+rate + static model code counted once.
 selected=[];stats=Counter();bestcell=None;reason=None;delta=[0,0];maxnum=maxden=0;direct_lower=[raw[0],raw[1]]
 for (j,key),R in C.items():
  if time.monotonic()-t>sec:reason='declared wall';break
  stats['cells']+=1;d=default[j];l,h=score(R,d,24)if d else(0,0);f0=8*(len(u(j))+len(blob(key))+2);U=sum(ticks(max(F(1),hi),24)[1]for lo,hi in R)-l
  if U<=f0*SC:stats['oracle_pruned']+=1;continue
  stats['fit_cells']+=1;O=fit_rate(R,24)if len(R)>1 else [(F(1,2),*score(R,F(1,2),24),0)];O.append((F(1),*score(R,F(1),24),max(x[3]for x in O)));O.append((F(0),0,0,max(x[3]for x in O)));best=None
  for r,a,b,U0 in O:
   w=u(j)+blob(key)+u(r.numerator)+u(r.denominator);fee=8*len(w);v=((a-h)/SC-fee,(b-l)/SC-fee,a-h,b-l,r,w)
   if best is None or v[0]>best[0]:best=v
  if best[0]>0:
   selected.append(best[5]);delta[0]+=best[2];delta[1]+=best[3];maxnum=max(maxnum,best[4].numerator.bit_length());maxden=max(maxden,best[4].denominator.bit_length());stats['positive_cells']+=1
  if bestcell is None or best[0]>bestcell[0]:bestcell=(best[0],dict(events=len(R),phase=j,address_bytes=len(key),gate=[best[4].numerator,best[4].denominator],raw_vs_default=[best[2]/SC,best[3]/SC],paid=best[:2]))
  if stats['cells']%1000==0:print('cells',stats['cells'],'of',len(C),'fit',stats['fit_cells'],'positive',stats['positive_cells'],'seconds',round(time.monotonic()-t,2),flush=True)
 wire=cp0+u(len(selected))+b''.join(selected);total=[(raw[i]+delta[i])/SC for i in(0,1)];r=dict(scope='actual raw causal shared per-context read-gate operation learned on full fresh TRAIN, unit local empirical cache vs old PPM, strong matched global symbol gate, fixed proper uniform substring donor output unchanged, sparse CP no persistent local state',events=n,eligible_events=active,context_cells=len(C),complete=stats['cells']==len(C)and not reason,reason=reason,stats=dict(stats),global_control=rows,global_cp_bytes=len(cp0)+len(u(0)),global_raw_gain=[x/SC for x in raw],global_paid=[x/SC-8*(len(cp0)+len(u(0)))for x in raw],selected_overrides=len(selected),cp_bytes=len(wire),raw_gain=total,paid=[x-8*len(wire)for x in total],incremental_paid_vs_global=[x/SC-8*(len(wire)-len(cp0)-len(u(0)))for x in delta],best_cell=bestcell[1]if bestcell else None,max_gate_num_bits=maxnum,max_gate_den_bits=maxden,actual_max_local_row_count=Nmax,actual_max_local_distinct=Dmax,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase431_learned_local_gate.json').write_text(json.dumps(r,indent=2));print(json.dumps(r));Path('phase431_learned_local_gate.cp.private.bin').write_bytes(wire)
if __name__=='__main__':main(float(sys.argv[1]))
