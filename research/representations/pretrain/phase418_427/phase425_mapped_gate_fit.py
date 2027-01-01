"""Actual full-source gate relearning after one source-born shared symbol
quotient (largest certified fixed-router residual, not heldout). The
same selected mapped causal support/count tape emits both raw-at-new-depth
and projected key selectors. Candidate count law and outputs unchanged.
Compare previous exact accepted JLG1, fixed raw gates, both full refits.
"""
from pathlib import Path
from recovered_source_base import u,dy
from phase402_raw_observer_panel import blob
from directed_source_score import fit_rate,score,ticks
from phase416_raw_gate_reader import Online
from fractions import Fraction as F
from collections import defaultdict,Counter
import struct,json,time,sys,resource

def read(p):
 q=Path(p).read_bytes();assert q[:4]==b'LGT1';pos=12;N=struct.unpack_from('<Q',q,4)[0];C=defaultdict(list);n=0
 while pos<len(q):
  j,k=struct.unpack_from('<HB',q,pos);pos+=3;key=q[pos:pos+k];pos+=k;cnt,distinct,a,b,c,d=struct.unpack_from('<QQQqQq',q,pos);pos+=48;n+=1
  if j>=2:continue
  lo,hi=dy(a,b),dy(c,d);assert 0<lo<=hi;C[j,key].append((lo,hi))
 assert pos==len(q)and n+1000==N
 return C

def main(sec):
 t=time.monotonic();S=1<<24;old=Online.read(Path('phase416_raw_gate_portable.private.bin').read_bytes());meta=json.loads(Path('phase415_learned_local_gate.json').read_text());oldraw=meta['raw_gain'];oldfee=8*len(old.gcp);mapcp=Path('phase424_selected_map.private.bin').read_bytes();extend=len(blob(mapcp))+1;G=defaultdict(list);A=read('phase424_raw_selector.private.bin');P=read('phase424_mapped_selector.private.bin')
 for (j,k),R in A.items():G[j].extend(R)
 assert {j:sum(len(r)for (i,k),r in P.items()if i==j)for j in G}=={j:len(r)for j,r in G.items()}
 D={};base=[0,0];header=b'JLG1'+u(old.gate.d)+bytes((1,1,1,1))+u(len(G))
 for j,R in sorted(G.items()):
  O=fit_rate(R,24);O.extend([(F(0),0,0,0),(F(1),*score(R,F(1),24),0)])
  best=max(O,key=lambda p:p[1]/S-8*(len(u(p[0].numerator))+len(u(p[0].denominator))))
  r,lo,hi,_=best;D[j]=r;base[0]+=lo;base[1]+=hi;header+=u(j)+u(r.numerator)+u(r.denominator)
 F0=[0,0]
 for (j,k),R in A.items():
  r=old.gate.rate(j,k)
  if r:
   a,b=score(R,r,24);F0[0]+=a;F0[1]+=b
 variants=[]
 for mode,C in ((0,A),(1,P)):
  stats=Counter();gain=base.copy();rows=[]
  for (j,k),R in C.items():
   if time.monotonic()-t>sec:break
   stats['cells']+=1;r=D[j];l,h=score(R,r,24)if r else(0,0);f0=8*(len(u(j))+len(blob(k))+2);U=sum(ticks(max(F(1),hi),24)[1]for lo,hi in R)-l
   if U<=f0*S:stats['pruned']+=1;continue
   stats['fit']+=1;O=fit_rate(R,24)if len(R)>1 else [(F(1,2),*score(R,F(1,2),24),0)]
   O.extend([(F(1),*score(R,F(1),24),0),(F(0),0,0,0)]);best=None
   for rr,a,b,_ in O:
    w=u(j)+blob(k)+u(rr.numerator)+u(rr.denominator);v=((a-h)/S-8*len(w),(b-l)/S-8*len(w),a-h,b-l,w)
    if best is None or v[0]>best[0]:best=v
   if best[0]>0:rows.append(best[-1]);gain[0]+=best[2];gain[1]+=best[3];stats['selected']+=1
  wire=header+u(len(rows))+b''.join(rows);raw=[x/S for x in gain];fee=8*(len(wire)+extend);persist=bytes((mode,))+blob(mapcp)+wire;assert len(persist)==len(wire)+extend
  r=dict(selector='raw_at_mapped_depth'if mode==0 else'projected',actual_cells=len(C),stats=dict(stats),complete=stats['cells']==len(C),gate_bytes=len(wire),map_and_selector_bytes=extend,raw_gain=raw,paid_gain=[x-fee for x in raw],paid_vs_old=[raw[0]-fee-(oldraw[1]-oldfee),raw[1]-fee-(oldraw[0]-oldfee)],seconds=time.monotonic()-t)
  variants.append(r);print(json.dumps(r),flush=True)
  if r['complete']and r['paid_vs_old'][0]>0:Path('phase425_'+str(mode)+'.cp.private.bin').write_bytes(persist)
 out=dict(scope='selected actual shared symbol quotient, complete native mapped support and all-use source gate fit; strongest prior actual JLG1, fixed raw gate, two selector contracts; physical map descriptor blob+selector+gate bytes; CPU source only, no independent quality or portable new decoder yet',old_raw_gain=oldraw,old_gate_bytes=len(old.gcp),fixed_raw_gate_gain=[x/S for x in F0],fixed_raw_gate_paid_vs_old=[F0[0]/S-oldraw[1]-8*extend,F0[1]/S-oldraw[0]-8*extend],variants=variants,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase425_mapped_gate_fit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main(float(sys.argv[1]))
