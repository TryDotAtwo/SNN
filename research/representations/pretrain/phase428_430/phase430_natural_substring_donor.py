"""General proper whole prior-field raw substring donor, natural TRAIN.
Uniform start across all positions of every previous complete field,
including its right boundary; phase STOP hazard at each nonboundary
step, forced STOP at end. Old raw PPM and fully-priced direct prior
whole-field literal donor comparator. Exact observed raw likelihood,
not answer-selection accuracy or supplied answer-span offset.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase412_raw_field_direct import frontrow
from phase402_raw_observer_panel import blob
from recovered_source_base import u,dy
from directed_source_score import ticks,score,fit_rate
from fractions import Fraction as F
from collections import Counter
import struct,json,pickle,time,resource

def span_mass(w,prior,h):
 N=sum(len(s)+1 for s in prior)
 if not N:return F(0)
 allmatch=terminal=0
 for s in prior:
  if not w:allmatch+=len(s)+1;terminal+=1;continue
  p=s.find(w)
  while p>=0:
   allmatch+=1;terminal+=p+len(w)==len(s);p=s.find(w,p+1)
 return (1-h)**len(w)*(h*(allmatch-terminal)+terminal)/N

def main():
 t=time.monotonic();I=fields();K=len(I[0]);M=json.loads(Path('phase429_raw_sequence_ppm.json').read_text());H=[F(*x)for x in M['stop_hazards']];B=Path('phase429_ppm_byte.private.bin').read_bytes();assert B[:4]==b'PBI1'and len(B)==12+32*sum(map(lambda f:sum(map(len,f)),I));pos=12;S=1<<24;C=[Counter()for _ in H];Y=[[]for _ in H];oldcode=Path('phase429_ppm_cp.private.bin').read_bytes();L=[[0,0]for _ in H];N=0
 for f in I:
  for j,w in enumerate(f):
   if j==0:
    # Unique complete context by source admission => empirical literal
    # prior target mass zero; direct never improves that phase.
    assert w not in C[0];C[0][w]+=1;pos+=32*len(w);continue
   p=q=H[j]
   for y in w:
    m,e,n,d=struct.unpack_from('<QqQq',B,pos);pos+=32;p*=(1-H[j])/dy(n,d);q*=min(F(1),(1-H[j])/dy(m,e))
   assert 0<p<=q<=1;v=C[j][w];a=(p+v)/(N+1);b=(q+v)/(N+1);lo,hi=ticks(a/q,24)[0],ticks(b/p,24)[1];L[j][0]+=lo;L[j][1]+=hi;D=span_mass(w,f[:j],H[j]);assert 0<=D<=1;Y[j].append((p,q,a,b,D));C[j][w]+=1
  N+=1
 assert pos==len(B);direct=[];rows=[];states=[]
 # Same complete physical direct descriptor/state as Phase412, with
 # extra per-phase flag and state row paid locally; full wrapper charged.
 for j in range(K):
  state=frontrow(C[j])if j else b'';raw=[v/S for v in L[j]];candidate=8*(1+len(state));use=bool(j and raw[0]>candidate);direct.append(use);states.append(state if use else b'');rows.append(dict(phase=j,distinct=len(C[j]),raw_gain=raw if j else None,state_bytes=len(state),paid_row=[v-candidate for v in raw]if j else None,active=use))
 dcp=b'JFD1'+blob(oldcode)+u(K)+bytes(direct);dst=b'JFS1'+u(K)+b''.join(blob(x)for x in states);dfee=8*(len(dcp)-len(oldcode)+len(dst));dtotal=[sum(L[j][i]/S for j in range(K)if direct[j])for i in (0,1)]
 if dtotal[0]<=dfee:direct=[False]*K;dtotal=[0,0];dfee=0;dcp=b'JFD1'+blob(oldcode)+u(K)+bytes(direct);dst=b'JFS1'+u(K)+b''.join(blob(b'')for _ in H)
 Path('phase430_direct_cp.private.bin').write_bytes(dcp);Path('phase430_direct_state.private.bin').write_bytes(dst)
 choice=[];g=[0,0];roster=[];actual=[]
 for j in range(1,K):
  Q=[];good=0
  for p,q,a,b,D in Y[j]:
   lo,hi=(a,b)if direct[j]else(p,q);Q.append((D/hi,D/lo));good+=D>0;actual.append((j,lo,hi,D))
  O=fit_rate(Q,24);U=min(x[3]for x in O)/S;O.append((F(0),0,0,0));best=None
  for r,a,b,U0 in O:
   w=u(j)+u(r.numerator)+u(r.denominator);fee=8*len(w);v=(a/S-fee,b/S-fee,r,a/S,b/S,w)
   if best is None or v[0]>best[0]:best=v
  active=best[0]>0
  if active:choice.append(best[-1]);g[0]+=best[3];g[1]+=best[4]
  roster.append(dict(phase=j,frames=len(Q),raw_match_frames=good,rate=[best[2].numerator,best[2].denominator],raw_gain=best[3:5],all_rate_raw_upper=U,active=active))
 cp=b'JSC1'+u(len(choice))+b''.join(choice);pay=[v-8*len(cp)for v in g];Path('phase430_substring_cp.private.bin').write_bytes(cp);Path('phase430_natural_field_tape.private.bin').write_bytes(pickle.dumps((Y,direct),protocol=5))
 R=dict(scope='official natural TRAIN raw sequence, proper all-position prior-field substring donor, exact all-use source likelihood; learned whole-field gate, old raw PPM plus fully-priced prior same-phase whole-field empirical literal control; no semantic features, answer accuracy, or heldout',frames=N,direct_rows=rows,direct_selected=direct,direct_full_incremental_bits=dfee,direct_raw_gain=dtotal,substring_rows=roster,substring_cp_bytes=len(cp),substring_raw_gain=g,substring_paid_gain=pay,accepted=pay[0]>0,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase430_natural_substring_donor.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
