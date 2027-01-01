"""Proper causal type-coded RAW context fragment+terminator predictor.
No annotated answers. Actual old phase0 JLG/PPM directed source law
from native PPM event tape; whole fragment INCLUDING delimiter/STOP.
New literal/count distribution proper, causal observed writes only.
Compare raw literal unigram, raw predecessor, learned type transition+
emission and direct typed predecessor, full physical type code fee.
This is full raw context likelihood, not auxiliary neighbor code.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from phase429_natural_raw_ppm import fields
from phase416_raw_gate_reader import Gate,KModel
from recovered_source_base import dy,u
from raw_context_type_tree import read,type_of
from raw_context_type_projection import read_overrides
from causal_native_package import Reader,blob
from directed_source_score import fit_rate,score,ticks
import struct,pickle,json,time,sys,resource
def main(sec):
 t=time.monotonic();I=fields();R=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert R.raw(4)==b'RSB1';d=R.uint()
 G=Gate.read(Path('phase431_learned_local_gate.cp.private.bin').read_bytes(),3);M=KModel.read(Path('phase429_ppm_cp.private.bin').read_bytes());H=M.h
 z=Path('phase429_raw_event_tape.private.bin').read_bytes();assert z[:4]==b'RQT1';K,N=struct.unpack_from('<QQ',z,4);assert K==3
 cp=Path('phase485_contextual_type.cp.private.bin').read_bytes();ot=Path('phase488_distributional_overrides.cp.private.bin').read_bytes();T=read(cp);OV=read_overrides(ot)
 def typ(w,k):return OV.get(w,type_of(T,w))if k else type_of(T,w)
 modes=('unigram','raw_prev','tree_factor','distributional_factor','tree_prev','distributional_prev')
 Rv={k:[]for k in modes};U=Counter();n=0;P=defaultdict(Counter);PT=[defaultdict(Counter),defaultdict(Counter)];TT=[defaultdict(Counter),defaultdict(Counter)];E=[defaultdict(Counter),defaultdict(Counter)];counts=[Counter(),Counter()]
 totalu=Counter();prev=None;hist=[];mem={};wp0=wp1=F(1);raw=bytearray();B=G.d;f=-1;events=[];C=Counter()
 for i in range(N):
  y,j,flags=struct.unpack_from('<HHB',z,20+37*i)
  if flags&1:
   f+=1;hist=[];mem={};prev=None;wp0=wp1=F(1);raw.clear()
  if j!=0:continue
  if y==256:pl=ph=H[j]
  else:
   m,n0,a,b=struct.unpack_from('<QQqq',z,20+37*i+5);pl=(1-H[j])/dy(n0,b);ph=min(F(1),(1-H[j])/dy(m,a))
  keys=tuple(b''.join(v.to_bytes(2,'little')for v in hist[len(hist)-k:])for k in range(0,min(B,len(hist))+1));k=next((x for x in reversed(keys)if x in mem),None);row=mem.get(k,Counter());s=sum(row.values());r=G.rate(j,k)if s else F(0)
  pl=(1-r)*pl+r*(pl+row[y])/(s+1);ph=(1-r)*ph+r*(ph+row[y])/(s+1)
  wp0*=pl;wp1*=ph
  if y==d or y==256:
   w=bytes(raw);v=(w,y);assert wp0>0 and wp0<=wp1
   old=(wp0,wp1);events.append((f,w,y,old));N0=sum(totalu.values())if not n else n
   uni=F(totalu[v],N0)if N0 else None
   q=P[prev];D={'unigram':uni,'raw_prev':F(q[v],sum(q.values()))if q else uni}
   for k,mode in enumerate(('tree','distributional')):
    a=typ(w,k);b=None if prev is None else typ(prev[0],k);q=PT[k][b];vrow=TT[k][b]
    DD=F(vrow[v],sum(vrow.values()))if vrow else uni
    if q and counts[k][a]:DF=F(q[a],sum(q.values()))*F(E[k][a][v],counts[k][a])
    elif q:DF=F(0)
    else:DF=uni
    D[mode+'_prev']=DD;D[mode+'_factor']=DF
   for k,x in D.items():
    Rv[k].append((F(1),F(1))if x is None else(x/wp1,x/wp0));C[k+'_positive']+=x is not None and bool(x)
   totalu[v]+=1;n+=1;P[prev][v]+=1
   for k in range(2):
    a=typ(w,k);b=None if prev is None else typ(prev[0],k);PT[k][b][a]+=1;TT[k][b][v]+=1;E[k][a][v]+=1;counts[k][a]+=1
   prev=v if y!=256 else None;wp0=wp1=F(1);raw.clear()
  else:raw.append(y)
  for k in keys:mem.setdefault(k,Counter())[y]+=1
  if B:hist.append(y);hist[:]=hist[-B:]
  C['actual_context_raw_events']+=1
  if time.monotonic()-t>sec:raise TimeoutError('actual source time')
 assert f+1==len(I);print('actual source fragment events',n,'seconds',time.monotonic()-t,flush=True)
 # Retain actual directed complete ratio rows (no raw output public).
 Path('phase491_context_type_ratios.private.bin').write_bytes(pickle.dumps(Rv,protocol=5))
 # Complete acquisition. Use phase494_context_type_fit.py for the actual
 # directed fit and strict old-law reserve; the legacy path is retained
 # solely to document the interrupted acquisition/fit separation.
 if '--legacy-fit' not in sys.argv:return
 S=1<<24;out=[]
 for k,rr in Rv.items():
  mode=modes.index(k);cost0=cp if k.startswith('tree')else cp+blob(ot)if k.startswith('distributional')else b''
  # actual wrapper denotes type tree + optional override, shared mode,
  # exact old raw context reserve and causal count update semantics.
  def code(g):return b'RTC1'+u(mode)+blob(cost0)+u(g.numerator)+u(g.denominator)
  # Strong exact neutral tangent first, no costly all-rate for
  # impossible source candidates.
  d0=sum((h-1 for l,h in rr),F(0));U0=max(F(0),F(3,2)*d0);minfee=8*len(blob(code(F(1))))
  best=dict(rate=[0,1],raw=[0.,0.],paid=[0.,0.],fee_bits=0)
  if U0>minfee:
   Q=fit_rate(rr,24);U0=min(U0,min(F(x[3],S)for x in Q))
   if all(l>0 for l,h in rr):Q.append((F(1),*score(rr,F(1),24),0))
   for g,l,h,_ in Q:
    b=code(g);fee=8*len(blob(b))
    if l/S-fee>best['paid'][0]:
     best=dict(rate=[g.numerator,g.denominator],raw=[l/S,h/S],paid=[l/S-fee,h/S-fee],fee_bits=fee);Path('phase491_'+k+'.cp.private.bin').write_bytes(b)
  out.append(dict(mode=k,type_code_bytes=len(cost0),best=best,all_rate_raw_upper=float(U0),all_rate_paid_upper=max(0.,float(U0)-minfee)));print(json.dumps(out[-1]),flush=True)
 O=dict(scope='actual full proper raw context fragment plus terminator sequence likelihood with causal global count predictors, typed operation codes learned input-only and FULL physical type code cost, raw literal/no-type controls; no answer query gain claim or heldout',frames=len(I),fragment_events=n,counts=dict(C),models=out,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase491_context_type_generative.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
