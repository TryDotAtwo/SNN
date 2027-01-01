"""Actual positive ordered two-event binding raw span law.
Six complete physical zones, forward/reverse event order plus symmetric
no-order distinct. Matched symmetric uses identical forward activation.
Strong context-only direct control, fixed other branches and RBC2.
Full proper source score, no target offsets or heldout/quality claim.
"""
from pathlib import Path
from fractions import Fraction as F
from relative_pointer_packet import Budget
from ordered_pair_projection import profile,PAIRS
from directed_source_score import fit_rate,score
from recovered_source_base import u
from causal_native_package import blob
import pickle,json,time,sys,resource
from collections import Counter
from types import SimpleNamespace
def main(sec):
 t=time.monotonic();S,P=pickle.loads(Path('phase472_matched_bank_packet.private.bin').read_bytes());bits=S.bit_length()-1
 # All pair-channel total bounded by T(T-1)/2 times context mass,
 # plus directed integer headroom. Actual T determines internal grid.
 T=max(r['events']for r in P);gb=min(60,62-(max(1,T*T)+1).bit_length());assert gb>=bits
 avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024
 B=Budget(sys.maxsize,avail//8,1<<20,sec)
 menu=[('context',None)]+[(mode,z)for mode in ('linked','reverse','symmetric','symmetric_matched')for z in range(6)]
 R={k:[]for k in menu};C=Counter();cache=[]
 for i,r in enumerate(P):
  # Sum raw component Z/H under SAME actual RBC2 path prior:
  # each row's original global normalizer already in coeff; never
  # normalize each relation zone separately before mixing.
  Pq=[]
  for c in r['components']:
   p=dict(length=r['length'],events=r['events'],anchors=r['anchors'],hazards=r['hazards'],starts=c['starts'],hits=c['hits'],end_weights=tuple(map(bool,c['end_weights'])))
   x=profile(p,bits,B,grid_bits=gb,owner_certified=True);Pq.append((c['coefficient'],x))
  assert Pq
  def combine(items):
   items=tuple(items);return (sum(c[0]*z[0]for c,z in items),sum(c[1]*z[1]for c,z in items))
  q={k:combine((c,x[k])for c,x in Pq)for k in ('baseZ','baseH')}
  for k in ('linked','reverse','symmetric'):
   q[k]=SimpleNamespace(Z=tuple(combine((c,getattr(x[k],'Z')[j])for c,x in Pq)for j in range(6)),H=tuple(combine((c,getattr(x[k],'H')[j])for c,x in Pq)for j in range(6)))
  q['pair_active']=Pq[0][1]['pair_active'];cache.append(q)
  fixed0,fixed1=r['fixed'];old0,old1=r['raw'];B0,B1=r['direct'];wa=r['raw_weight']
  def ratio(z,h,force_old=False):
   if force_old or not z[1]:v0,v1=old0,old1
   elif not z[0]:v0,v1=F(0),F(1);C['unresolved_positive']+=1
   else:v0,v1=F(h[0],z[1]),min(F(1),F(h[1],z[0]))
   assert 0<=v0<=v1<=1
   a=(fixed0+wa*v0)/B1;b=(fixed1+wa*v1)/B0
   assert 0<a<=b
   return a,b
  R['context',None].append(ratio(q['baseZ'],q['baseH']))
  for mode,z in menu[1:]:
   a=q['symmetric']if mode=='symmetric_matched'else q[mode]
   inactive=mode=='symmetric_matched'and not q['linked'].Z[z][1]
   if not a.Z[z][1]or inactive:C[mode+'_fallback']+=1
   R[mode,z].append(ratio(a.Z[z],a.H[z],inactive))
  C['frames']+=1;C['pair_link_active']+=q['pair_active'][0];C['pair_reverse_active']+=q['pair_active'][1]
  if (i+1)%100==0:print(dict(C),'seconds',time.monotonic()-t,flush=True)
 # Preserve actual source boxes, no raw source strings.
 Path('phase473_matched_pair_scores.private.bin').write_bytes(pickle.dumps(R))
 results=[];S0=1<<24
 for k,X in R.items():
  mode,z=k;modeid=('context','linked','reverse','symmetric','symmetric_matched').index(mode)
  Q=fit_rate(X,24);U=min(q[3]for q in Q)
  Q.append((F(1),*score(X,F(1),24),0));best=dict(rate=[0,1],paid=[0.,0.],raw=[0.,0.],fee_bits=0)
  for g,a,b,_ in Q:
   cp=b'RAB1'+u(modeid)+u(0 if z is None else z)+u(g.numerator)+u(g.denominator);fee=8*len(blob(cp))
   if a/S0-fee>best['paid'][0]:
    best=dict(rate=[g.numerator,g.denominator],raw=[a/S0,b/S0],paid=[a/S0-fee,b/S0-fee],fee_bits=fee)
    Path('phase473_'+mode+'_'+str(z)+'.cp.private.bin').write_bytes(cp)
  minfee=8*len(blob(b'RAB1'+u(modeid)+u(0 if z is None else z)+u(1)+u(1)))
  results.append(dict(mode=mode,zone=None if z is None else PAIRS[z],best=best,all_rate_raw_upper=U/S0,all_rate_paid_upper=max(0.,U/S0-minfee)))
 O=dict(scope='actual TRAIN raw positive ordered pair joint span law over all valid physical context intervals, complete six zone pairs, matched symmetric no-order distinct and context-only baseline, proper explicit fallback, exact directed all source gate source objective MULTIPLICATIVELY reweights the actual strongest direct RBC2 raw path measure. Not heldout/free MAP/general relation exclusion.',counts=dict(C),grid_bits=gb,models=results,budget=B.receipt(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase473_matched_pair_source_fit.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
