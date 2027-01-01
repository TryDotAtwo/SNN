"""Actual all-use source-native shared pointer displacement. No target
offset metadata. Complete inverse hit/miss derivative acquisition and
one highest certified lower direction per linked/detached contract,
then exact shared-rate fits incl matched same-offset detached control.
Physical optional RPT2 decoder planned, code tariff includes its blob.
"""
from pathlib import Path
from fractions import Fraction as F
from recovered_source_base import u
from phase402_raw_observer_panel import blob
from relative_pointer_packet import Packet,Budget,acquire,fit
import hashlib,json,time,sys,resource

def code(mode,d,r):
 if not r:return b''
 zig=2*d if d>=0 else -2*d-1
 return b'RPT2'+bytes((mode,))+u(zig)+u(r.numerator)+u(r.denominator)
def main():
 t=time.monotonic();p='phase432_pointer.private.jsonl';sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest();st=sha(p);old=sha('phase433_natural_raw_portable.private.bin');P=Packet(p,owner_certified=True);rows=[json.loads(q)for q in Path(p).read_text().splitlines()[1:]];mx=max(max(r['lengths'])for r in rows); limb=4*(max(max(int(a).bit_length(),int(b).bit_length())for a,b in (q['reserve_floor']for q in rows))+2*P.bits+max(mx,P.frames).bit_length()+64);del rows
 # Each additive difference ledger has at most 2*mx+3 physical offset
 # keys (width sum <=25); leave room for actual N-frame rate tape.
 B=Budget(sys.maxsize,32*(2*mx+3)+16*P.frames,limb,180);X=acquire(P,B,detached=True,owner_certified=True);assert sha(p)==st
 G=X['grid'];C={};top={}
 for mode,R in X['directions'].items():
  V=[x for x in R if x.derivative[0]>0];Q=max(V,key=lambda x:(x.derivative[0],-len(u(2*x.offset if x.offset>=0 else -2*x.offset-1))),default=None);C[mode]=dict(witnesses=len(R),positive_lower=len(V),open_upper=sum(x.derivative[1]>0 for x in R),all_rate_raw_upper=max((x.all_rate_upper for x in R),default=0)/G,best_direction=None if Q is None else dict(offset=Q.offset,derivative=[v/G for v in Q.derivative],raw_upper=Q.all_rate_upper/G,hit_pairs=Q.hit_pairs))
  if Q is not None:top[mode]=Q.offset
 print('all complete derivative controls',json.dumps(C),flush=True)
 cases=[(m,d)for m,d in top.items()]
 if 'linked'in top:
  for m in ('detached','detached_active'):
   if (m,top['linked'])not in cases:cases.append((m,top['linked']))
 results=[];kinds={'linked':0,'detached':1,'detached_active':2};caps=[127,P.frames]
 for m,d in cases:
  k=kinds[m];fee=lambda r:8*len(blob(code(k,d,r)))if r else 0
  # Empty rate0 collapses to incumbent; min active wire includes
  # phase/selector contract and rational rate, one blob header.
  minimum=fee(F(1))
  S=1<<24;A=fit(P,B,d,m,24,caps,fee,minimum,st,old,owner_certified=True);assert sha(p)==st
  best=A['best'];q=best['point'];r=dict(mode=m,offset=d,rate=[q.rate.numerator,q.rate.denominator],raw_gain=[v/S for v in q.raw],paid_gain=[v/S for v in best['paid']],fee_bits=best['fee'],all_rate_raw_upper=A['raw_upper']/S,active_paid_upper=A['active_paid_upper']/S,finite_offers=len(A['offers']),endpoint_resolved=A['endpoint_resolved']);results.append(r);print(json.dumps(r),flush=True)
  if r['paid_gain'][0]>0:Path('phase434_'+str(k)+'_'+str(d)+'.cp.private.bin').write_bytes(code(k,d,q.rate))
 Q=dict(scope='actual complete source witnessed relative displacement derivative incl all misses, strongest certified derivative and same-offset controls exact all-use shared-rate fit, fixed strongest uniform span donor, finite fits not global optimizer; no heldout or correctness',packet_sha256=st,controls=C,fit=results,complete_acquire=True,receipt=B.receipt(),limb_cap=limb,prior_limb_refused=1024,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase434_natural_transport_fit.json').write_text(json.dumps(Q,indent=2));print(json.dumps(Q))
if __name__=='__main__':main()
