"""Actual complete natural TRAIN source linked+detached shared pointer
mixture, same learned common-prefix STOP and accepted uniform donor.
Directed actual all-column tangent, finite structural/exchange offers,
matched strongest detached-only bank. Physical RPT3 overlay code.
"""
from pathlib import Path
from fractions import Fraction as F
from relative_pointer_packet import Packet,Budget,acquire
from relative_pointer_matrix import Matrix,roster,NativeGradient,Solver,Column
from raw_segment_pointer_overlay import FragmentOriginOverlay as Overlay
from phase402_raw_observer_panel import blob
import hashlib,json,time,sys,resource
def main():
 t=time.monotonic();p='phase450_fragment_origin_pointer.private.jsonl';sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest();st=sha(p);owner=hashlib.sha256(Path('phase442_joint_portable.private.bin').read_bytes()+Path('phase445_natural_segment_birth.cp.private.bin').read_bytes()+Path('phase449_fragment_query_origin.cp.private.bin').read_bytes()).hexdigest();P=Packet(p,owner_certified=True);rows=[json.loads(x)for x in Path(p).read_text().splitlines()[1:]];mb=max(max(int(a).bit_length(),int(b).bit_length())for a,b in (q['reserve_floor']for q in rows));mx=max(max(x['lengths'])for x in rows);del rows
 # Actual finite source geometry cap. Matrix storage 2*N*K int64,
 # plus physical point ledger, and an actual available-memory guard.
 avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024
 limb=4*(mb+2*P.bits+max(mx,P.frames).bit_length()+64);B=Budget(sys.maxsize,max(1,avail//8),limb,360);X=acquire(P,B,detached=True,owner_certified=True);C=roster(X);assert sha(p)==st
 if 16*P.frames*len(C)>avail:raise MemoryError('actual complete packed matrix exceeds available memory')
 print('actual source roster',len(C),'frames',P.frames,'matrix_bytes',16*P.frames*len(C),flush=True)
 N=NativeGradient('./librelative_pointer_matrix.so')
 def price(row):
  z=Overlay(tuple(row)).wire();return z,8*len(blob(z))if z else 0
 def floor(S):
  return min((price(((c,1),))[1]for c in S if c.kind),default=0)
 def run(M,ids,initial):
  cols=tuple(M.columns[k]for k in ids);S0=1<<24
  with Solver(M,N,ids,24,price,floor,floor(cols),owner_certified=True)as s:
   Q=s.run(initial);p=Q['best'];R=dict(rows=[dict(kind=M.columns[k].kind,offset=M.columns[k].offset,ticket=w)for k,w in p.row],cp_bytes=len(p.cp),fee_bits=p.fee,raw_gain=[v/S0 for v in p.raw],paid_gain=[v/S0 for v in p.paid],all_rate_raw_upper=None if Q['raw_upper']is None else Q['raw_upper']/S0,active_paid_upper=None if Q['active_paid_upper']is None else Q['active_paid_upper']/S0,rounds=Q['rounds'],structural_points=Q['points'],reason=Q['reason']);print(json.dumps(R),flush=True);return p,R
 with Matrix(P,B,C,44,st,owner,owner_certified=True)as M:
  print('matrix complete',round(time.monotonic()-t,2),flush=True)
  d,DR=run(M,tuple(k for k,c in enumerate(C)if c.kind in (0,2)),((0,1),))
  j,JR=run(M,tuple(range(len(C))),d.row)
  assert sha(p)==st
  for name,P0 in [('detached',d),('joint',j)]:
   if P0.paid[0]>0:Path('phase451_'+name+'.cp.private.bin').write_bytes(P0.cp)
  R=dict(scope='complete actual all witnessed linked+detached proper shift simplex, same frozen fragment STOP and strongest raw-pointer baseline, finite paid column exchange offers and all-rate continuous U; source only, no correctness or heldout',frames=M.n,columns=M.k,linked=sum(c.kind==1 for c in C),detached=sum(c.kind==2 for c in C),matrix_bits=M.bits,source_packet_sha256=st,old_checkpoint_sha256=owner,detached_control=DR,joint=JR,strict_query_gain_certified=bool(any(x['kind']==1 for x in JR['rows'])and DR['active_paid_upper']is not None and JR['paid_gain'][0]>max(0,DR['active_paid_upper'])),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,receipt=B.receipt());Path('phase451_joint_pointer_mixture.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
