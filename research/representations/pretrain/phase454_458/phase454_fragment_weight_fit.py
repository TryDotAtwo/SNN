"""Actual shared query fragment operation row weighting on physical
fragment copy-origin posterior. Strong current FF provider baseline
vs actual strongest measured byte-projected response control. Complete
source row exposure and directed nonlinear tied-rate upper; raw query
fragment identity only, no semantic labels, target offsets or test.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from relative_pointer_packet import Packet,Budget
from fragment_injection_weights import Panel,Model
from raw_segment_pointer_overlay import FragmentOriginOverlay
from causal_native_package import Reader,blob
from fractions import Fraction as F
import pickle,json,hashlib,time,resource,sys,math
def main(sec):
 t=time.monotonic();I=fields();p='phase450_fragment_origin_pointer.private.jsonl';sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();st=sha(p);P=Packet(p,owner_certified=True);data=pickle.loads(Path('phase449_fragment_origin.private.bin').read_bytes());r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();r=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert r.raw(4)==b'QFC1';q=F(r.uint(),r.uint());oldcp=Path('phase451_joint.cp.private.bin').read_bytes();G=FragmentOriginOverlay.read(oldcp);M=Model(oldcp,b'',());mx=max(max(B.numerator.bit_length(),B.denominator.bit_length())for fr in data for B,D,ids,N,y in fr);mb=max(max(a.bit_length(),b.bit_length())for a,b in (json.loads(s)['reserve_floor']for s in Path(p).read_text().splitlines()[1:]));avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024;B=Budget(sys.maxsize,avail//8,4*(max(mx,mb)+2*P.bits+64),sec)
 oldbyte=json.loads(Path('phase447_joint_pointer_mixture.json').read_text())['joint']['paid_gain'];oldfrag=json.loads(Path('phase451_joint_pointer_mixture.json').read_text())['joint']['paid_gain'];gap=oldbyte[1]-oldfrag[0];S0=1<<44;need=math.ceil(gap*S0)
 def fee(k,v):
  z=Model(oldcp,b'',((k,v),)).wire();return 8*(len(blob(z))-len(blob(oldcp)))
 with Panel(B,44,P.frames,q,G.row,P.S,st,sha('phase451_joint.cp.private.bin'),owner_certified=True)as A:
  for f,row,ev in zip(I,P.rows(B),data,strict=True):
   W=f[1].split(bytes((d,)));assert len(W)==len(ev)
   A.add(row,tuple((w,*e)for w,e in zip(W,ev)),owner_certified=True)
  O=A.directions(M.min_fee);print('actual row menu',len(O),'positive upper',sum(o.paid_upper>0 for o in O),'above strongest gap',sum(o.paid_upper>need for o in O),flush=True)
  R=A.search(O,fee,M.min_fee,required=need,stop_on_witness=True,owner_certified=True);a,b,k,v,f=R['best'];best=dict(key_bytes=None if k is None else len(k),rate=[v.numerator,v.denominator],paid_gain=[a/S0,b/S0],fee_bits=f,raw_gain=[a/S0+f,b/S0+f]);out=dict(scope='actual shared raw query fragment injection identity row reweighting, full source conditional response after same QFC and segment/raw baseline, candidate Phase451 vs strongest measured Phase447; only single physical row at a time; no heldout',frames=A.frames,events=A.events,hits=A.hits,rows=len(O),actual_positive_paid_upper=sum(o.paid_upper>0 for o in O),above_competitor_gap=sum(o.paid_upper>need for o in O),required_strongest_gap=gap,best=best,all_single_row_paid_upper=R['upper']/S0,tested=R['tested'],complete=R['complete'],goal_closed=R['goal_closed'],refused=R['refused'],strictly_beats_previous_measured=bool(a>need),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase454_fragment_weight_fit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
  if a>need:Path('phase454_fragment_weight_fit.cp.private.bin').write_bytes(Model(oldcp,b'',((k,v),)).wire())
 assert sha(p)==st
if __name__=='__main__':main(float(sys.argv[1]))
