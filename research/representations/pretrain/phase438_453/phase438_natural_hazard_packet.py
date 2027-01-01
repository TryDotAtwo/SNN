"""Same actual RPT1 source anchors and all raw substring hit starts,
updated copy posterior and actual final prefix STOP for the accepted
proper learned hazard baseline. Common survival cancels in start
transport contrast. Response bytes only used in TRAIN scoring; query
provider is unchanged and no answer offsets/test.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from raw_prefix_hazard import Hazard
from fractions import Fraction as F
import json,pickle,hashlib,time,resource
def main():
 t=time.monotonic();p=Path('phase432_pointer.private.jsonl');z=p.read_bytes();oldsha=hashlib.sha256(z).hexdigest();R=list(map(json.loads,z.splitlines()));H=R[0];I=fields();Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)and len(I)==H['frames']==len(R)-1;s=1<<H['bits'];alpha=F(*H['alpha']);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));changed=0;zeros=0;sumcopy=[0,0];count=0
 def fl(x):return x.numerator//x.denominator
 def ce(x):return -((-x.numerator)//x.denominator)
 for i,(f,r)in enumerate(zip(I,R[1:])):
  w=f[-1];prior=f[:-1];assert r['target_len']==len(w)and r['lengths']==list(map(len,prior));hits=tuple((j,k)for j,k in r['hits']);U=hz.mass(w,prior,hits);h=hz.rate(w);assert 0<=U<=1
  Plo,Phi,_,_,D=Y[-1][i];assert 0<Plo<=Phi<=1
  wl=alpha*U/((1-alpha)*Phi+alpha*U);wh=alpha*U/((1-alpha)*Plo+alpha*U);assert 0<=wl<=wh<1;zeros+=not U;changed+=U!=D
  r['stop_hazard']=[h.numerator,h.denominator];r['copy_weight']=[fl(wl*s),min(s,ce(wh*s))];r['reserve_floor']=[(1-wh).numerator,(1-wh).denominator];sumcopy[0]+=r['copy_weight'][0];sumcopy[1]+=r['copy_weight'][1];count+=len(r['anchors'])
 data=''.join(json.dumps(r)+'\n'for r in R).encode();Path('phase438_hazard_pointer.private.jsonl').write_bytes(data);O=dict(scope='same complete actual natural TRAIN RPT1 query anchor provider, actual learned common-prefix STOP held fixed for all pointer controls; updated exact raw teacher-forced final hazard and copy branch posterior, no raw target metadata or test',frames=len(I),source_packet_sha256=oldsha,packet_sha256=hashlib.sha256(data).hexdigest(),anchor_positions=count,changed_donor_mass_frames=changed,zero_donor_mass_frames=zeros,copy_posterior_sum=[v/s for v in sumcopy],hazard_code_bytes=len(hz.wire()),fixed_point_bits=H['bits'],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase438_natural_hazard_packet.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
