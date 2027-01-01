"""Actual full natural model state and first raw TRAIN parity against
independent complete source LGT1 and uniform span donor intervals.
No DEV/test access, CPU reference only.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase416_raw_gate_reader import KModel,KReader,Gate
from phase433_natural_raw_reader import NaturalOnline
from joint_latent_parse import Limits
from recovered_portable_role_checkpoint import advance
from recovered_source_base import u,dy
from fractions import Fraction as F
import sys,struct,pickle,json,time,resource,hashlib
def main():
 t=time.monotonic();I=fields();m=KModel.read(Path('phase429_ppm_cp.private.bin').read_bytes());g=Path('phase431_learned_local_gate.cp.private.bin').read_bytes();s=Path('phase430_substring_cp.private.bin').read_bytes();P=KReader(m)
 # Exact same observed PPM state advance. The learned local gate and
 # donor do not change writes; they reset rather than persist.
 for f in I:
  for w in f:advance(P,w)
 assert P.reset_boundary()
 N=sum(len(w)+1 for w in I[0][:-1]);mx=max(map(len,I[0][:-1]));L=Limits(sys.maxsize,sys.maxsize,360)
 Q=NaturalOnline(P,g,s,L);z=Q.snapshot();B=NaturalOnline.read(z,L);assert B.snapshot()==z and B.law()==Q.law();Path('phase433_natural_raw_portable.private.bin').write_bytes(z)
 # First actual TRAIN frame from empty PPM state, exact full stopped
 # ratio enclosed by independently generated native source gate ledger
 # and complete whole-field uniform donor ratio.
 a=NaturalOnline(KReader(m),g,s,L);ng=b'JLG1'+u(Q.old.gate.d)+bytes((1,1,1,1))+u(0)+u(0);ns=b'JSC1'+u(0);b=NaturalOnline(KReader(m),ng,ns,L);r=F(1);n=0;values=[]
 for w in I[0]:
  for y in (*w,256):
   r*=a.observe(y)/b.observe(y);n+=1
  values.append(len(w))
 assert a.P.reset_boundary()and b.P.reset_boundary()and sum(a.law())==1
 q=Path('phase431_local_gate_tape.private.bin').read_bytes();assert q[:4]==b'LGT1';p=12;lo=hi=F(1);G=Gate.read(g,len(m.h))
 for _ in range(n-1):
  j,k=struct.unpack_from('<HB',q,p);p+=3;key=q[p:p+k];p+=k;N,D,ml,el,mh,eh=struct.unpack_from('<QQQqQq',q,p);p+=48;v=G.rate(j,key);lo*=1-v+v*dy(ml,el);hi*=1-v+v*dy(mh,eh)
 Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)
 for j,rate in Q.rates.items():
  assert not G.default.get(j,0)and all(j0!=j for j0,k in G.over);p0,p1,_,_,D=Y[j][0];lo*=1-rate+rate*D/p1;hi*=1-rate+rate*D/p0
 assert lo<=r<=hi
 R=dict(scope='actual full natural raw PPM + learned JLG gates + geometric span donor portable state; exact canonical restore/full next-row parity, actual first TRAIN frame source ratio enclosed; no independent answer quality or GPU',frames=len(I),raw_bytes=sum(len(w)for f in I for w in f),portable_bytes=len(z),ppm_state_bytes=len(P.snapshot()),gate_bytes=len(g),span_cp_bytes=len(s),ppm_contexts=len(P.C),ppm_native_records=P.used,ppm_drops=P.dropped,ppm_max_count_bits=max(c.bit_length()for C in P.C.values()for c in C.values()),gate_overrides=len(Q.old.gate.over),persistent_local_bytes=0,first_frame_events=n,exact_first_frame_native_ratio=True,exact_restore=True,exact_next_law=True,portable_sha256=hashlib.sha256(z).hexdigest(),named=L.receipt(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase433_portable_natural_raw.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
