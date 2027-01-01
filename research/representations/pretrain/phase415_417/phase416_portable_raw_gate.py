"""Actual portable trained raw gate checkpoint and exact accepted code
replay on one source frame, same native pretarget ratio tape. No
independent test, no reasoning claim, no generalized throughput.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields
from phase416_raw_gate_reader import KModel,KReader,Online,Gate,direct_state,read_direct
from recovered_portable_role_checkpoint import advance
from recovered_source_base import u,dy
from causal_native_package import blob
from fractions import Fraction as F
from collections import Counter
import struct,json,time,resource,hashlib

def main():
 t=time.monotonic();I=fields();m=KModel.read(Path('phase411_ppm_cp.private.bin').read_bytes());d=Path('phase412_direct_cp.private.bin').read_bytes();s=Path('phase412_direct_state.private.bin').read_bytes();g=Path('phase415_learned_local_gate.cp.private.bin').read_bytes();A,C=read_direct(d,s,m);P=KReader(m)
 for f in I:
  for w in f:advance(P,w)
 assert P.reset_boundary();Q=Online(P,d,s,g);z=Q.snapshot();X=Online.read(z);assert X.snapshot()==z and Q.law()==X.law();Path('phase416_raw_gate_portable.private.bin').write_bytes(z)
 # Actual first TRAIN frame, identical initial owner state; compare
 # exact online target product to independent native local gate ledger.
 # No direct prior whole-field donors yet, so full ratio is exactly
 # the product of selected causal local mixture factors.
 empty=direct_state(A,[Counter()for _ in A]);ng=b'JLG1'+u(Q.gate.d)+bytes((1,1,1,1))+u(0)+u(0);a=Online(KReader(m),d,empty,g);b=Online(KReader(m),d,empty,ng);f=I[0];ratio=F(1);n=0
 for w in f:
  for y in (*w,256):ratio*=a.observe(y)/b.observe(y);n+=1
 assert a.P.reset_boundary()and b.P.reset_boundary()and sum(a.law())==1
 B=Path('phase415_local_gate_tape.private.bin').read_bytes();assert B[:4]==b'LGT1';i=12;l=h=F(1)
 # Native skips first unsupported event of actual frame, then every
 # later event has at least the empty context row positive.
 for _ in range(n-1):
  j,k=struct.unpack_from('<HB',B,i);i+=3;key=B[i:i+k];i+=k;N,D,ml,el,mh,eh=struct.unpack_from('<QQQqQq',B,i);i+=48;r=Q.gate.rate(j,key);l*=1-r+r*dy(ml,el);h*=1-r+r*dy(mh,eh)
 assert l<=ratio<=h
 R=dict(scope='actual trained full portable K-field raw PPM + direct word donor + sparse learned local gates; exact canonical frame-boundary restore and native parity first TRAIN frame; no independent quality',frames=len(I),raw_bytes=sum(len(w)for f in I for w in f),ppm_state_bytes=len(P.snapshot()),direct_cp_bytes=len(d),direct_state_bytes=len(s),learned_gate_cp_bytes=len(g),portable_bytes=len(z),ppm_contexts=len(P.C),ppm_native_records=P.used,ppm_drops=P.dropped,ppm_max_count_bits=max(c.bit_length()for C in P.C.values()for c in C.values()),gate_overrides=len(Q.gate.over),gate_local_persistent=0,exact_restore=True,exact_next_law=True,first_frame_events=n,first_frame_directed_native_parity=True,portable_sha256=hashlib.sha256(z).hexdigest(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase416_portable_raw_gate.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
