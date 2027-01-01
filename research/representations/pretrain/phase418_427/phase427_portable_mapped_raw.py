"""Actual accepted source-born address map + read gates, full portable
checkpoint and first causal TRAIN frame native parity; no validation.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields
from phase416_raw_gate_reader import Online,KReader,direct_state
from phase427_mapped_raw_reader import MappedOnline
from recovered_source_base import u,dy
from fractions import Fraction as F
from collections import Counter
import struct,json,time,resource,hashlib
def main():
 t=time.monotonic();I=fields();B=Online.read(Path('phase416_raw_gate_portable.private.bin').read_bytes());cp=Path('phase425_0.cp.private.bin').read_bytes();M=MappedOnline(B.P,B.dcp,direct_state(B.A,B.C),cp);z=M.snapshot();N=MappedOnline.read(z);assert N.snapshot()==z and M.law()==N.law()
 Path('phase427_mapped_raw_portable.private.bin').write_bytes(z);empty=direct_state(B.A,[Counter()for _ in B.A]);ng=b'JLG1'+u(M.gate.d)+bytes((1,1,1,1))+u(0)+u(0)
 a=MappedOnline(KReader(B.P.M),B.dcp,empty,cp);b=Online(KReader(B.P.M),B.dcp,empty,ng);ratio=F(1);n=0
 for w in I[0]:
  for y in (*w,256):ratio*=a.observe(y)/b.observe(y);n+=1
 assert a.P.reset_boundary()and b.P.reset_boundary()and sum(a.law())==1
 q=Path('phase424_raw_selector.private.bin').read_bytes();assert q[:4]==b'LGT1';pos=12;l=h=F(1)
 for _ in range(n-1):
  j,k=struct.unpack_from('<HB',q,pos);pos+=3;key=q[pos:pos+k];pos+=k;N,D,ml,el,mh,eh=struct.unpack_from('<QQQqQq',q,pos);pos+=48;r=M.gate.rate(j,key);l*=1-r+r*dy(ml,el);h*=1-r+r*dy(mh,eh)
 assert l<=ratio<=h
 R=dict(scope='actual source-only accepted RLG2 mapped raw key operator + learned raw-at-mapped-depth gate, exact canonical portable restore and actual first TRAIN frame native ratio parity; not independent quality',frames=len(I),portable_bytes=len(z),prior_portable_bytes=len(Path('phase416_raw_gate_portable.private.bin').read_bytes()),mapped_descriptor_bytes=len(M.addr.z),mode=M.mode,gate_bytes=len(M.gcp),extension_and_gate_bytes=len(M.extension),gate_overrides=len(M.gate.over),mapped_bindings=len(M.addr.p),persistent_local_bytes=0,exact_restore=True,exact_next_law=True,first_frame_events=n,first_frame_directed_native_parity=True,portable_sha256=hashlib.sha256(z).hexdigest(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase427_portable_mapped_raw.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
