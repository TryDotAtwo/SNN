"""Literal direct row delta-key control, same gzip and count law."""
import gzip,time,hashlib,json
from gsm_arithmetic_deploy import Cursor,packbase
from gsm_raw_arithmetic import uv
from mixed_native_deploy import unpack
from collections import Counter
def pack(B,order):
 w=bytearray(b'GBD1'+bytes([order])+uv(len(B)));prev=0;m0=-1
 for (m,h),(n,z,C) in sorted(B.items()):
  if m!=m0:prev=0;m0=m
  w+=bytes([m])+uv(h-prev)+uv(len(C));prev=h
  for y,c in sorted(C.items()):w+=bytes([y])+uv(c)
 return gzip.compress(w,mtime=0)
def decode(w):
 r=Cursor(gzip.decompress(w));assert r.take(4)==b'GBD1';order=r.take(1)[0];B={};prev=0;m0=-1
 for _ in range(r.u()):
  m=r.take(1)[0]
  if m!=m0:prev=0;m0=m
  h=prev+r.u();prev=h;z=r.u();C=Counter()
  for _ in range(z):
   y=r.take(1)[0];C[y]=r.u()
  B[(m,h)]=(sum(C.values()),len(C),C)
 assert r.i==len(r.b);return B,order
if __name__=='__main__':
 B=unpack(open('EM_initial.bin','rb').read())[0][0];t=time.perf_counter();w=pack(B,4);e=time.perf_counter()-t;t=time.perf_counter();Q,k=decode(w);d=time.perf_counter()-t;assert Q==B and k==4
 r=dict(wire=len(w),encode_s=e,decode_s=d,sha=hashlib.sha256(w).hexdigest());print(r);open('exact_repr_delta_result.json','w').write(json.dumps(r,indent=2))
