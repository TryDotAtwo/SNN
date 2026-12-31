from pathlib import Path
from semantic_context_online import OnlineKAT
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
import ctypes as C,math,json,time,resource,hashlib,bisect
TOP=(1<<64)-1;HALF=1<<63;Q=1<<62;TQ=3*Q
class Bits:
 def __init__(self):self.z=bytearray();self.acc=0;self.n=0
 def bit(self,b):
  self.acc=(self.acc<<1)|int(b);self.n+=1
  if self.n==8:self.z.append(self.acc);self.acc=self.n=0
 def finish(self):
  if self.n:self.z.append(self.acc<<(8-self.n))
  return bytes(self.z)
class Reader:
 def __init__(self,z):self.z=z;self.i=0
 def bit(self):
  i=self.i;self.i+=1
  return (self.z[i//8]>>(7-i%8))&1 if i//8<len(self.z)else 0
def total(N):
 # -N log2(1−256/B) <= 2N*256/(B−256) <=1, using ln2≥1/2.
 x=256*(2*N+1);B=1<<(x-1).bit_length()
 assert B<=Q
 return B
class Codec:
 def __init__(self,lib,cp,N,mem):
  self.X=OnlineKAT(lib,cp,N,mem);self.B=total(N);self.c=(C.c_uint64*257)();self.f=self.X.lib.kat_cdf
  self.f.restype=C.c_int;self.f.argtypes=[C.c_void_p,C.c_uint64,C.c_void_p]
 def cdf(self):
  if self.f(self.X.h,self.B,self.c):raise RuntimeError('CDF failed')
  return self.c
 def observe(self,c):self.X.observe(c)
 def close(self):self.X.close()
def encode(raw,cp,mem,lib):
 X=Codec(lib,cp,len(raw),mem);lo=0;hi=TOP;wait=0;bits=Bits();nll=0.
 def emit(b):
  nonlocal wait
  bits.bit(b)
  for _ in range(wait):bits.bit(1-b)
  wait=0
 for c in raw:
  F=X.cdf();r=hi-lo+1;nll-=math.log2((F[c+1]-F[c])/X.B)
  hi=lo+r*F[c+1]//X.B-1;lo=lo+r*F[c]//X.B
  while True:
   if hi<HALF:emit(0)
   elif lo>=HALF:emit(1);lo-=HALF;hi-=HALF
   elif lo>=Q and hi<TQ:wait+=1;lo-=Q;hi-=Q
   else:break
   lo*=2;hi=2*hi+1
  X.observe(c)
 wait+=1;emit(0 if lo<Q else 1);p=bits.finish();st=X.X.stats();X.close()
 return b'KAR1'+field(cp)+put(len(raw))+field(p),nll,st
def decode(blob,mem,lib):
 assert blob[:4]==b'KAR1';cp,p=readfield(blob,4);N,p=get(blob,p);z,p=readfield(blob,p);assert p==len(blob)
 X=Codec(lib,cp,N,mem);lo=0;hi=TOP;rr=Reader(z);v=0
 for _ in range(64):v=(v<<1)|rr.bit()
 out=bytearray()
 for _ in range(N):
  F=X.cdf();r=hi-lo+1;k=((v-lo+1)*X.B-1)//r
  c=bisect.bisect_right(F,k)-1
  assert 0<=c<256
  hi=lo+r*F[c+1]//X.B-1;lo=lo+r*F[c]//X.B
  while True:
   if hi<HALF:pass
   elif lo>=HALF:lo-=HALF;hi-=HALF;v-=HALF
   elif lo>=Q and hi<TQ:lo-=Q;hi-=Q;v-=Q
   else:break
   lo*=2;hi=2*hi+1;v=2*v+rr.bit()
  out.append(c);X.observe(c)
 st=X.X.stats();X.close();return bytes(out),st
def main():
 lib='./libsemantic_context_arithmetic.so';cp=Path('phase79_context_attention_selected.bin').read_bytes();mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap']
 for raw in (b'a',b'aaaaababa',bytes(range(256)),b'abcd'*32):
  z,q,s=encode(raw,cp,mem,lib);v,st=decode(z,mem,lib);assert v==raw
 raw=Path('phase81_pg1228_test.raw').read_bytes();t=time.monotonic();z,nll,st=encode(raw,cp,mem,lib);enc=time.monotonic()-t
 t=time.monotonic();y,sd=decode(z,mem,lib);dec=time.monotonic()-t;assert y==raw
 out={'scope':'actual complete physical lossless arithmetic code and independently decoded same already-scored Darwin bytes; no new fitting','raw_bytes':len(raw),'code_bytes':len(z),'bits_per_byte':8*len(z)/len(raw),'checkpoint_bytes':len(cp),'total_freq':total(len(raw)),'quantized_NLL_bits':nll,'encode_s':enc,'decode_s':dec,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'decoded_sha':hashlib.sha256(y).hexdigest(),'code_sha':hashlib.sha256(z).hexdigest(),'encoder_stats':st,'decoder_stats':sd}
 Path('phase85_arithmetic_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if not isinstance(v,dict)})
if __name__=='__main__':main()
