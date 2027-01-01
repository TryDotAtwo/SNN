"""Lossless portable storage of the same exact trained checkpoint.
This changes neither live state, learned model, nor inference cost.
Resource-aware archive layout; restore length explicitly bounded.
"""
import bz2,lzma,zlib
from causal_native_package import Reader,u

def layouts(z):
 if type(z)is not bytes:raise TypeError('actual checkpoint bytes')
 yield 0,z
 yield 1,zlib.compress(z)
 yield 2,bz2.compress(z)
 yield 3,lzma.compress(z)

def wire(kind,n,p):
 if kind not in range(4)or n<0:raise ValueError('actual storage layout')
 return b'JXC1'+bytes((kind,))+u(n)+p

def encode(z,*,admit=lambda kind:True):
 """Caller supplies admissible compression route/resource contract.
 Choose shortest actual stored bytes among completed physical layouts,
 never change the original checkpoint law.
 """
 if type(z)is not bytes:raise TypeError('actual checkpoint bytes')
 best=wire(0,len(z),z)
 for k,fun in ((1,zlib.compress),(2,bz2.compress),(3,lzma.compress)):
  if not admit(k):continue
  try:w=wire(k,len(z),fun(z))
  except (MemoryError,OSError,lzma.LZMAError):continue
  if (len(w),w)<(len(best),best):best=w
 return best

def decode(w,*,max_bytes,max_input_bytes=None,lzma_memory_limit=None):
 if type(w)is not bytes or type(max_bytes)is not int or max_bytes<0:raise ValueError('actual allowed storage restore')
 if max_input_bytes is not None and (type(max_input_bytes)is not int or max_input_bytes<0 or len(w)>max_input_bytes):raise ValueError('actual compressed input extent cap')
 if lzma_memory_limit is not None and (type(lzma_memory_limit)is not int or lzma_memory_limit<=0):raise ValueError('actual positive LZMA working memory cap')
 R=Reader(w)
 if R.raw(4)!=b'JXC1':raise ValueError('actual checkpoint storage tag')
 k=R.raw(1)[0];n=R.uint()
 if n>max_bytes:raise ValueError('actual restored extent cap')
 p=R.z[R.i:]
 if k==0:z=p
 elif k==1:
  A=zlib.decompressobj();z=A.decompress(p,n+1)
  if not A.eof or A.unused_data or A.unconsumed_tail:raise ValueError('actual exact complete zlib stream')
 elif k in (2,3):
  A=bz2.BZ2Decompressor()if k==2 else lzma.LZMADecompressor(memlimit=lzma_memory_limit);z=A.decompress(p,max_length=n+1)
  if not A.eof or A.unused_data:raise ValueError('actual exact complete compressed stream')
 else:raise ValueError('actual storage layout ID')
 if len(z)!=n:raise ValueError('actual exact restored extent')
 return z
