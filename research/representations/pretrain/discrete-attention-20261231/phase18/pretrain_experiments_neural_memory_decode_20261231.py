"""Exact raw streaming memory decoder; causal updates after observed target.
QHRT recurrent resets256, independent physical memory reset4096.
"""
import collections,math,sys,time,json
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import qhrt as H
import memory as M
class Decoder:
 def __init__(self,cp):
  n=M.base_size(cp);self.net=H.Net(cp[:n]);self.spec=M.parse(cp[n:]);self.mode=self.spec['mode'];self.map={b:i for i,b in enumerate(self.net.a)}
  self.unknown=sorted(set(range(256))-self.map.keys());self.h=np.zeros((1,self.net.h),np.int64);self.prev=self.net.K;self.rawpos=0;self.pending=None
  if self.mode=='tree':
   self.nodes=[]
   def rec(t):
    i=len(self.nodes);self.nodes.append(t);t['_id']=i
    if 'feature' in t:rec(t['left']);rec(t['right'])
   rec(self.spec['tree'])
   self.counts=np.zeros((len(self.nodes),256),np.int32);self.total=np.zeros(len(self.nodes),np.int32)
  elif self.mode=='raw':self.maps=[{} for _ in self.spec['levels']]
  elif self.mode=='dense':
   self.keys=np.empty((M.MEM,(self.net.h+15)//16),np.uint64);self.vals=np.empty(M.MEM,np.uint8)
  self.reset_mem()
 def reset_mem(self):
  self.mpos=0;self.history=bytearray()
  if self.mode=='tree':self.counts.fill(0);self.total.fill(0)
  elif self.mode=='raw':
   for d in self.maps:d.clear()
 def state(self):
  if self.pending is None:self.pending=self.net.step(self.h,np.array([self.prev],np.int64))[0]
  return self.pending
 def base_vector(self):
  cat=self.net.distribution(self.state()[0]);out=[F(0)]*256
  for b,i in self.map.items():out[b]=cat[i]
  if self.unknown:
   q=cat[len(self.net.a)]/len(self.unknown)
   for b in self.unknown:out[b]=q
  return out
 def treepath(self):
  h=self.state()[0];t=self.spec['tree'];z=[]
  while True:
   z.append(t)
   if 'feature' not in t:return z
   t=t['right'] if h[t['feature']]>t['threshold'] else t['left']
 def rawkeys(self):
  return [bytes(self.history[-d:]) if d else b'' for d,e in self.spec['levels']]
 def dense_counts(self):
  if not self.mpos:return [0]*256,0,1
  q=M.packed(self.state().astype(np.int8))[0];d=[]
  for row in self.keys[:self.mpos]:
   c=0
   for a,b in zip(q,row):
    z=int(a)^int(b);z|=z>>2;z|=z>>1;c+=(z&0x1111111111111111).bit_count()
   d.append(c)
  lo=min(d);hi=max(d);lam=self.spec['penalty'];counts=[0]*256;n=0;D=1 if lam==M.HARD else 1<<(lam*(hi-lo))
  for x,y in zip(d,self.vals[:self.mpos]):
   w=int(x==lo) if lam==M.HARD else 1<<(lam*(hi-x))
   counts[int(y)]+=w;n+=w
  return counts,n,D
 @staticmethod
 def blend(p,c,n,e,D=1):
  if e==M.OFF or not n:return p
  a=(1<<e)*D;return [(a*z+int(v))/(int(n)+a) for z,v in zip(p,c)]
 def vector(self):
  p=self.base_vector()
  if self.mode=='tree':
   for t in self.treepath():
    i=t['_id'];p=self.blend(p,self.counts[i],int(self.total[i]),t['alpha'])
  elif self.mode=='raw':
   for d,key,(dep,e) in zip(self.maps,self.rawkeys(),self.spec['levels']):
    if key not in d:continue
    n,c=d[key];p=self.blend(p,[c.get(y,0) for y in range(256)],n,e)
  elif self.mode=='dense':
   c,n,D=self.dense_counts();p=self.blend(p,c,n,self.spec['alpha'],D)
  return p
 def observe(self,y):
  y=int(y);assert 0<=y<256
  h=self.state()
  if self.mode=='tree':
   for t in self.treepath():
    if t['alpha']==M.OFF:continue
    i=t['_id'];self.counts[i,y]+=1;self.total[i]+=1
  elif self.mode=='raw':
   for d,key in zip(self.maps,self.rawkeys()):
    n,c=d.get(key,(0,{}));c[y]=c.get(y,0)+1;d[key]=(n+1,c)
  elif self.mode=='dense':
   self.keys[self.mpos]=M.packed(h.astype(np.int8))[0];self.vals[self.mpos]=y
  if self.mode=='raw':self.history.append(y)
  self.mpos+=1
  self.h=h;self.prev=self.map.get(y,len(self.net.a));self.pending=None;self.rawpos+=1
  if self.rawpos%H.DOC==0:self.h.fill(0);self.prev=self.net.K
  if self.mpos==M.MEM:self.reset_mem()
 def storage(self):
  s=dict(mode=self.mode,observed_records=self.mpos,history_bytes=sys.getsizeof(self.history))
  if self.mode=='tree':s.update(node_count=len(self.nodes),count_array_bytes=self.counts.nbytes+self.total.nbytes)
  elif self.mode=='dense':s.update(allocated_key_value_bytes=self.keys.nbytes+self.vals.nbytes,used_key_value_bytes=self.mpos*(self.keys.shape[1]*8+1))
  elif self.mode=='raw':
   nkeys=sum(map(len,self.maps));pairs=sum(len(c) for d in self.maps for n,c in d.values())
   # Reachable Python object sizes, conservatively counts small integer references repeatedly.
   B=sum(sys.getsizeof(d)+sum(sys.getsizeof(k)+sys.getsizeof(v)+sys.getsizeof(v[0])+sys.getsizeof(v[1])+sum(sys.getsizeof(y)+sys.getsizeof(z) for y,z in v[1].items()) for k,v in d.items()) for d in self.maps)
   s.update(keys=nkeys,pairs=pairs,reachable_python_bytes_upper=B)
  return s
def check(cp,raw,lib):
 st=time.perf_counter();d=Decoder(cp);L=0.
 for y in raw[:H.DOC]:
  p=d.vector();assert sum(p,F(0))==1 and p[y]>0;z=p[y];L+=math.log2(z.denominator)-math.log2(z.numerator);d.observe(y)
 n=M.base_size(cp);P=M.prepare(raw[:H.DOC],cp[:n]);v=M.eval_memory(P,cp[n:],lib);assert abs(L-v)<1e-8*max(1,v),(L,v)
 d=Decoder(cp)
 for y in raw[:M.MEM-1]:d.observe(y)
 print(json.dumps(dict(type='DECODER_CHECK',mode=d.mode,raw_normalizations=H.DOC,stream_bits=L,batch_bits=v,storage=d.storage(),sec=time.perf_counter()-st)),flush=True)
if __name__=='__main__':check(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),M.loadlib(sys.argv[3]))
