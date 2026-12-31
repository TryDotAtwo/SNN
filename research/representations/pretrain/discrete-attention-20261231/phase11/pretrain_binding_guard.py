"""Guarded contextual correspondence: preserve raw history and add one alias-normalized candidate.
All routing features are equality/availability relations determined before the next record.
"""
import math,time,collections,numpy as np
from pretrain_raw_binding_identity import Arena
from pretrain_name_binding import rows,witnesses,readkey,writeval,pack,unpack,base_lp
def fill(out,q):
 if out is None:return None
 pre,body,end=out;return (q.indent if pre is None else pre)+body+end
class Linked:
 def __init__(self,shape):
  self.s=shape;self.a=Arena();self.rawmem={};self.normmem={};self.prev=(None,None,b'')
 def close(self,r):
  pr,pn,old=self.prev
  if r.raw.endswith(b'\n'):
   output=(None if r.indent==old else r.indent,r.body,r.ending)
   if pr is not None:self.rawmem[pr]=output
   if pn is not None:self.normmem[pn]=output
  raw=r.body or None;rk=readkey(self.s,r.body);nk=None if rk is None else self.a.resolve(rk,True)
  x=fill(self.rawmem.get(raw),r);y=fill(self.normmem.get(nk),r);self.prev=(raw,nk,r.indent)
  w=writeval(self.s,r.body)
  if w is not None:self.a.env[w[0]]=self.a.resolve(w[1],True)
  return x,y
def category(a,b):
 if a is None:return 0 if b is None else 2
 return (1 if b is None else (3 if a==b else 4))
def observations(R,D,shape,LP):
 out=collections.defaultdict(list);s=collections.Counter()
 for seq in D:
  m=Linked(shape)
  for i in seq:
   r=R[i];a,b=m.close(r)
   if i==seq[-1]:continue
   n=R[i+1].raw;c=category(a,b)
   if c==0:continue
   def hit(y):return y is not None and (n==y if n.endswith(b'\n') else y.startswith(n))
   mode=int(hit(a))+2*int(hit(b));out[c].append((mode,LP[i+1]))
   s[(c,mode)]+=1
 return out,s
def best(records,category,alias):
 # Exact convex-line search for each possible first tick; second coordinate finite search, no invented priors.
 R=np.array(records);m=R[:,0].astype(int);L=R[:,1];groups=[-L[m==k] for k in range(4)]
 def score(j,k):
  if j+k>255:return -math.inf
  B=math.log1p(-(j+k)/256);z=len(groups[0])*B
  for hits,vals in enumerate(groups[1:],1):
   if not len(vals):continue
   a=(j if hits&1 else 0)+(k if hits&2 else 0)
   z+=float(np.logaddexp(B,math.log(a/256)+vals).sum()) if a else len(vals)*B
  return z
 def search(j,cap):
  l=0;r=cap
  while l<r:
   q=(l+r)//2
   if score(j,q+1)>score(j,q):l=q+1
   else:r=q
  return l
 # For equal sources (category3) route to raw; keep its coverage with no claim for semantic emission.
 J=range(256) if category in (1,3,4) else (0,)
 z=(0.,0,0)
 for j in J:
  k=search(j,255-j) if alias and category in (2,4) else 0
  z=max(z,(score(j,k),-j,-k))
 return z[0],-z[1],-z[2]
def encoded(shape,rows):
 # Delegate only shape serialization, using a fixed nonzero marker tick to retain its framing.
 b=pack(shape,1,0);ret=bytearray(b'LN1'+len(b).to_bytes(2,'big')+b+bytes([len(rows)]))
 for c,(a,d) in sorted(rows.items()):ret.extend([c,a,d])
 return bytes(ret) if rows else b''
def unpack_link(w):
 if not w:return None,{}
 if len(w)<6 or w[:3]!=b'LN1':raise ValueError('LN1')
 m=int.from_bytes(w[3:5],'big');shape,_,_=unpack(w[5:5+m]);p=5+m;n=w[p];p+=1;r={}
 for _ in range(n):
  c,j,k=w[p:p+3];p+=3
  if c not in (1,2,3,4) or c in r or j+k>255 or (c==2 and j) or (c in (1,3) and k):raise ValueError('row')
  r[c]=j,k
 if p!=len(w):raise ValueError('framing')
 return shape,r
def fit(ds):
 tm=time.perf_counter();R,D=rows(ds);E,V,nn=witnesses(R,D);lp,_=base_lp(ds);res=[]
 for s in E:
  if len(V[s])<2:continue
  obs,stats=observations(R,D,s,lp);dd={}
  for alias in (False,True):
   rowspec={};g=0
   for c,O in obs.items():
    z,j,k=best(O,c,alias)
    if z>3*8*math.log(2):
     rowspec[c]=(j,k);g+=z
   w=encoded(s,rowspec);dd[alias]=dict(row_rates=rowspec,wire=w.hex(),bytes=len(w),gain_nats=g,net_nats=g-len(w)*8*math.log(2))
  # Independently raw-only source that need not compute/pay for the binding states.
  PO=[]
  for c,O in obs.items():
   if c in (1,3,4): PO.extend([(m&1,L) for m,L in O])
  raw,rt,_=best(PO,1,False)
  res.append(dict(shape=[v.hex() if v is not None else None for v in s],by_view=dd,independent_raw=dict(gain_nats=raw,tick=rt,wire=(b'RQ1'+bytes([rt])).hex(),wire_bytes=4,net_nats=raw-4*8*math.log(2)),counts={str(k):v for k,v in stats.items()}))
 return dict(docs=len(ds),train_bytes=sum(map(len,ds)),rows=len(R),results=res,wall_s=time.perf_counter()-tm)
