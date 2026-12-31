"""Learns a complete atom program and a low-bit rate per disjoint causal target role. Shared source grammar implicit; full row and header bytes charged. Floating comparisons not exact interval certificates."""
import math,bisect,time,zlib,hashlib
from collections import defaultdict
from pretrain_value_selector import LN2,vi,getv,best_rate,logmix
from pretrain_record_objects_memory import Memory
def cpbytes(p):return bytes([p[0]])+b''.join(vi(int(x)) for x in p[1:])
def rowwire(ctx,p,rate):return vi(ctx[0])+vi(ctx[1])+cpbytes(p)+bytes([rate])
def gain(lp,w,y,c,r):
 if w is None or not r:return 0.
 j=r
 return logmix(j,-lp) if (w==y if c else w.startswith(y)) else math.log1p(-j/256)
def unpack(w):
 if not w:return {}
 if w[:3]!=b'RO1':raise ValueError('header')
 n,i=getv(w,3);out={}
 for _ in range(n):
  tg,i=getv(w,i);pos,i=getv(w,i);op=w[i];i+=1;v=[op]
  for j in range((1,2,2,4,4,1)[op]):
   x,i=getv(w,i);v.append(x)
  a=w[i];i+=1
  if not a or (tg,pos) in out:raise ValueError('row')
  out[tg,pos]=(tuple(v),a)
 if i!=len(w):raise ValueError('trailing')
 return out
class Stat:
 __slots__=('n','hit')
 def __init__(self):self.n=0;self.hit=[]
def stats(docs,bg):
 counts=defaultdict(dict);ex=defaultdict(list);rank=defaultdict(lambda:defaultdict(list));fields=0;wb=0.;nll=0.;maxmem=0;seen=set()
 for d in docs:
  H=Memory(bg)
  for ctx,prefix,y,closed,lp,delim in bg.events(d):
   seen.add(y);cs=counts[ctx];rh=rank[ctx];n=len(H.history);fields+=1;ex[ctx].append(n)
   if closed:ind=H.offsets.get(y,())
   else:ind=(i for w,positions in H.offsets.items() if w.startswith(y) for i in positions)
   for ix in ind:rh[n-1-ix].append(-lp)
   for prog,w,t in H.candidates(prefix):
    v=cs.get(prog)
    if v is None:v=Stat();cs[prog]=v
    v.n+=1
    if w==y if closed else w.startswith(y):v.hit.append(-lp)
   if closed:
    H.field(y)
    if delim==10:H.record(prefix+(y,))
  wb+=bg.last_raw;nll+=bg.last_hist
  maxmem=max(maxmem,sum(len(z) for m in H.idx.values() for z in m.values()))
 for ctx,ms in rank.items():
  ex[ctx].sort()
  for j,ls in ms.items():
   v=Stat();v.n=len(ex[ctx])-bisect.bisect_right(ex[ctx],j);v.hit=ls;counts[ctx][(0,j)]=v
 return counts,dict(fields=fields,wb_nll=-wb,open_hist_nll=-nll,unique_train_field_spellings=len(seen),peak_stored_key_target_pairs=maxmem),seen
def fit(S,allow_keys):
 keys=[];tested=0;alive=0
 for ctx,cs in S.items():
  best=None
  for p,s in cs.items():
   if not allow_keys and p[0] in (3,4):continue
   tested+=1
   if not s.hit:continue
   wire=rowwire(ctx,p,1)
   # If disabled may still produce many hits under censored empty prefix; but their gain upper is exactly zero.
   if sum(s.hit)<=len(wire)*8*LN2:continue
   alive+=1;g,r=best_rate(s.n,s.hit)
   if not r:continue
   wire=rowwire(ctx,p,-r);net=g-len(wire)*8*LN2;score=(-net,len(wire),wire)
   if net>0 and (best is None or score<best[0]):best=(score,net,g,wire,ctx)
  if best:keys.append(best)
 keys.sort(key=lambda z:(-z[1],z[4]));best=0.;pick=0;v=0.
 for n,row in enumerate(keys,1):
  v+=row[1];q=v-8*LN2*(3+len(vi(n)))
  if q>best:best=q;pick=n
 if not pick:return b'',dict(considered=tested,could_pay=alive,rows=0,gain=0.,net=0.,bytes=0)
 keep=sorted(keys[:pick],key=lambda z:z[-1]);wire=b'RO1'+vi(len(keep))+b''.join(z[3] for z in keep);g=sum(z[2] for z in keep)
 return wire,dict(considered=tested,could_pay=alive,rows=len(keep),gain=g,net=g-8*LN2*len(wire),bytes=len(wire),sha=hashlib.sha256(wire).hexdigest(),keyed_rows=sum(p[0] in (3,4) for p,j in unpack(wire).values()))
