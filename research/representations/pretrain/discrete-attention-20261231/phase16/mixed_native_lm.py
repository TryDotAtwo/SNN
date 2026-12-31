"""One proper raw causal mixture of learned native arithmetic + object-address sources.
No domain labels at inference. Source experts frozen; only architecture gates trained
on new mixed-FIT split, prior experts trained outer sources so split conditional.
"""
import math,json,gzip,hashlib,base64,sys,time
import numpy as np
from collections import defaultdict
from gsm_raw_arithmetic import docload,basefit,uv,field
from gsm_arithmetic_deploy import unpackgrammar,packbase,unpackbase
from gsm_compose_deploy import ComposedLM,unpack_comp
from pretrain_record_objects_offer import Offer
class ArOffer(ComposedLM):
 def __init__(self,wire,comp):
  o,R=unpackgrammar(wire);super().__init__({(0,0):(0,0,{})},0,R,unpack_comp(comp));self.off=None
 def reset(self):
  super().reset();self.off=None
 def addgap(self,c):
  self.gap.append(c)
  if self.pair is None:return
  a,b,op=self.pair;r=self.rules.get((op,bytes(self.gap)))
  if r is None:return
  suf,oid,g,v=r;q=self.predict_atom(op,bytes(self.gap),suf,oid,v,a,b)
  if q is not None:self.off=(q+suf,g)
 def step(self,c):
  self.off=None;self.pos+=1;self.lex(c);return self.off
def load_docs():
 D=[]
 for d in docload('gsm8k_train.jsonl'):D.append((0,d))
 with gzip.open('record_train_docs.json.gz','rt') as f:
  for x in json.load(f):D.append((1,base64.b64decode(x)))
 b=open('qgrd_plateau_fresh_train.bin','rb').read()
 for i in range(0,len(b),4096):D.append((2,b[i:i+4096]))
 return D
def split(d):return int.from_bytes(hashlib.sha256(d).digest(),'big')%5
def probs(B,h,k,y):
 n,z,c=B[(0,0)];p=(c.get(y,0)+.5)/(n+128)
 for m in range(1,k+1):
  x=B.get((m,h&((1<<(8*m))-1)))
  if x:
   n,z,c=x;p=(c.get(y,0)+z*p)/(n+z)
 return p
def base_arrays(d,B,order=4,S=(44,10)):
 l=np.empty(len(d)+1);l[0]=0.;D=np.empty(len(d)+1);h=k=0;mask=(1<<(8*order))-1
 for i,y in enumerate(d):
  D[i]=sum(probs(B,h,k,z) for z in S)
  l[i+1]=l[i]+math.log(probs(B,h,k,y));h=((h<<8)|y)&mask;k=min(order,k+1)
 D[-1]=sum(probs(B,h,k,z) for z in S);return l,D
def mix_arrays(d,models,S):
 L=[];M=[]
 for B in models:
  l,m=base_arrays(d,B,4,S);L.append(l);M.append(m)
 A=np.stack(L);M=np.stack(M);Z=np.logaddexp.reduce(A,axis=0)
 return Z-math.log(len(models)),np.sum(np.exp(A-Z)*M,axis=0)
def proposals(d,aw,cw,ow):
 A=ArOffer(aw,cw);O=Offer(ow);events=[]
 def obj():
  z=O.offer()
  if z is None or z[0] is None or not z[1]:return None
  v,j,S=z;return v,j/256,S
 z=obj()
 if z is not None:events.append((0,None,z))
 for i,x in enumerate(d,1):
  a=A.step(x);O.observe(x);b=obj() if x in O.delimiters else None
  if a is not None or b is not None:events.append((i,a,b))
 return events
def ratios(d,L,M,E):
 out=[]
 for pos,a,b in E:
  if pos>=len(d):continue
  ra=rb=-math.inf;la=lb=0;ga=gb=0.
  if a is not None:
   v,ga=a;la=len(v);l=min(la,len(d)-pos)
   if d[pos:pos+l]==v[:l]:ra=-(L[pos+l]-L[pos])
  if b is not None:
   v,gb,S=b;lb=len(v)+1;l=min(len(v),len(d)-pos)
   if d[pos:pos+l]==v[:l]:
    if len(d)-pos<=len(v):rb=-(L[pos+l]-L[pos])
    elif d[pos+len(v)] in S:
     # native field atom then base conditional delimiter, ratio removes delim mass
     rb=-(L[pos+len(v)]-L[pos])-math.log(M[pos+len(v)])
  out.append((pos,la,lb,ga,gb,ra,rb))
 return out
def schedule(rows,active):
 A,B=active;out=[]
 for src,E in rows:
  end=-1
  for pos,la,lb,ga,gb,ra,rb in E:
   if pos<end:continue
   aa=A and ga>0;bb=B and gb>0
   if not aa and not bb:continue
   end=pos+max(la if aa else 0,lb if bb else 0)
   out.append((src,ga if aa else 0,gb if bb else 0,ra,rb))
 if not out:return np.empty((0,5))
 return np.array(out,np.float64)
def increments(T,a,b,order):
 if not len(T):return np.empty(0)
 ga=T[:,1]*a/256;gb=T[:,2]*b/256
 with np.errstate(divide='ignore',invalid='ignore'):
  la=np.log(ga)+T[:,3];lb=np.log(gb)+T[:,4];ba=np.log1p(-ga);bb=np.log1p(-gb)
  if order==0:lb+=ba
  else:la+=bb
  return np.logaddexp(np.logaddexp(la,lb),ba+bb)
def obj(T,a,b,o):return float(np.sum(increments(T,a,b,o)))
def opt(T,active,o):
 a=256 if active[0] else 0;b=256 if active[1] else 0
 def best(f):
  lo=1;hi=256
  while lo<hi:
   m=(lo+hi)//2
   if f(m+1)>f(m):lo=m+1
   else:hi=m
  return lo
 seen=set()
 while (a,b) not in seen:
  seen.add((a,b));old=a,b
  if active[0]:a=best(lambda x:obj(T,x,b,o))
  if active[1]:b=best(lambda x:obj(T,a,x,o))
  if old==(a,b):break
 return a,b,obj(T,a,b,o)
def cpwire(bases,a,b,o,aw,cw,ow):
 # Exact serialized model: byte gate minus1, flags, field lengths, original modules.
 flag=(1 if a else 0)|(2 if b else 0);W=b'MNL1'+bytes([len(bases),flag,o])
 if a:W+=bytes([a-1])
 if b:W+=bytes([b-1])
 W+=b''.join(field(x) for x in bases)
 if a:W+=field(aw)+field(cw)
 if b:W+=field(ow)
 return W
def fit():
 t=time.perf_counter();D=load_docs();F=[(s,d) for s,d in D if split(d)!=0];V=[(s,d) for s,d in D if split(d)==0]
 aw=open('gsm_joint.bin','rb').read();cw=open('gsm_compose.bin','rb').read();ow=open('record_offer.bin','rb').read()
 print('split',[(s,sum(a==s for a,d in F),sum(len(d) for a,d in F if a==s),sum(a==s for a,d in V)) for s in range(3)],flush=True)
 B=basefit([d for s,d in F],4);Bs=[basefit([d for a,d in F if a==s],4) for s in range(3)]
 wb=packbase(B,4);wbs=[packbase(b,4) for b in Bs];print('model_bytes',len(wb),list(map(len,wbs)),flush=True)
 def array_table(rows,name):
  TC=[];TM=[];bc=defaultdict(float);bm=defaultdict(float)
  for j,(s,d) in enumerate(rows):
   E=proposals(d,aw,cw,ow)
   L,M=base_arrays(d,B);A,Z=mix_arrays(d,Bs,(44,10))
   bc[s]-=L[-1];bm[s]-=A[-1];TC.append((s,ratios(d,L,M,E)));TM.append((s,ratios(d,A,Z,E)))
   if (j+1)%1000==0:print(name,j+1,flush=True)
  return {'common':TC,'universal':TM},{'common':dict(bc),'universal':dict(bm)}
 tables,bgres=array_table(F,'fit');allres=[]
 for bg in ('common','universal'):
  bases=[wb] if bg=='common' else wbs
  for arm,act in [('off',(False,False)),('arithmetic',(True,False)),('object',(False,True)),('both',(True,True))]:
   train=schedule(tables[bg],act);opts=[]
   for order in ((0,1) if arm=='both' else (0,)):
    a,b,gain=opt(train,act,order);opts.append((gain,a,b,order))
   g,a,b,o=max(opts);wire=cpwire(bases,a,b,o,aw,cw,ow);bytes_=len(wire)
   row={'background':bg,'arm':arm,'a':a,'b':b,'order':o,'wire_bytes':bytes_,'wire_sha256':hashlib.sha256(wire).hexdigest(),'train_base_nll':bgres[bg],'train_gain':g,'train_events':len(train),'priced_train_nll':sum(bgres[bg].values())-g+8*bytes_*math.log(2)}
   allres.append(row);name='mixed_'+bg+'_'+arm+'.bin';open(name,'wb').write(wire);print('frozen',row,flush=True)
 # Architecture choose TRAIN exact physical wire and proper raw NLL only.
 best=min(allres,key=lambda x:x['priced_train_nll']);open('mixed_native_frozen.json','w').write(json.dumps({'arms':allres,'winner':best},indent=2));print('winner frozen',best,flush=True)
 # Only after all actual wire and training selection sealed evaluate the conditional split.
 VT,VB=array_table(V,'dev')
 for row in allres:
  bg=row['background'];a=row['a'];b=row['b'];o=row['order'];dev=schedule(VT[bg],(a>0,b>0));v=increments(dev,a,b,o)
  row['dev_base_nll']=VB[bg];row['dev_gain']=float(v.sum());row['dev_events']=len(dev);row['dev_gain_by_source']={s:float(v[dev[:,0]==s].sum()) for s in range(3)}
  print('eval',row,flush=True)
 open('mixed_native_result.json','w').write(json.dumps({'arms':allres,'winner':best,'time':time.perf_counter()-t},indent=2))
if __name__=='__main__':fit()
