"""FIT-only exact raw field likelihood and shared variable-length map acquisition.
Finite-map candidate search; no Unicode semantics, no reserves.
"""
import time,math,itertools,re,hashlib,json
from collections import defaultdict,Counter
from fractions import Fraction as F
from dataclasses import replace
import numpy as np
import pretrain_native_shared_normalizer_screen_20261231 as S
import pretrain_native_shared_normalizer_deploy_20261231 as D
from gsm_raw_arithmetic import basefit
LN2=math.log(2);G=np.arange(1,256,dtype=np.float64)/256;LA=np.log1p(-G);LG=np.log(G)
class ExactBase:
 def __init__(self,B,order=4):self.B=B;self.order=order;self.cache={}
 def row(self,x,p,y):
  k=min(self.order,p);h=int.from_bytes(x[p-k:p],'big') if k else 0;q=(k,h,y)
  if q in self.cache:return self.cache[q]
  n,z,c=self.B[0,0];a=F(2*c.get(y,0)+1,2*n+256)
  for j in range(1,k+1):
   R=self.B.get((j,h&((1<<(8*j))-1)))
   if R:
    n,z,c=R;a=(c.get(y,0)+z*a)/(n+z)
  self.cache[q]=a;return a
def logfrac(x):return math.log(x.numerator)-math.log(x.denominator)
class Data:
 def __init__(self,B=None):
  t=time.perf_counter();self.raw,self.toks,self.fields=S.read();self.n=len(self.raw);self.roles=range(1,5)
  self.B=B or basefit(self.raw,4);base=ExactBase(self.B)
  self.ratios={j:[] for j in self.roles};self.formats={};self.gatecache={};self.gatecache_bytes=0
  for d,row in zip(self.raw,self.fields):
   p=len(row[0])+1
   for j in self.roles:
    e=p+len(row[j])+1;assert d[p:e]==row[j]+b';'
    q=F(1)
    for x in range(p,e):q*=base.row(d,x,d[x])
    self.ratios[j].append(1/q);p=e
  self.logs={j:np.array([logfrac(r) for r in self.ratios[j]]) for j in self.roles}
  self.bonus={j:np.logaddexp(LA[None,:],LG[None,:]+self.logs[j][:,None])-LA[None,:] for j in self.roles}
  for j in self.roles:
   C=Counter()
   for a in self.fields:
    y=a[j];m=list(re.finditer(rb'\S+',y))
    if not m:C[(y,b' ',b'')]+=1;continue
    pre=y[:m[0].start()];post=y[m[-1].end():];sep={y[u.end():v.start()] for u,v in zip(m,m[1:])}
    if len(sep)<=1:C[(pre,next(iter(sep),b' '),post)]+=1
   self.formats[j]=tuple(sorted(C,key=lambda x:(-C[x],x)))
  self.prep=dict(rows=self.n,base_cache=len(base.cache),wall_s=time.perf_counter()-t,
    formats={j:[tuple(x.hex() for x in y) for y in z] for j,z in self.formats.items()},bonus_bytes=sum(x.nbytes for x in self.bonus.values()))
 def fitgate(self,j,P):
  am=np.fromiter((y is not None for y in P),dtype=bool,count=self.n)
  hm=np.fromiter((y is not None and y==r[j] for y,r in zip(P,self.fields)),dtype=bool,count=self.n)
  key=j,np.packbits(am).tobytes(),np.packbits(hm).tobytes()
  if key in self.gatecache:return self.gatecache[key]
  n=int(am.sum());h=int(hm.sum())
  if not n:return 1,0.,0,0
  V=n*LA+self.bonus[j][hm].sum(axis=0);g=int(np.argmax(V))+1
  z=g,float(V[g-1]),n,h
  # Cache payload limited by one existing bonus matrix; actual Python
  # object overhead separate, no hard memory claim.
  cost=len(key[1])+len(key[2])
  if self.gatecache_bytes+cost<=self.bonus[j].nbytes:self.gatecache[key]=z;self.gatecache_bytes+=cost
  return z
 def predict(self,p,maps):
  M=[D.DictMap(x) for x in maps]
  return tuple(D.predict(p,a[:p.role],M) for a in self.fields)
 def factors(self,j,P,g):
  a=F(g,256)
  return tuple(F(1) if y is None else 1-a+a*(r if y==self.fields[i][j] else 0) for i,(y,r) in enumerate(zip(P,self.ratios[j])))
 def factors_model(self,model):
  out={}
  for j in self.roles:
   p=model.P.get(j)
   if p is None:out[j]=tuple(F(1) for i in range(self.n));continue
   P=tuple(D.predict(p,row[:j],model.M) for row in self.fields)
   out[j]=self.factors(j,P,p.gate)
  return out
def exactcmp(A,B,bits):
 C=Counter()
 for j,a in A.items():C.update(x/y for x,y in zip(a,B[j]) if x!=y)
 n=math.prod(x.numerator**k for x,k in C.items());d=math.prod(x.denominator**k for x,k in C.items())
 ok=n>(d<<bits) if bits>=0 else (n<<(-bits))>d
 return ok,dict(bits=bits,num_bits=n.bit_length(),den_bits=d.bit_length(),log_net=math.log(n)-math.log(d)-bits*LN2)
def singleton(data,ij):
 i,j=ij;M=defaultdict(Counter)
 for a in data.toks:
  if len(a[i])==1:M[a[i][0]][D.canonical(a[j])]+=1
 return {x:min(c,key=lambda y:(-c[y],y)) for x,c in M.items()}
def tokenmap(data,ij):
 return {x:y for x,y in singleton(data,ij).items() if x!=y}
def wholemap(data,ij,kind=2):
 i,j=ij;M=defaultdict(Counter)
 for a,r in zip(data.toks,data.fields):
  x=D.canonical(a[i]) if kind==2 else b''.join(D.field(t) for t in r[:j])
  M[x][r[j]]+=1
 # raw source copy default; use map only for actual nonidentity modal or
 # tuple path where expected y can differ for same source.
 out={}
 for x,c in M.items():
  y=min(c,key=lambda y:(-c[y],y));out[x]=y
 return out
def sparse_variants(data,ij,M,whole=False):
 # All maps, structural reuse-only and optimistic uncompressed local
 # price proposal. Actual compressed full code decides; no hard prune.
 i,j=ij;I=defaultdict(set);count=Counter()
 for n,row in enumerate(data.toks):
  X=[D.canonical(row[i])] if whole else set(row[i])
  for x in X:
   if x in M:I[x].add(n);count[x]+=1
 repeated={x:y for x,y in M.items() if len({data.toks[n][i] for n in I[x]})>1}
 priced={x:y for x,y in M.items() if sum(data.logs[j][n] for n in I[x])>8*LN2*(len(D.field(x))+len(D.field(y)))}
 out=[];seen=set()
 for name,m in [('all',M),('reused',repeated),('raw_price_proxy',priced)]:
  key=tuple(sorted(m.items()))
  if key and key not in seen:seen.add(key);out.append((name,m))
 return out
def adapter_candidates(data,j,source,kind,mapi,adapter=-1):
 for render in data.formats[j] or ((b'',b' ',b''),):
  p,s,q=render
  if kind==0:
   yield D.Provider(j,source,0);return
  for mode in (0,1,2):
   F=(-1,) if mode<2 else tuple(range(j))
   for f in F:yield D.Provider(j,source,kind,mapi,adapter,f,mode,1,p,s,q)
def local(data,j,maps,p,tag,pack=True):
 P=data.predict(p,maps);g,v,a,h=data.fitgate(j,P);p=replace(p,gate=g)
 w,meta=D.pack(maps,[p]) if pack else (b'',{})
 return dict(tag=tag,role=j,maps=maps,provider=p,pred=P,raw=v,net=v-len(w)*8*LN2,wire=w,meta=meta,active=a,hits=h)
def fit_provider(data,j,maps,providers,tag):
 # The map price is independent of gate/fallback aside from tiny
 # compression changes; evaluate all actual provider wires.
 best=None;basis={}
 for p in providers:
  z=local(data,j,maps,p,tag,False)
  M,P=D.dedup(maps,[z['provider']]);key=tuple(tuple(sorted(x.items())) for x in M)
  if key not in basis:
   a=D.mapliteral(M);c,meta=D.mapforest(M);basis[key]=(a,c,meta)
  a,c,meta=basis[key];w,info=D.pack_precompiled(a,c,meta,M,P)
  z.update(wire=w,meta=info,net=z['raw']-len(w)*8*LN2)
  if best is None or z['net']>best['net']:best=z
 return best
def copy_controls(data,j):
 out=[]
 for i in range(j):
  out.append(local(data,j,[],D.Provider(j,i,0),f'rawcopy{i}'))
  # Actual complete raw field formatting plus token slices, reversal,
  # positions chosen from observed source length; no semantic constants.
  L=max(len(a[i]) for a in data.toks)
  for p,s,q in data.formats[j]:
   for side in (0,1):
    for start in range(L):
     for count in range(L-start+1):
      v=D.Provider(j,i,4,pre=p,sep=s,post=q,side=side,start=start,length=count)
      z=local(data,j,[],v,f'position{i}')
      out.append(z)
 return out
def best_local(Q):
 return max(Q,key=lambda q:q['net']) if Q else None
def describe(z):
 return dict(tag=z['tag'],role=z['role'],raw=z['raw'],net=z['net'],bytes=len(z['wire']),
  provider=z['provider'].__dict__ | {'pre':z['provider'].pre.hex(),'sep':z['provider'].sep.hex(),'post':z['provider'].post.hex()},
  active=z['active'],hits=z['hits'],meta=z['meta'],sha=hashlib.sha256(z['wire']).hexdigest())
def combine(data,models):
 maps=[];P=[]
 for z in models:
  if z is None:continue
  b=len(maps);maps.extend(z['maps']);p=z['provider']
  P.append(replace(p,map=p.map+b if p.map>=0 else -1,adapter=p.adapter+b if p.adapter>=0 else -1))
 w,meta=D.pack(maps,P)
 raw=sum(z['raw'] for z in models if z is not None)
 return dict(maps=maps,providers=P,wire=w,meta=meta,raw=raw,net=raw-len(w)*8*LN2,models=models)
def combine_shared(data,others,maps,providers,tag):
 A=[];P=[]
 for z in others:
  if z is None:continue
  b=len(A);A.extend(z['maps']);p=z['provider']
  P.append(replace(p,map=p.map+b if p.map>=0 else -1,adapter=p.adapter+b if p.adapter>=0 else -1))
 b=len(A);A.extend(maps)
 for p in providers:P.append(replace(p,map=p.map+b if p.map>=0 else -1,adapter=p.adapter+b if p.adapter>=0 else -1))
 w,meta=D.pack(A,P);model=D.Model(w);raw=0.;detail={}
 for j,p in model.P.items():
  Y=tuple(D.predict(p,a[:j],model.M) for a in data.fields)
  g,v,a,h=data.fitgate(j,Y)
  # Gate values already fitted; caller must have used same g.
  assert g==p.gate or a==0
  raw+=v;detail[j]=dict(source=p.source,kind=p.kind,mode=p.mode,map=p.map,adapter=p.adapter,gate=p.gate,raw=v,hits=h,active=a)
 return dict(maps=A,providers=P,wire=w,meta=meta,raw=raw,net=raw-len(w)*8*LN2,tag=tag,detail=detail)
