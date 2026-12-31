"""All acquired modules, one proper raw sequence model.
TO1 instantaneous choices and learned stochastic segments jointly fitted by
exact latent gate EM on actual raw FIT. Shared base is generic WB4; no OPS.
"""
import math,time,json,gzip,base64,hashlib
import numpy as np
from collections import defaultdict,Counter
from native_em import load_docs,split,nested
from gsm_raw_arithmetic import basefit,field
from gsm_arithmetic_deploy import packbase
from mixed_native_lm import probs
from learned_native_fst import Native,AI
from learned_composition import chains,assoc
from learned_composition_int import IntegerComposition
from native_tz_offers import Sources
from stochastic_native import lq
def data():
 D=[(s,d) for s,d in load_docs() if s!=1 and split(d)!=0 and nested(d)!=0]
 with gzip.open('alllearned_tz_train.json.gz','rt') as f:D.extend((3,base64.b64decode(d)) for d in json.load(f))
 return D
def rawprep(d,B,TO):
 p=np.empty(len(d));a=np.zeros(len(d));b=np.zeros(len(d));lx=np.zeros(len(d));ox=np.zeros(len(d));TO.reset();h=k=0
 for i,y in enumerate(d):
  p[i]=probs(B,h,k,y);(x,f),(z,g)=TO.offers();a[i]=f;b[i]=g;lx[i]=(x==y);ox[i]=(z==y)
  TO.observe(y);h=((h<<8)|y)&((1<<32)-1);k=min(4,k+1)
 return p,a,b,lx,ox
def span(d,p,F):
 e=p
 while e<len(d) and d[e] in AI:e+=1
 if e<len(d):e+=1
 return e,d[p:e]
def events(d,F,G,comp=True):
 out=[]
 for j,N in enumerate((F,G)):
  for p,a,b in N.sites(d):
   if p>=len(d):continue
   e,w=span(d,p,N);q=N.atom_prefix(a,b,w)
   out.append((p,e,j,N.gate/256,lq(q)))
 if comp:
  for p,w in chains(F,d):
   if p>=len(d):continue
   e,x=span(d,p,F);C=IntegerComposition(F,assoc(len(w)),w)
   if x[-1:]==bytes([F.marker]) and all(y in AI for y in x[:-1]):q,m=C.likelihood_auto(x[:-1])
   else:q=C.atom_prefix(x)
   out.append((p,e,2,238/256,lq(q)))
 return out
def graph(n,E):
 pts={0,n};M=defaultdict(dict)
 for p,e,j,g,r in E:
  assert e>p
  pts.add(p)
  if math.isfinite(r):pts.add(e)
  if j in M[p]:raise ValueError('same provider duplicate')
  M[p][j]=(e,g,r)
 pt=sorted(pts);idx={p:i for i,p in enumerate(pt)}
 return pt,[{j:(idx.get(e,-1),e,g,r) for j,(e,g,r) in M.get(p,{}).items()} for p in pt[:-1]]
def posterior(P,E,k,order,post=True):
 p,a,b,lx,ox=P;u,v=k[:2];a=a*u/256;b=b*v/256
 q=(1-b)*((1-a)*p+a*lx)+b*ox;L=np.r_[0.,np.cumsum(np.log(q))]
 pt,G=E;N=len(pt);F=[-math.inf]*N;F[0]=0.;T=[]
 for i,S in enumerate(G):
  rem=0.;items=[]
  for j in order:
   if j not in S:continue
   z,e,g,r=S[j];x=g*k[j+2]/256
   if not x:continue
   w=rem+math.log(x)+r-(L[e]-L[pt[i]]) if math.isfinite(r) else -math.inf
   rem+=math.log1p(-x);items.append((j,z,e,w,g))
   if z>=0 and math.isfinite(w):F[z]=float(np.logaddexp(F[z],F[i]+w))
  F[i+1]=float(np.logaddexp(F[i+1],F[i]+rem));T.append((items,rem))
 gain=F[-1];nll=-float(L[-1])-gain
 if not post:return nll,float(L[-1]),gain
 R=[-math.inf]*N;R[-1]=0.;S=[];dx=np.zeros(len(p)+1)
 for i in range(N-2,-1,-1):
  items,rem=T[i];z=rem+R[i+1];m=F[i]-gain;fail=math.exp(m+z)
  for j,ix,e,w,g in reversed(items):
   t=w+R[ix] if ix>=0 else -math.inf;v0=math.exp(m+t);S.append((j,g,v0,fail));fail+=v0;z=float(np.logaddexp(z,t))
   dx[pt[i]]-=v0;dx[e]+=v0
  R[i]=z
 W=1+np.cumsum(dx[:-1]);assert min(W)>-1e-8;W=np.maximum(W,0.)
 # Exact posterior instantaneous TO1 branch choices, weighted by base-segment posterior.
 wz=W*b*ox/q;wx=W*(1-b)*a*lx/q;wb=W*(1-b)*(1-a)*p/q
 ta=P[1]>0;tb=P[2]>0
 X=(P[1][ta],wx[ta],wb[ta]);Y=(P[2][tb],wz[tb],(wx+wb)[tb])
 return nll,float(L[-1]),gain,S,X,Y
def best(g,s,f):
 if not len(g):return 0
 def v(i):
  x=g*i/256
  return float(np.sum(s*np.log(x)+f*np.log1p(-x)))
 lo=1;hi=256
 while lo<hi:
  m=(lo+hi)//2
  if v(m+1)>v(m):lo=m+1
  else:hi=m
 return lo
def fit(rows,active,order):
 k=tuple(256 if i in active else 0 for i in range(5));seen=set();trail=[];t=time.perf_counter()
 while k not in seen:
  seen.add(k);nll=0.;bg=0.;sg=0.;A=[];B=[];S=[]
  for src,P,E in rows:
   n,l,g,z,x,y=posterior(P,E,k,order)
   nll+=n;bg-=l;sg+=g;A.append(x);B.append(y);S.extend(z)
  trail.append(dict(k=k,nll=nll,bg_nll=bg,segment_gain=sg,sec=time.perf_counter()-t))
  new=list(k)
  for i,T in enumerate((A,B)):
   if i in active:new[i]=best(*[np.concatenate([z[j] for z in T]) for j in range(3)])
  Z=np.array(S).reshape(-1,4)
  for j in order:
   T=Z[Z[:,0]==j]
   if j+2 in active:new[j+2]=best(*T[:,1:].T)
  if tuple(new)==k:break
  k=tuple(new)
 return min(trail,key=lambda z:z['nll']),trail
def wire(base,tw,fw,gw,k,order):
 W=b'MNL6'+bytes([len(order)])+bytes([sum((1<<i) for i,x in enumerate(k) if x)])
 W+=bytes([x-1 for x in k if x])+bytes(order)+field(base)
 if k[0] or k[1]:W+=field(tw)
 if k[2] or k[4]:W+=field(fw)
 if k[3]:W+=field(gw)
 # Shared F1 table for composition; learned binary tree association left, fixed source local gate238.
 if k[4]:W+=bytes([0,238])
 return W
def go():
 t=time.perf_counter();D=data();B=basefit([d for s,d in D],4);base=packbase(B,4)
 fw=open('learned_native_fst.bin','rb').read();gw=open('learned_native_fst2.bin','rb').read();tw=open('learned_native_tz.bin','rb').read();F=Native.load(fw);G=Native.load(gw);TO=Sources(tw)
 print('source',[(s,sum(a==s for a,d in D),sum(len(d) for a,d in D if a==s)) for s in sorted(set(a for a,d in D))],len(base),flush=True)
 rows=[];N=Counter();C=Counter()
 for i,(s,d) in enumerate(D):
  P=rawprep(d,B,TO);E=events(d,F,G)
  for p,e,j,g,r in E:N[(s,j)]+=1
  for z,v in __import__('itertools').groupby(sorted(E,key=lambda x:x[0]),key=lambda x:x[0]):C[tuple(sorted(x[2] for x in v))]+=1
  rows.append((s,P,graph(len(d),E)))
  if i%1000==999:print('prep',i+1,time.perf_counter()-t,flush=True)
 print('prep complete',dict(N),dict(C),time.perf_counter()-t,flush=True)
 import itertools
 # Structural source groups: none, TO1 lexical+object, independently acquired native operations,
 # and all. If actual event collisions, compare all active priority orderings; otherwise identical.
 arms=[]
 for name,active in [('off',()),('object',(0,1)),('native',(2,3,4)),('all',(0,1,2,3,4))]:
  J=tuple(i-2 for i in active if i>=2)
  collide=any(len(set(x)&set(J))>1 for x in C)
  orders=list(itertools.permutations(J)) if collide else [J]
  for order in orders:
   r,trail=fit(rows,active,order);k=r['k'];W=wire(base,tw,fw,gw,k,order);name2=name+'_'+''.join(map(str,order));open('ALLLEARNED_'+name2+'.bin','wb').write(W)
   out=dict(arm=name2,**r,wire=len(W),sha=hashlib.sha256(W).hexdigest(),priced=r['nll']+len(W)*8*math.log(2),trail=trail);arms.append(out);print(out,flush=True)
 out=dict(arms=arms,winner=min(arms,key=lambda z:z['priced']),events={str(k):v for k,v in N.items()},collisions={str(k):v for k,v in C.items()},seconds=time.perf_counter()-t,scope='FIT only mixed data; previously acquired source modules frozen, joint finite gate EM, no supplied arithmetic')
 open('alllearned_native_result.json','w').write(json.dumps(out,indent=2));print('RESULT',out['winner'],flush=True)
if __name__=='__main__':go()
