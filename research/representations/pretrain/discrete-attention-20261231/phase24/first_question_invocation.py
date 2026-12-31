"""First authored raw native expression, question prefix only; conditional protocol."""
import math,time,json,hashlib,re
import numpy as np
from collections import Counter,defaultdict
from prose_shape import read3
from prose_shape_lexical import words,train,evaluate,ev,probs,modelwire
from invocation_train import Native,LEX,parse,masks,fit,ptrlog,uv,field
from invocation_pointer import rec,fwd
from invocation_pipeline import predict,eligible
from invocation_eval import gain
from invocation_shape2 import copy

def data():
 D,_=read3()
 def part(d):return int.from_bytes(hashlib.sha256(b'first-question-native-v1'+d).digest(),'big')%5
 return [d for d in D if part(d)!=0],[d for d in D if part(d)==0]
def row(d,F):
 q,_,a=d.partition(b'\n');p=a.find(b'<<');h=tuple(m.group() for m in LEX.finditer(q));w=g=None;raw=b'';res=None
 if p>=0:
  p+=2;e,w,g=parse(a,p,F.bound);raw=a[p:e] if e is not None else a[p:]
  if e is not None:
   r=a.find(bytes([F.marker]),e)
   if r>=0:res=a[e:r+1]
 return q,h,w,g,raw,res
class Raw:
 def __init__(self,R):
  self.C=defaultdict(Counter)
  for _,h,w,g,x,res in R:
   j=256
   for c in tuple(x)+(256,):self.C[j][c]+=1;j=c
 def log(self,x):
  z=0.;j=256
  for c in tuple(x)+(256,):
   a=self.C[j];z+=math.log((a[c]+.5)/(sum(a.values())+257*.5));j=c
  return z
 def wire(self):
  return b'QBG1'+uv(len(self.C))+b''.join(uv(k)+uv(len(c))+b''.join(uv(x)+uv(n)for x,n in sorted(c.items()))for k,c in sorted(self.C.items()))
def setup(R,B,F,S,k):
 si={g:i for i,g in enumerate(S)};M=[];E=[];base=0
 for q,h,w,g,raw,res in R:
  b=B.log(raw);base-=b;t=-1;l=0.;cs=()
  if h and w and g in si:
   l=ptrlog(h,w,k)-b
   if math.isfinite(l):t=si[g];cs=(t,)
  i=len(M);M.append((words(q,F.marker),[],cs,l,t));E.append([(0,1,i)])
 return E,M,base

def choose(h,sh,prob,k,F,G,cap=False):
 if not h:return None
 H=h[::-1];N=len(H);r=rec(N,k[0]);T=np.stack([fwd(np.eye(N)[i],r,k[1],k[2])for i in range(N)])
 # Explicit Viterbi path, not marginal-string mode.
 with np.errstate(divide='ignore'):v=np.log(r);T=np.log(T)
 paths={1:(float(v.max()),[int(v.argmax())])};back=[]
 for j in range(2,max(map(len,sh))+2):
  x=v[:,None]+T;z=np.argmax(x,axis=0);v=x[z,np.arange(N)];back.append(z);i=int(v.argmax());a=[i]
  for z in back[::-1]:i=int(z[i]);a.append(i)
  paths[j]=(float(v.max()),a[::-1])
 ans=None
 for i,g in enumerate(sh):
  if cap and not eligible(g,F,G):continue
  x,a=paths[len(g)+1];x+=math.log(prob[i]);s=b''.join(H[j]+d for j,d in zip(a,g+(F.bound,)))
  if ans is None or x>ans[0]:ans=(x,s)
 return ans[1]if ans else None

def go():
 t=time.perf_counter();F=Native.load(open('learned_native_fst.bin','rb').read());G=Native.load(open('learned_native_fst2.bin','rb').read());D,V=data();R=[row(d,F)for d in D];S=sorted({g for q,h,w,g,x,r in R if g is not None});si={g:i for i,g in enumerate(S)};C0=Counter(si[g]for q,h,w,g,x,r in R if g in si);C=np.array([C0[i]+.5 for i in range(len(S))]);B=Raw(R);bw=B.wire();qfit=[masks(h,w)for q,h,w,g,x,r in R if h and w and all(x in h for x in w)];print('FIT',len(R),'raw shapes',len(S),'pointer_compatible',len(qfit),'base wire',len(bw),flush=True)
 k0,trace=fit(qfit,True);k=tuple(k0['k']);E,M,bl=setup(R,B,F,S,k);g,v,W,n=evaluate(E,M,S,C,[],0);arms=[dict(name='root',gate=g,gain=v,wire=len(W)+3,net=n-24*math.log(2),features=[])];open('question_root.bin','wb').write(W+bytes([k[0]-1,k[1],k[2]]));rr,trail,(g,v,W,n)=train(E,M,S,C);arms.append(dict(name='lexical',gate=g,gain=v,wire=len(W)+3,net=n-24*math.log(2),features=[([x.hex()for x in f],c,z)for f,c,z in rr]));open('question_lexical.bin','wb').write(W+bytes([k[0]-1,k[1],k[2]]));open('question_raw_base.bin','wb').write(bw)
 freeze=dict(arms=arms,fit_docs=len(R),fit_base_nll=bl,base_wire=len(bw),pointer=k,pointer_trace=trace,lexical_trace=trail,seconds=time.perf_counter()-t);open('question_first_freeze.json','w').write(json.dumps(freeze,indent=2));print('FROZEN',arms,flush=True)
 # New nested whole-doc split, no target answer bytes passed to model predictor.
 R=[row(d,F)for d in V];E,M,bl=setup(R,B,F,S,k);such=[[],rr]
 for j,a in enumerate(arms):
  v=sum(gain(d,a['gate'])for d in ev(E,M,C,such[j],bool(j)));K=Counter();K['all_docs']=len(R)
  for q,h,w,g,x,r in R:
   ok=g is not None;sup=ok and eligible(g,F,G);K['first_parsed']+=ok;K['target_supported']+=sup;K['question_pointer_compatible']+=ok and bool(h) and all(y in h for y in w)
   p=probs(C,words(q,F.marker),such[j]);y=choose(h,S,p,k,F,G);z=choose(h,S,p,k,F,G,True);K['viterbi_expr']+=y is not None and y==x;K['capable_expr']+=sup and z==x;K['capable_joint']+=sup and z==x and predict(z,F,G)==r
  a.update(conditional_gain=v,conditional_nll=bl-v,conditional_net=v-a['wire']*8*math.log(2),counts=dict(K))
 out=dict(freeze=freeze,conditional_docs=len(R),conditional_base_nll=bl,seconds=time.perf_counter()-t,scope='first raw annotation from question-only fixed source boundary; not full generation, no gold prior trace; all documents including missing target')
 open('question_first_result.json','w').write(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':go()
