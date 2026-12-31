"""CLS1: learned ordered lexical-map automaton, raw-only causal head.
No external relation vocabulary, symbolic side fields or generator.
All model parameters and source roles serialized in full CP.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from bisect import bisect_left,bisect_right
from math import log2
from time import perf_counter
from pathlib import Path
import json,hashlib,resource,sys
import numpy as np
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from clutrr_phase68_schema import Schema
from raw_semantic_launch_world import wire as ns_wire

def contexts(raw):
 start=0;lines=[]
 for i,c in enumerate(raw):
  if c!=10:continue
  s=raw[start:i];start=i+1
  if not s:lines=[];continue
  lines.append(s)
  if len(lines)==2:yield i+1,lines[0],lines[1]

def path_features(path):
 a=[]
 for d,Z in path:
  assert d in(0,1)and len(Z)==3
  a.append(b'S'+bytes([d]))
  for h,V in enumerate(Z):
   a.append(b'F'+bytes([d,h]))
   a.extend(b'W'+bytes([d,h])+w for w in V)
  a.append(b'E'+bytes([d]))
 return tuple(a)

def vecwire(a):
 z=[(i,int(n))for i,n in enumerate(a)if n]
 return put(len(z))+b''.join(put(i)+put(n)for i,n in z)
def vecread(w,p,C):
 n,p=get(w,p);a=[0]*C;last=-1
 for _ in range(n):
  i,p=get(w,p);v,p=get(w,p)
  if not last<i<C or v<=0:raise ValueError('sparse row')
  last=i;a[i]=v
 return tuple(a),p
def mapwire(a):
 K=len(a)
 if any(not 0<=x<K for x in a):raise ValueError('state map')
 z=[(i,v)for i,v in enumerate(a)if i!=v]
 W=[b'\x00'+put(len(z))+b''.join(put(i)+put(v)for i,v in z),b'\x01'+b''.join(put(v)for v in a)]
 if len(set(a))==1:W.append(b'\x02'+put(a[0]))
 return min(W,key=lambda r:(len(r),r))
def mapread(w,K):
 k=w[0];p=1
 if k==0:
  a=list(range(K));n,p=get(w,p);last=-1
  for _ in range(n):
   i,p=get(w,p);v,p=get(w,p)
   if not last<i<K or not 0<=v<K or i==v:raise ValueError('map')
   last=i;a[i]=v
 elif k==1:
  a=[]
  for _ in range(K):v,p=get(w,p);a.append(v)
 elif k==2:v,p=get(w,p);a=[v]*K
 else:raise ValueError('map form')
 a=tuple(a)
 if p!=len(w)or mapwire(a)!=w:raise ValueError('canonical map')
 return a
def lexwire(M):
 # Inline and shared exact map dictionary, actual shortest canonical code.
 A=tuple(sorted((f,mapwire(v))for f,v in M.items()))
 x=b'\x00'+put(len(A))+b''.join(field(f)+field(v)for f,v in A)
 D=tuple(sorted({v for f,v in A}));I={v:i for i,v in enumerate(D)}
 y=b'\x01'+put(len(D))+b''.join(field(v)for v in D)+put(len(A))+b''.join(field(f)+put(I[v])for f,v in A)
 return min((x,y),key=lambda z:(len(z),z))
def lexread(w,K):
 k=w[0];p=1;D=[]
 if k==1:
  n,p=get(w,p)
  for _ in range(n):z,p=readfield(w,p);D.append(mapread(z,K))
 elif k!=0:raise ValueError('lexicon form')
 n,p=get(w,p);M={}
 for _ in range(n):
  f,p=readfield(w,p)
  if not f or f in M:raise ValueError('feature key')
  if k:
   j,p=get(w,p);m=D[j]
  else:z,p=readfield(w,p);m=mapread(z,K)
  if m==tuple(range(K)):raise ValueError('inactive identity absent')
  M[f]=m
 if p!=len(w)or lexwire(M)!=w:raise ValueError('canonical lexicon')
 return M

def law_prior(a):
 D=2*sum(a)+len(a);return tuple(F(2*c+1,D)for c in a)
def row_law(B,n):
 t=1+sum(n);return tuple((b+c)/t for b,c in zip(B,n))

@dataclass
class Head:
 base:bytes
 schema:Schema
 A:tuple
 prior:tuple
 K:int
 maps:dict
 rows:tuple
 gate:tuple=(1,1)
 def wire(self):
  C=len(self.A)
  assert self.K>=1 and len(self.rows)==self.K and len(self.prior)==C and self.A==tuple(sorted(set(self.A)))and all(self.A)and all(not b.startswith(a)for a,b in zip(self.A,self.A[1:]))and all(len(v)==self.K and v!=tuple(range(self.K))for v in self.maps.values())and all(len(r)==C and min(r)>=0 for r in self.rows)and self.gate[0]>0 and self.gate[1]>0
  return b'CLS1'+field(self.base)+field(self.schema.wire())+put(C)+b''.join(field(a)for a in self.A)+vecwire(self.prior)+put(self.K)+field(lexwire(self.maps))+b''.join(vecwire(a)for a in self.rows)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,w):
  if w[:4]!=b'CLS1':raise ValueError('CLS1')
  v,p=readfield(w,4);s,p=readfield(w,p);C,p=get(w,p);A=[]
  for _ in range(C):a,p=readfield(w,p);A.append(a)
  B,p=vecread(w,p,C);K,p=get(w,p);z,p=readfield(w,p);M=lexread(z,K);R=[]
  for _ in range(K):r,p=vecread(w,p,C);R.append(r)
  a,p=get(w,p);b,p=get(w,p);X=cls(v,Schema.read(s),tuple(A),B,K,M,tuple(R),(a,b))
  if p!=len(w)or X.wire()!=w:raise ValueError('canonical CLS1')
  return X
 def readout(self):
  B=law_prior(self.prior);return B,tuple(row_law(B,r)for r in self.rows)
 def predict_paths(self,paths):
  B,R=self.readout()
  if not paths:return B
  a=Counter()
  for path in paths:
   s=0
   for f in path_features(path):
    if f in self.maps:s=self.maps[f][s]
   a[s]+=1
  return tuple(sum(R[s][j]*v for s,v in a.items())/sum(a.values())for j in range(len(B)))
 def laws(self,ctx):
  return [self.predict_paths(self.schema.parse(w,q)[0])for w,q in ctx]

def prepare_contexts(Z,schema):
 return tuple(schema.parse(w,q)[0]for i,w,q in Z)
def table(raw,Z,M,V=None):
 if V is None:V=prepare_contexts(Z,M.schema)
 if len(V)!=len(Z):raise ValueError('complete causal context bank')
 Q=[M.predict_paths(paths)for paths in V];R=[]
 for (i,w,q),v in zip(Z,Q):
  T=Counter()
  for a,p in zip(M.A,v):
   k=min(len(a),len(raw)-i)
   if k and p and raw[i:i+k]==a[:k]:T[(k,int(k<len(a)))]+=p
  if i<len(raw):R.append((i,T))
 return ns_wire(R),sum(bool(t)for i,t in R)

class Data:
 def __init__(self,raw,S,A,end):
  self.Y=[];self.D=[];self.F=[];self.X=[];self.occ=defaultdict(dict);self.prep={}
  t=perf_counter();Fmap={};Pmap={};paths=0;maxlen=0;depth=Counter();self.covered=0;C=len(A)
  Z=list(contexts(raw))
  for i,w,q in Z:
   if perf_counter()>=end:raise TimeoutError('full causal descriptor preparation')
   y=[j for j,a in enumerate(A)if raw.startswith(a,i)]
   if len(y)!=1:raise ValueError('complete FIT raw word bank')
   self.Y.append(y[0]);V,k=S.parse(w,q);a=Counter()
   if V:
    self.covered+=1;depth[k]+=1
    for path in V:
     z=[]
     for f in path_features(path):
      if f not in Fmap:Fmap[f]=len(self.F);self.F.append(f)
      z.append(Fmap[f])
     z=tuple(z);maxlen=max(maxlen,len(z));paths+=1
     if z not in Pmap:
      p=Pmap[z]=len(self.X);self.X.append(z)
      for j,f in enumerate(z):self.occ[f].setdefault(p,[]).append(j)
     a[Pmap[z]]+=1
   self.D.append(tuple(sorted(a.items())))
  self.W=np.zeros((len(self.X),C),np.float64)
  for a,y in zip(self.D,self.Y):
   n=sum(v for p,v in a)
   for p,v in a:self.W[p,y]+=v/n
  prior=Counter(self.Y);self.prior=tuple(prior[j]for j in range(C));self.B=np.asarray([float(x)for x in law_prior(self.prior)])
  self.N=len(self.Y);self.C=C;self.features_order=tuple(sorted(range(len(self.F)),key=lambda f:(-sum(len(z)for z in self.occ[f].values()),self.F[f])))
  self.prep=dict(records=self.N,covered=self.covered,depth=dict(depth),path_occurrences=paths,unique_paths=len(self.X),lexical_features=len(self.F),path_feature_events=sum(map(len,self.X)),max_path_features=maxlen,named_weights_bytes=self.W.nbytes,seconds=perf_counter()-t)
 def traces(self,K,M):
  O=tuple(range(K));T=[];Y=[]
  for seq in self.X:
   p=[0]
   for f in seq:p.append(M.get(f,O)[p[-1]])
   T.append(tuple(p));Y.append(p[-1])
  return T,np.asarray(Y,np.int64)
 def counts(self,K,Y):
  V=np.zeros((K,self.C),np.float64);np.add.at(V,Y,self.W);return V
 def proposal_loss(self,V):
  # Jensen weighted path counts; used ONLY as ranking.
  return float(-np.sum(V*np.log2((V+self.B)/(1+V.sum(1,keepdims=True)))))
 def fit_rows(self,V):
  R=[]
  for z in V:
   scale=1;best=None
   # Actual finite downward dyadic quantization, zero correction included.
   while True:
    n=tuple(max(0,int(round(x/scale)))for x in z);p=(self.B+np.asarray(n))/(1+sum(n));score=float(-np.sum(z*np.log2(p)))+8*len(vecwire(n))
    u=(score,len(vecwire(n)),vecwire(n),n)
    if best is None or u<best:best=u
    if not any(n):break
    scale*=2
   R.append(best[-1])
  return tuple(R)
 def exact(self,H,Y):
  B,R=H.readout();F0=Counter();correct=0;Qcache={}
  for a,y in zip(self.D,self.Y):
   if not a:q=B
   else:
    c=Counter()
    for p,v in a:c[int(Y[p])]+=v
    key=tuple(sorted(c.items()))
    q=Qcache.get(key)
    if q is None:
     d=sum(c.values());q=tuple(sum(R[s][j]*v for s,v in c.items())/d for j in range(self.C));Qcache[key]=q
   F0[q[y]]+=1;correct+=max(range(self.C),key=lambda j:(q[j],-j))==y
  n=d=1
  for p,t in F0.items():n*=pow(p.numerator,t);d*=pow(p.denominator,t)
  size=len(H.wire());return (n,d<<8*size),dict(conditional_nll_bits=log2(d)-log2(n),conditional_paid_bits=log2(d)-log2(n)+8*size,correct=correct,bytes=size,distinct_target_factors=len(F0),mixture_rows=len(Qcache),exact_factor_bits=(n.bit_length(),d.bit_length()))

def better(a,b):return a[0]*b[1]>b[0]*a[1]
def make(base,S,A,D,K,M,Y):
 V=D.counts(K,Y);R=D.fit_rows(V)
 return Head(base,S,A,D.prior,K,{D.F[f]:v for f,v in M.items()},R)

def clone(K,M,f,i):
 O=tuple(range(K));s=M.get(f,O)[i];Q={}
 for j,m in M.items():
  z=m[s];Q[j]=m+(K if z==s else z,)
 r=list(Q.get(f,tuple(range(K+1))));r[i]=K;Q[f]=tuple(r)
 return Q,s

def edit(K,M,f,i,j):
 Q=dict(M);O=tuple(range(K));r=list(M.get(f,O));r[i]=j;r=tuple(r)
 if r==O:Q.pop(f,None)
 else:Q[f]=r
 return Q

def clone_offers(D,K,M,T,Y,V,b0,end):
 B=defaultdict(list);O=tuple(range(K));checks=0
 for p,seq in enumerate(D.X):
  if perf_counter()>=end:return [],dict(complete=False,offers=0,checks=checks)
  v=T[p];s=v[-1];L=len(seq)-1
  # Include the entering transition of the final run, then all fixed
  # projected states. Every later lift staying in s preserves clone.
  while L>=0 and v[L]==s:L-=1
  L=max(0,L)
  if not seq:continue
  for f,i in set((seq[j],v[j])for j in range(L,len(seq))):B[f,i].append(p)
 out=[];size=np.bincount(Y,minlength=K)
 for (f,i),P in B.items():
  if perf_counter()>=end:return out,dict(complete=False,offers=len(out),checks=checks)
  s=M.get(f,O)[i];p=np.asarray(P,np.int64);z=D.W[p].sum(0)
  if not P or len(P)==size[s]:continue
  U=np.vstack((V,z));U[s]-=z;U=np.maximum(U,0)
  loss=D.proposal_loss(U);checks+=1
  # approximate ranking fee only, actual packed code and exact score later
  fee=(len(D.F[f])+2 if f not in M else 0)+2+2*int(np.count_nonzero(z))
  out.append((b0-loss-8*fee,0,f,i,K))
 return out,dict(complete=True,offers=len(out),checks=checks)

def edit_offers(D,K,M,T,Y,V,b0,end):
 if K<=1:return [],dict(complete=True,features=0,offers=0,checks=0)
 O=tuple(range(K));out=[];checks=0;done=0
 active=[tuple(j for j,f in enumerate(seq)if f in M)for seq in D.X]
 for f in D.features_order:
  if perf_counter()>=end:return out,dict(complete=False,features=done,offers=len(out),checks=checks)
  old=M.get(f,O);rows=[];src=defaultdict(list)
  for p,L in D.occ[f].items():
   seq=D.X[p];v=T[p];A=active[p];segments=[]
   for l,r in zip(L,L[1:]+[len(seq)]):
    z=O
    for k in A[bisect_right(A,l):bisect_left(A,r)]:
     m=M[seq[k]];z=tuple(m[j]for j in z)
    segments.append(z)
   rec=(p,v[L[0]],tuple(segments))
   for i in set(v[l]for l in L):src[i].append(rec)
  for i,R in src.items():
   for j in range(K):
    if j==old[i]:continue
    m=list(old);m[i]=j
    P=[];Q=[]
    for p,z,S in R:
     for a in S:z=a[m[z]]
     if z!=Y[p]:P.append(p);Q.append(z)
    if not P:continue
    p=np.asarray(P,np.int64);q=np.asarray(Q,np.int64);U=V.copy()
    np.add.at(U,Y[p],-D.W[p]);np.add.at(U,q,D.W[p]);U=np.maximum(U,0)
    loss=D.proposal_loss(U);checks+=1
    fee=len(D.F[f])+2 if f not in M else 0
    out.append((b0-loss-8*fee,1,f,i,j))
   if perf_counter()>=end:return out,dict(complete=False,features=done,offers=len(out),checks=checks)
  done+=1
 return out,dict(complete=True,features=done,offers=len(out),checks=checks)

def fit(raw,S,A,base,seconds,start=None):
 t=perf_counter()if start is None else start;end=t+seconds;D=Data(raw,S,A,end);K=1;M={};T,Y=D.traces(K,M)
 # Baseline prior and actual H1 subset readout. Only proper exact paid
 # acceptance; models are offered conditional, not whole raw accepted.
 B=Head(base,S,A,D.prior,1,{},((0,)*D.C,));score,stats=D.exact(B,Y)
 stages=[(B,score,stats)];history=[];replay0=perf_counter()
 H=make(base,S,A,D,K,M,Y);assert Head.read(H.wire()).wire()==H.wire()
 x,st=D.exact(H,Y)
 if better(x,score):B,score,stats=H,x,st;stages.append((B,score,stats))
 replay=perf_counter()-replay0
 while perf_counter()+replay<end:
  V=D.counts(K,Y);b0=D.proposal_loss(V);z=perf_counter()
  # Reserve measured preceding replay cost (empirical, not hard deadline).
  C,cm=clone_offers(D,K,M,T,Y,V,b0,end-2*replay);clone_seconds=perf_counter()-z
  # Give complete clone proposal a chance before a potentially long fixed
  # edit sweep. Both offered in every round, but time may leave edits partial.
  z=perf_counter();E,em=edit_offers(D,K,M,T,Y,V,b0,end-2*replay);edit_seconds=perf_counter()-z
  A0=sorted(C+E,key=lambda a:(-a[0],a[1],D.F[a[2]],a[3],a[4]));attempts=0;accepted=False
  r=dict(K=K,active_features=len(M),clone=cm,edit=em,clone_seconds=clone_seconds,edit_seconds=edit_seconds,heuristic_positive=sum(a[0]>0 for a in A0))
  for g,mode,f,i,j in A0:
   if g<=0 or perf_counter()+replay>=end:break
   v=perf_counter();attempts+=1
   if mode==0:Q,s=clone(K,M,f,i);K1=K+1
   else:Q=edit(K,M,f,i,j);K1=K
   T1,Y1=D.traces(K1,Q)
   if mode==0:
    # Exact all-use clone proof replay, independently check direct final
    # split against the old final constant-state run formula.
    s0=M.get(f,tuple(range(K)))[i]
    for p,seq in enumerate(D.X):
     x=T[p];hit=False;u=x[-1]
     if u==s0:
      L=len(seq)-1
      while L>=0 and x[L]==u:L-=1
      L=max(0,L);hit=any(seq[k]==f and x[k]==i for k in range(L,len(seq)))
     assert Y1[p]==(K if hit else Y[p])
   H=make(base,S,A,D,K1,Q,Y1);assert Head.read(H.wire()).wire()==H.wire()
   a,st=D.exact(H,Y1);replay=max(replay,perf_counter()-v)
   if better(a,score):
    B,score,stats=H,a,st;K,M,T,Y=K1,Q,T1,Y1
    stages.append((B,score,stats));accepted=True
    r.update(accepted=True,kind='clone'if mode==0 else'edit',estimate=g,new_K=K,new_features=len(M),new_stats=st);break
  r.update(attempts=attempts,seconds=perf_counter()-z+clone_seconds,accepted=accepted);history.append(r)
  if not accepted:break
 # Keep all strict nondominated conditional pay snapshots; exact raw
 # scorer still determines admission and gate fee. Do not export raw.
 keep=[]
 for i,(H,s,st)in enumerate(stages):
  size=st['bytes'];n=s[0];d=s[1]>>(8*size)
  dominated=False
  for j,(U,a,b)in enumerate(stages):
   if j==i or b['bytes']>size:continue
   z=a[1]>>(8*b['bytes'])
   if a[0]*d>=n*z and (b['bytes']<size or a[0]*d>n*z or j<i):dominated=True;break
  if not dominated:keep.append(dict(index=i,head_hex=H.wire().hex(),sha256=hashlib.sha256(H.wire()).hexdigest(),K=H.K,features=len(H.maps),**st))
 return dict(scope='FIT source only; exact paid conditional accepted, whole raw unscored',prep=D.prep,history=history,stages=len(stages),nondominated=keep,seconds=perf_counter()-t,nominal_seconds=seconds,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def main():
 if len(sys.argv)!=4:raise ValueError('expected frozen raw/schema/base SHA256 arguments')
 t=perf_counter();raw=Path('clutrr_phase68_fit.raw').read_bytes();sw=Path('clutrr_phase68_schema.bin').read_bytes();base=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes()
 dig=tuple(hashlib.sha256(w).hexdigest()for w in (raw,sw,base))
 if len(raw)!=435204 or len(base)!=17 or dig!=tuple(sys.argv[1:]):raise ValueError('immutable authorized FIT/schema/base mismatch')
 S=Schema.read(sw)
 A=tuple(sorted({z.split(b'\n')[-1]+b'\n\n'for z in raw.split(b'\n\n')if z}))
 R=fit(raw,S,A,base,83.846,t);R.update(raw_sha256=hashlib.sha256(raw).hexdigest(),schema_sha256=hashlib.sha256(S.wire()).hexdigest(),base_sha256=hashlib.sha256(base).hexdigest(),bank_classes=len(A))
 print(json.dumps(R,separators=(',',':')),flush=True)
if __name__=='__main__':main()

