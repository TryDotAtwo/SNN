"""Raw sparse learned stack, plus identically coded one-register controls.
Roles are learned from observed bytes; no reserved alphabet symbols. Inputs trusted project checkpoints.
"""
from collections import Counter
from itertools import chain
import numpy as np,math,struct,time
BOS=256
class Native:
 def __init__(self,pairs,mode,rate):
  self.U=dict(pairs);self.V=frozenset(self.U.values());self.mode=mode;self.a=rate;self.st=[];self.depth=0
 def top(self):return self.st[-1] if self.st else -1
 def update(self,b):
  if b in self.U:
   z=self.U[b]
   if self.mode=='stack':self.st.append(z)
   else:self.st[:]=[z]
  elif b in self.V and self.st and self.mode!='sticky':self.st.pop()
  self.depth=max(self.depth,len(self.st))
 def vec(self,p):
  if self.a==0:return p
  C=list(self.U)+list(self.V);s=list(self.U);z=self.top()
  if z>=0:s.append(z)
  q=p.copy();q[C]*=(1-self.a);q[s]+=self.a*(p[C].sum()/p[s].sum())*p[s];return q
def pack(pairs,mode,tick):
 if not pairs or not tick:return b''
 if not 1<=tick<=255 or len(pairs)>128:raise ValueError('rate or alphabet')
 return b'PSH1'+bytes([('stack','clear','sticky').index(mode),tick,len(pairs)])+bytes(chain.from_iterable(pairs))
def unpack(b):
 if not b:return Native([],'stack',0.)
 if len(b)<7 or b[:4]!=b'PSH1' or b[4]>2 or not b[5] or not b[6] or len(b)!=7+2*b[6] or len(set(b[7:]))!=2*b[6]:raise ValueError('invalid source')
 return Native(list(zip(b[7::2],b[8::2])),('stack','clear','sticky')[b[4]],b[5]/256)
def logcode(a,b):return math.lgamma(a+1)+math.lgamma(b+1)-math.lgamma(a+b+2)
def evidence(seq,reverse):
 # Consecutive documents have independent empty counters. Bernoulli codes are common.
 counts=[[0,0],[0,0]];last=-1;dep=0
 for doc,sign in (reversed(seq) if reverse else seq):
  if doc!=last:dep=0;last=doc
  b=(not sign) if reverse else sign
  counts[bool(dep)][b]+=1
  dep=(dep+1) if b else max(0,dep-1)
 (f0,s0),(f1,s1)=counts
 if s0*(s1+f1)<=s1*(s0+f0):return 0.
 return logcode(f0,s0)+logcode(f1,s1)-logcode(f0+f1,s0+s1)
def propose(docs):
 bins={};tot=0
 for i,d in enumerate(docs):
  for b in d:bins.setdefault(b,[]).append((tot,i));tot+=1
 A=sorted(bins);r=[]
 for i,u in enumerate(A):
  for v in A[i+1:]:
   seq=sorted([(t,k,True) for t,k in bins[u]]+[(t,k,False) for t,k in bins[v]])
   ss=[(k,b) for t,k,b in seq];neg=[(k,not b) for k,b in ss]
   r.extend([(evidence(s,False)+evidence(s,True),a,b) for s,a,b in [(ss,u,v),(neg,v,u)]])
 used=set();families=[]
 for g,a,b in sorted(r,reverse=True):
  if g<=0:break
  if a not in used and b not in used:used.update((a,b));families.append((a,b))
 return families
class RawBase:
 def __init__(self,bg,K,suffix=b''):
  from pretrain_raw_parametric_retrieval_deploy import Decoder
  self.bg=bg;self.K=K;self.h=[BOS]*K;self.C=Decoder(suffix);self.memo={}
 def ordinary(self):
  h=tuple(self.h)
  if h in self.memo:return self.memo[h]
  n,k,c=self.bg[()];v=np.full(256,.5);v[list(c)]+=list(c.values());v/=n+128
  for j in range(1,self.K+1):
   if q:=self.bg.get(h[-j:]):
    n,k,c=q;v=v*k;v[list(c)]+=list(c.values());v/=n+k
  self.memo[h]=v;return v
 def vec(self,p):
  c=self.C;q=math.exp(c.lb)*p
  for s,log in c.live.items():q[s[c.width]]+=math.exp(log)
  return q
 def observe(self,b,p):
  self.C.observe(b,math.log(p[b]));self.h=(self.h+[b])[-self.K:]
def profile(ds,bg,K,suffix):
 N=sum(map(len,ds));mat=np.empty((N,256));raw=b''.join(ds);R=np.frombuffer(raw,dtype=np.uint8);pos=0;memo={};keys=[]
 for d in ds:
  B=RawBase(bg,K,suffix);B.memo=memo
  for x in d:
   p=B.ordinary();mat[pos]=B.vec(p);B.observe(x,p);pos+=1
  keys.append(pos)
 return R,mat,keys
def feature(docs,pair,mode,R,P):
 C=list(chain.from_iterable(pair));U=[p for p,q in pair];isactive=np.isin(R,C)
 idx=np.flatnonzero(isactive);state=Native(pair,mode,0.);tops=[];upto=0;peak=0
 for d in docs:
  state.st=[];e=upto+len(d)
  for p in idx[np.searchsorted(idx,upto):np.searchsorted(idx,e)]:
   tops.append(state.top());state.update(int(R[p]))
  upto=e
 top=np.asarray(tops,dtype=int);Y=R[idx];ok=np.isin(Y,U)|(Y==top)
 PC=P[np.ix_(idx,C)].sum(1);PS=P[np.ix_(idx,U)].sum(1);ii=np.flatnonzero(top>=0);PS[ii]+=P[idx[ii],top[ii]]
 out=np.where(ok,PC/PS-1,-1.);return out,state.depth
def optimal(v):
 if not len(v) or v.sum()<=0:return 0,0.
 l=0;r=255
 while l<r:
  j=(l+r)//2;d=np.log1p((v/256)/(1+j*v/256)).sum()
  if d>0:l=j+1
  else:r=j
 return l,float(np.log1p((l/256)*v).sum())
def fit(ds,bg,K,suffix):
 t=time.perf_counter();qs=propose(ds);ta=time.perf_counter()-t;R,P,_=profile(ds,bg,K,suffix);tp=time.perf_counter()-t-ta
 W={};audit={}
 for mode in ('stack','clear','sticky'):
  win=(0.,b'',0.);tr=[]
  for n in range(1,len(qs)+1):
   v,peak=feature(ds,qs[:n],mode,R,P);j,ll=optimal(v);wire=pack(qs[:n],mode,j);net=ll-len(wire)*8*math.log(2);tr.append([n,j,ll,net,peak])
   if net>win[0]:win=net,wire,ll
  W[mode]=win[1];audit[mode]={'net_nats':win[0],'raw_gain_nats':win[2],'all':tr}
 nat=float(np.log(P[np.arange(len(R)),R]).sum())
 return dict(pairs=qs,wires={k:w.hex() for k,w in W.items()},audit=audit,bytes=len(R),base_log=nat,prep_s=ta,profile_s=tp,total_fit_s=time.perf_counter()-t,train_matrix_bytes=P.nbytes)
def test(ds,bg,K,suffix,wire):
 R,P,_=profile(ds,bg,K,suffix);nat=float(np.log(P[np.arange(len(R)),R]).sum());out={}
 for k,w in wire.items():
  E=unpack(w)
  if E.a:
   v,depth=feature(ds,list(E.U.items()),E.mode,R,P);g=float(np.log1p(E.a*v).sum())
  else:v=np.empty(0);g=0.;depth=0
  out[k]=dict(gain_nats=g,bpb=-(nat+g)/len(R)/math.log(2),peak_memory_entries=depth,event_ct=len(v),extra_wire_bytes=len(w))
 return dict(nbytes=len(R),docs=len(ds),base_bpb=-nat/len(R)/math.log(2),methods=out)
