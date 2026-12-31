"""A proper raw next-byte lexical-edge prototype model. Physical reset after a committed cue/mention; no future endpoint."""
from collections import Counter
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh,LinearOperator
from source_role import links,score
from affix_edges import measures
from unmarked_writer import Writer
from lexical_edges import var
def events(ds,rows,A,R,L=None,lexgate=None):
 X=links(ds,rows,A);bs=X[-1]+score(X,R)
 obs=[list(measures(rows,d,set(A['mask']))) for d in ds]
 if L is None:L=Counter(w for doc in obs for w,e,p in doc if e and w)
 words=list(L);ids={w:i for i,w in enumerate(words)};counts=np.array([L[w] for w in words]);P=counts/counts.sum()
 I=[];J=[];VV=[];mass=[];t=0;raw=[]
 for doc in obs:
  wr=Writer((R,A,1));rr=[]
  for w,e,lp in doc:
   supports=([ids[w]] if w in ids else []) if e else [i for i,v in enumerate(words) if v.startswith(w)]
   a=float(P[supports].sum()) if supports else 0.;mass.append(a)
   for i in supports:I.append(t);J.append(i);VV.append(P[i]/a)
   before=wr.last; already=len(wr.body)
   if e and w:wr.see(w)
   # Must not query truth of a *future* right endpoint; reset only after this observed closure.
   recognized=bool(e and w and (wr.last is not None and not wr.body))
   rr.append((t,recognized,before,wr.last));t+=1
  raw.append(rr)
 ma=np.asarray(mass);valid=ma>0;z=np.full(len(ma),-np.inf);z[valid]=np.log(ma[valid])-bs[valid]
 def gval(k):
  if k==0:return 0.
  return float(np.logaddexp(math.log1p(-k/256),math.log(k/256)+z).sum())
 if lexgate is None:
  lo,hi=0,255
  while lo<hi:
   i=(lo+hi)//2
   if gval(i+1)>gval(i):lo=i+1
   else:hi=i
  lexgate=lo
 k=lexgate
 if k:
  B=np.logaddexp(math.log1p(-k/256),math.log(k/256)+z);rho=np.exp(math.log(k/256)+z-B)
 else:rho=np.zeros_like(z)
 W=sparse.csc_matrix((np.asarray(VV)*rho[I],(I,J)),shape=(len(z),len(words)))
 return raw,words,P,rho,W,k,gval(k),L
def group(raw,mode,stride=None):
 n=sum(map(len,raw));idx=np.empty(n,dtype=int);g=0;groups=[];edges=[]
 for doc in raw:
  start=True;pos=0
  for t,hit,u,v in doc:
   if start:g+=1;start=False
   idx[t]=g-1;pos+=1
   if mode=='mentions' and hit:
    if u is not None:edges.append((t,g-1,u,v))
    start=True
   if mode=='stride' and pos%stride==0:start=True
  if g:groups.append(g)
 return idx,g,edges
def hessian(W,rho,pi,idx,n):
 V=W.shape[1];pn=pi/np.linalg.norm(pi)
 def proj(a):return a-pn*np.dot(pn,a)
 def mul(a):
  a=proj(a);d=W@a;s=np.bincount(idx,weights=d,minlength=n)
  return proj(W.T@(s[idx]-d))
 A=LinearOperator((V,V),matvec=mul,dtype=np.float64)
 if V==1:return 0.,np.array([0.])
 # deterministic starting probe independent of target labels; sign of eigenvector is irrelevant (uniform z=±1)
 fp=np.sin(np.arange(V)+1.)
 l,a=eigsh(A,k=1,which='LA',v0=fp);return float(l[-1]),a[:,-1]
def gains(idx,n,d,eps):
 x=eps*d
 with np.errstate(divide='ignore',invalid='ignore'):
  aa=np.bincount(idx,weights=np.log1p(np.clip(x,-1,1)),minlength=n)
  bb=np.bincount(idx,weights=np.log1p(np.clip(-x,-1,1)),minlength=n)
 s=np.logaddexp(aa,bb)-math.log(2);return float(s.sum()),aa-bb
def fitmode(E,mode,stride):
 raw,words,pi,rho,W,k,lg,L=E;idx,n,_=group(raw,mode,stride);V=len(words)
 largest,ev=hessian(W,rho,pi,idx,n)
 order=np.argsort(ev,kind='stable');S=set();tot=0.;mass=np.zeros(len(idx));best=None;bestnet=0.;bestgross=None;bestg=-math.inf
 for j in order[:-1]:
  j=int(j);S.add(j);tot+=pi[j];sl=slice(W.indptr[j],W.indptr[j+1]);mass[W.indices[sl]]+=W.data[sl];den=max(tot,1.-tot)
  d=(mass-tot*rho)/den
  kk=min(len(S),V-len(S));bits=8*(4+len(var(kk))+(len(var(stride)) if mode=='stride' else 0))+(math.comb(V,kk)-1).bit_length()
  # Fixed two-bit amplitudes 1/4,2/4,3/4,1. Explicit OFF as baseline.
  for eps in (.25,.5,.75,1.):
   g,_=gains(idx,n,d,eps);net=g-math.log(2)*bits
   if g>bestg:
    bestg=g;bestgross={'gain_nats':g,'support_size':kk,'conditional_code_bits':bits,'eps':eps}
   if net>bestnet:
    bestnet=net;G=S if len(S)<=V//2 else set(range(V))-S
    best=dict(mode=mode,stride=stride,group_ids=sorted(G),eps=eps,net_nats=net,gain_nats=g,conditional_code_bits=bits)
 return best,dict(groups=n,leading_curvature=largest,best_gross=bestgross)
def evalmode(E,h):
 if h is None:return 0.,[]
 raw,words,pi,rho,W,k,lg,L=E;idx,n,edges=group(raw,h['mode'],h['stride'])
 S=h['group_ids'];p=pi[S].sum();d=(np.asarray(W[:,S].sum(1)).ravel()-p*rho)/max(p,1-p)
 g,odds=gains(idx,n,d,h['eps'])
 return g,[(t,u,v,float(odds[j])) for t,j,u,v in edges]
