"""Matched strong controls for train-learned low-bit value states. Uses all raw fields,
including the proper OTHER conditional law rather than deliberately ignoring it.
No identities need to be published: only training code, model-cost and aggregate
scores. Matched payload capacity, all table bytes paid, shared address routes.
"""
import math,functools
import numpy as np
from collections import Counter,defaultdict
from pretrain_record_objects_base import Hist
from pretrain_record_objects_fit import unpack,gain
from pretrain_record_objects_compiled import Writers
from pretrain_value_selector import LN2,vi
def events(docs,bg,head,vocab):
 H=unpack(head);I={s:i for i,s in enumerate(vocab)};Q=[];src=[];yidx=[];weights=[];exact=[];prefix=[];docid=[]
 @functools.lru_cache(None)
 def wm(context,w):
  s=context+w+b'\n';n=1.
  for j in range(len(context),len(s)-1):p,_=bg.pr(s,j);n*=p
  return n*bg.pr(s,len(s)-1)[1]
 for idx,d in enumerate(docs):
  T=defaultdict(Hist);P=defaultdict(Hist);odds=0.;t=0;mem=Writers(bg,H)
  for ctx,pre,y,c,lp,m in bg.events(d):
   p,j=H.get(ctx,(None,0));v,_=mem.read(p,pre);h=P[ctx[1]];h1=T[ctx];context=d[max(0,t-bg.wb.order):t]
   if p is not None and p[0]==3 and v is not None:
    if not c:prefix.append((len(src),y,lp))
    idxv=I[v];src.append(idxv);yidx.append(I.get(y,-1) if c else -2);docid.append(idx);f=j/256;weights.append(f);exact.append(gain(lp,v,y,c,j))
    a=h.total;b=h1.total;ua=len(h.r);ub=len(h1.r);d0=ua/(a+ua) if a else 1.;d1=ub/(b+ub) if b else 1.
    if odds>=0:hf=1/(1+math.exp(-odds))
    else:s=math.exp(odds);hf=s/(1+s)
    qbg=(1-hf)+hf*d1*d0;q0=hf*d1/(a+ua) if a else 0.;q1=hf/(b+ub) if b else 0.
    Q.append([qbg*wm(context,w)+q0*h.r[w]+q1*h1.r[w] for w in vocab])
   if c:
    l=math.log(wm(context,y));odds+=h1.logmass(y,True,h.logmass(y,True,l))-l;h.increment(y);h1.increment(y);mem.field(y)
    if m==10:mem.record(pre+(y,))
    t+=len(y)+1
   else:t+=len(y)
 N=np.asarray(Q);assert np.max(N.sum(axis=1))<=1+1e-10
 return dict(M=N,src=np.array(src),y=np.array(yidx),f=np.array(weights),E=np.array(exact),doc=np.array(docid),prefix=prefix,vocab=vocab,sum_probability_max=float(N.sum(axis=1).max()))
def rank(P,fit,mxb):
 M,x,y,f,E,doc,v=[P[k] for k in ('M','src','y','f','E','doc','vocab')];T=fit;N=len(v);freeze=np.bincount(x[T],minlength=N);old=np.bincount(x[T],weights=E[T],minlength=N);cost=np.array([len(vi(len(w)))+len(w) for w in v]);avail=np.nonzero(freeze)[0];loss=np.log1p(-f)
 # Columns output (raw train, raw evaluation, wire bytes, count). Fixed-width memory label including escape.
 out=[dict(off=(0.,0.,0,0),conditional_other=(0.,0.,0,0)) for b in range(mxb+1)]
 def update(k,tag,tr,te,n,c):
  z=out[k][tag]
  if (tr-8*LN2*c,-c,-n)>(z[0]-8*LN2*z[2],-z[2],-z[3]):out[k][tag]=(float(tr),float(te),int(c),int(n))
 def compare(tag,n,u,c):
  tr=u[T].sum();te=u[~T].sum();m=(n+1-1).bit_length()
  for b in range(m,mxb+1):update(b,tag,tr,te,n,c)
 def other(allow,yt,sel,mass):
  rest=1.-mass
  if np.min(rest)<=0:raise ArithmeticError('complement for open spelling law not resolved in FP64')
  u=np.where(yt,loss,np.log1p(f*mass/rest))
  for row,py,lp in P['prefix']:
   sub=math.fsum(M[row,k] for k in allow if v[k].startswith(py));ratio=(1-sub/math.exp(lp))/rest[row]
   if ratio< -1e-10:raise ArithmeticError('censored complement unresolved')
   u[row]=math.log1p(f[row]*(max(0.,ratio)-1))
  return np.where(sel,E,u)
 # Exact all one-name tables for either law.
 for k in avail:
  c=5+len(vi(1))+cost[k];sel=x==k;yt=y==k;vv=other([k],yt,sel,M[:,k]);compare('conditional_other',1,vv,c);compare('off',1,np.where(sel,E,0.),c)
 # Sorted by occurrence, additive exact-only gain, and wire-penalized additive gain.
 # For off, latter order maximizes penalized score for every fixed cardinality; we also select cardinality.
 for score in (freeze,old,old-8*LN2*cost):
  order=sorted(avail,key=lambda k:(-score[k],len(v[k]),v[k]));sel=np.zeros(len(x),bool);yt=sel.copy();mass=np.zeros(len(x));arr=[];C=0
  for k in order[:(1<<mxb)-1]:
   arr.append(k);sel|=x==k;yt|=y==k;mass+=M[:,k];C+=cost[k];n=len(arr);c=5+len(vi(n))+C
   compare('conditional_other',n,other(arr,yt,sel,mass),c);compare('off',n,np.where(sel,E,0.),c)
 return out
