"""Proper one-bit field memory with no lookahead on an arbitrary positive causal byte
backbone: store membership of the first native symbol in a learned arbitrary set.
The empty field has the END symbol, merging the two raw stopping bytes. All
return values routed to the same class have the same stored bit. All selection
below is fitted on previous records, not the held-out Retrosheet season.
"""
import numpy as np,math
from collections import defaultdict
from pretrain_record_objects_base import Hist
from pretrain_record_objects_compiled import Writers
from pretrain_record_objects_fit import unpack
from pretrain_value_selector import LN2,vi
def observations(docs,bg,head):
 H=unpack(head);S=[];T=[];V=[];W=[];F=[];ID=[]
 for di,doc in enumerate(docs):
  h0=defaultdict(Hist);h1=defaultdict(Hist);odds=0.;t=0;M=Writers(bg,H,True);fl0=defaultdict(lambda:np.zeros(257));fl1=defaultdict(lambda:np.zeros(257))
  for ctx,pre,y,close,lp,marker in bg.events(doc):
   p,j=H.get(ctx,(None,0));v,_=M.read(p,pre);a=h0[ctx[1]];b=h1[ctx];tok=y[0] if y else 256
   if p is not None and p[0]==3 and v is not None and (close or y):
    alt,_=M.read(p,pre,True);assert alt is not None
    c=doc[max(0,t-bg.wb.order):t];pr=np.r_[bg.wb.vector(c),0.];pr[256]=pr[list(bg.S)].sum();pr[list(bg.S)]=0
    z=(1/(1+math.exp(-odds))) if odds>=0 else math.exp(odds)/(1+math.exp(odds));ua=len(a.r);ub=len(b.r);e0=ua/(a.total+ua) if a.total else 1.;e1=ub/(b.total+ub) if b.total else 1.
    P=pr*((1-z)+z*e0*e1)
    if a.total:P+=z*e1/(a.total+ua)*fl0[ctx[1]]
    if b.total:P+=z/(b.total+ub)*fl1[ctx]
    assert abs(P.sum()-1)<1e-11
    S.append(P);V.append(v[0] if v else 256);W.append(alt[0] if alt else 256);T.append(tok);F.append(j/256);ID.append(di)
   if close:
    l=0.
    for i in range(t,t+len(y)):raw,_=bg.pr(doc,i);l+=math.log(raw)
    l+=math.log(bg.pr(doc,t+len(y))[1]);odds+=b.logmass(y,True,a.logmass(y,True,l))-l;a.increment(y);b.increment(y);fl0[ctx[1]][tok]+=1;fl1[ctx][tok]+=1
    M.field(y)
    if marker==10:M.record(pre+(y,))
    t+=len(y)+1
   else:t+=len(y)
 return np.asarray(S),np.array(V),np.array(W),np.array(T),np.array(F),np.array(ID)
def wire(A,legal):
 # Complement labels are equivalent. Canonical END=0. Never encode dead raw delimiter bytes.
 A=np.asarray(A,dtype=bool).copy()
 if A[256]:A=~A
 ix=sorted(i for i in legal if A[i] and i<256)
 if not ix:return b''
 L=b'FB1\x01'+vi(len(ix))+bytes(ix);B=bytearray(32)
 for i in ix:B[i>>3]|=1<<(i&7)
 D=b'FB1\x00'+bytes(B)
 return min((L,D),key=lambda w:(len(w),w))
def loadwire(w):
 A=np.zeros(257,dtype=bool)
 if not w:return A
 if w[:3]!=b'FB1' or w[3] not in (0,1):raise ValueError('header')
 if w[3]==0:
  if len(w)!=36:raise ValueError('bitmap')
  for i in range(256):A[i]=bool(w[4+(i>>3)]>>(i&7)&1)
 else:
  from pretrain_value_selector import getv
  n,k=getv(w,4);v=list(w[k:])
  if len(v)!=n or v!=sorted(set(v)):raise ValueError('sparse')
  A[v]=True
 return A
class Trainer:
 def __init__(self,P,x,y,f,doc,legal):
  self.P=P;self.x=x;self.y=y;self.f=f;self.d=doc;self.K=sorted(a for a in legal if a!=256);self.legal=tuple(legal);self.docN=max(doc)+1;self.memo={};self.loss=np.log1p(-f);self.states=0
 def flip(self,mask):
  key=mask.tobytes()
  if key in self.memo:return self.memo[key]
  K=self.K;A=mask;P=self.P;f=self.f;cur=P[:,A].sum(axis=1);x=self.x;y=self.y
  # Per-document aggregation enables sharing exact counterfactual sweeps among folds at a common state.
  DS=np.zeros((self.docN,len(K)+1));support=np.zeros((self.docN,len(K)+1),dtype=int);price=[];newm=[]
  for k in K+[None]:
   B=A.copy();m=cur
   if k is not None:
    m=cur+(-1 if A[k] else 1)*P[:,k];B[k]=not A[k]
   sx=B[x];ty=B[y];eq=sx==ty;mass=np.where(ty,m,1.-m)
   if np.any(mass[eq]<=0):raise ArithmeticError('insufficient precision for positive class')
   g=self.loss.copy();g[eq]=np.log1p(f[eq]*(1./mass[eq]-1.))
   j=len(price);DS[:,j]=np.bincount(self.d,weights=g,minlength=self.docN);support[:,j]=np.bincount(self.d,weights=sx,minlength=self.docN)
   price.append(len(wire(B,self.legal)));newm.append(B.tobytes())
  z=DS,support,np.asarray(price),newm;self.memo[key]=z;self.states+=1;return z
 def solve(self,leave=None):
  a=np.zeros(257,dtype=bool);seen={a.tobytes()};steps=0;path=[];N=len(self.x)-(sum(self.d==leave) if leave is not None else 0)
  while True:
   G,U,cost,K=self.flip(a);gr=G.sum(axis=0);su=U.sum(axis=0)
   if leave is not None:gr-=G[leave];su-=U[leave]
   net=gr-8*LN2*cost
   # Both states must be attainable on actual training offers: otherwise this is only a lexical recalibration.
   net[:len(self.K)][(su[:-1]==0)|(su[:-1]==N)]=-np.inf
   j=int(np.argmax(net[:-1]));cur=net[-1]
   if steps==0:singleton=(float(gr[j]),float(G[leave,j]) if leave is not None else 0.,int(cost[j]))
   if net[j]<=cur or K[j] in seen:break
   b=np.frombuffer(K[j],dtype=bool).copy();G2,_,c2,_=self.flip(b);v=G2[:,-1].sum()-(G2[leave,-1] if leave is not None else 0.)-8*LN2*c2[-1]
   if v<=cur:break
   a=b;seen.add(K[j]);path.append(self.K[j]);steps+=1
  return a,dict(raw_fit_gain=float(gr[-1]),raw_held_gain=float(G[leave,-1]) if leave is not None else None,wire_bytes=len(wire(a,self.legal)),steps=steps,singleton=singleton)
def study(docs,bg,head):
 P,x,alt,y,f,d=observations(docs,bg,head);labs=[i for i in range(257) if i not in bg.S];fits={}
 for tag,source in [('address',x),('no_key_same_activation',alt)]:
  E=Trainer(P,source,y,f,d,labs);A,full=E.solve();w=wire(A,labs);assert np.array_equal(A,loadwire(w));folds=[E.solve(i)[1] for i in range(len(docs))]
  full['wire_hex']=w.hex();full['class_cardinality']=int(A.sum());full['loo_gain']=sum(z['raw_held_gain'] for z in folds);full['loo_singleton_gain']=sum(z['singleton'][1] for z in folds);full['loo_each']=[z['raw_held_gain'] for z in folds];full['distinct_shared_sweeps']=E.states;full['loo_program_wire_range']=[min(z['wire_bytes'] for z in folds),max(z['wire_bytes'] for z in folds)]
  fits[tag]=full
 return dict(n_docs=len(docs),active_queries=len(d),fits=fits)
