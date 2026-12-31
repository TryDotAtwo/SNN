"""Failure-aware WSC dual posterior and all-use derivative proposals.
Explicit positive failure inside; signed reverse of exact algebra.
FP backend only proposes; exact WSC/whole raw replay decides."""
from weighted_success_composition import WSC
from weighted_composition_chart import Weighted,canonical_weight
from wsc_support import allowed_model,all_pairs,ul
from collections import defaultdict,Counter
from time import perf_counter
from math import log
import numpy as np
from ctw_mdl import Refuse

def derivative(X,D,deadline=float('inf'),fractional=None):
 W=X.W;M=W.model;C=len(M.symbols);B=np.asarray(M.base,dtype=float);T=np.asarray([[list(map(float,M.law(a,b)))for b in range(C)]for a in range(C)])
 top=max(0,*W.exponents.values())if W.exponents else 0
 for a,b in all_pairs(C):T[a,b]*=2.**(W.exponents.get((a,b),0)-top)
 m=np.asarray([[[float(c in X.get((a,b)))for c in range(C)]for b in range(C)]for a in range(C)])if fractional is None else np.asarray(fractional,dtype=float)
 if m.shape!=T.shape or np.any(m<0)or np.any(m>1):raise ValueError('mask probability')
 U=T*m;V=T*(1-m);Ft=T.reshape(C*C,C);Ut=U.reshape(C*C,C);Vt=V.reshape(C*C,C)
 words=tuple(sorted({w for d,n in D.items()if sum(n)>0 for w,j in d}));A={};S={};F0={};ops=0
 def combine(a,b,t):return np.outer(a,b).ravel()@t
 for w in words:
  if perf_counter()>=deadline:raise Refuse('dual positive inside deadline')
  n=len(w);a={};s={};f={}
  for i,c in enumerate(w):
   z=np.eye(C)[c]if 0<=c<C else B.copy();a[i,i+1]=s[i,i+1]=z;f[i,i+1]=np.zeros(C)
  for k in range(2,n+1):
   for i in range(n-k+1):
    j=i+k;z=np.zeros(C);y=np.zeros(C)
    for q in range(i+1,j):
     L=s[i,q];R=s[q,j];Fl=f[i,q];Fr=f[q,j]
     z+=combine(L,R,Ut);y+=combine(L,R,Vt)+combine(Fl,R+Fr,Ft)+combine(L,Fr,Ft);ops+=4
    s[i,j]=z;f[i,j]=y;a[i,j]=z+y
  A[w]=a;S[w]=s;F0[w]=f
 fn={w:np.zeros(C)for w in words};fd={w:np.zeros(C)for w in words};ss={w:np.zeros(C)for w in words};fallback=np.zeros(C);expect=0.
 for d,c in D.items():
  if not sum(c):continue
  if len({len(w)for w,n in d})!=1:raise ValueError('same-length positive descriptor')
  q=np.asarray(c,dtype=float);a=sum(n*A[w][0,len(w)]for w,n in d);s=sum(n*S[w][0,len(w)]for w,n in d);f=sum(n*F0[w][0,len(w)]for w,n in d);Z=a.sum();N=s+B*f.sum()
  if Z<=0 or not np.all(np.isfinite(N))or np.any((N<=0)&(q>0)):raise Refuse('positive finite dual FP root')
  v=np.divide(q,N,out=np.zeros(C),where=N>0);u=float(np.sum(v*B));r=float(q.sum()/Z);fallback+=v*B*f.sum();expect+=float(q.sum())*(len(d[0][0])-1)
  for w,n in d:fn[w]+=n*u;fd[w]+=n*r;ss[w]+=n*(v-u)
 def reverse(I,T,seed):
  G=np.zeros_like(T)
  for w,X0 in I.items():
   if perf_counter()>=deadline:raise Refuse('dual reverse deadline')
   n=len(w);O=defaultdict(lambda:np.zeros(C));O[0,n]=seed[w]
   for k in range(n,1,-1):
    for i in range(n-k+1):
     j=i+k;z=O[i,j]
     if not np.any(z):continue
     P=np.tensordot(T,z,axes=(2,0))
     for q in range(i+1,j):
      a,b=X0[i,q],X0[q,j];G+=np.outer(a,b)[:,:,None]*z[None,None,:];O[i,q]+=P@b;O[q,j]+=P.T@a
  return G
 N=reverse(A,T,fn)*T;Z=reverse(A,T,fd)*T;Sg=reverse(S,U,ss);Dmask=Sg*T;N+=Sg*U;E=N-Z
 # Exact complete latent flag identities; FP cancellation remains
 # proposal-only and is reported, not clipped as a certified E-step.
 P=m*N+m*(1-m)*Dmask;Q=(1-m)*N-m*(1-m)*Dmask
 if not all(np.all(np.isfinite(x))for x in(E,Dmask,N,P,Q,fallback)):raise Refuse('finite WSC gradient')
 return dict(signed=E,mask=Dmask,numerator=N,denominator=Z,passes=P,fails=Q,fallback=fallback),dict(words=len(words),inside_contractions=ops,expected_use_count=expect,numerator_sum=float(N.sum()),denominator_sum=float(Z.sum()),gauge_error=float(E.sum()),minimum_pass_fail=float(min(P.min(),Q.min())),fallback_launches=float(fallback.sum()),scope='FP positive dual inside, signed exact-algebra adjoint; proposal only')

class MaskPrice:
 """Actual full WSC local one-cell fee delta in O(pair row) using
 both global defaults and active count ULEB; canonical full wire
 remains authority for simultaneous block."""
 def __init__(self,X):
  self.X=X;self.C=C=len(X.W.model.symbols);self.G={p:set(X.get(p))for p in all_pairs(C)};w=X.W.wire();self.H=4+ul(len(w))+len(w)+1;self.n=[];self.local=[]
  for d in(0,1):
   A=[self.record(p,z,d)for p,z in self.G.items()];self.n.append(sum(bool(a)for a in A));self.local.append(sum(A))
 def record(self,p,R,d):
  if (not d and not R)or(d and len(R)==self.C):return 0
  return ul(p[0]*self.C+p[1])+min(1+ul(len(R))+sum(ul(c)for c in R),1+(self.C+7)//8)
 def bytes(self):return min(self.H+ul(n)+s for n,s in zip(self.n,self.local))
 def flip(self,a,b,c):
  p=(a,b);R=self.G[p];V=R.copy();V.symmetric_difference_update((c,));A=[]
  for d in(0,1):
   x=self.record(p,R,d);y=self.record(p,V,d);n=self.n[d]+int(bool(y))-int(bool(x));A.append(self.H+ul(n)+self.local[d]-x+y)
  return min(A)
def gradient_mask_proposal(X,D,deadline=float('inf')):
 E,H=derivative(X,D,deadline);P=MaskPrice(X);R={p:set(v)for p,v in P.G.items()};C=P.C;N=0;seen=0
 for a,b in all_pairs(C):
  for c in range(C):
   if perf_counter()>=deadline:break
   old=c in P.G[a,b];g=float(E['mask'][a,b,c])*(-1 if old else 1)/log(2);fee=P.flip(a,b,c)-P.bytes();seen+=1
   if g>8*fee:R[a,b].symmetric_difference_update((c,));N+=1
 Y=allowed_model(X.W,R);return Y,dict(flips=N,considered=seen,adjoint=H,old_bytes=len(X.wire()),actual_bytes=len(Y.wire()),scope='joint finite signed directional proposal, endpoints support birth via witness bank; whole actual score required')

def joint_proposals(X,D,deadline=float('inf')):
 """One finite failure-aware viable/mask structural block. Exact
 whole raw or proper target-product score by caller; no EM claim for
 binary support flips or simultaneous signed gradient proposals."""
 E,H=derivative(X,D,deadline);P=MaskPrice(X);G={p:set(v)for p,v in P.G.items()};C=P.C;rows=0;V=dict(X.W.exponents);changes={};seen=0
 for a,b in all_pairs(C):
  if perf_counter()>=deadline:break
  for c in range(C):
   old=c in P.G[a,b];g=float(E['mask'][a,b,c])*(-1 if old else 1)/log(2);fee=P.flip(a,b,c)-P.bytes();seen+=1
   if g>8*fee:G[a,b].symmetric_difference_update((c,));rows+=1
  p=(a,b);cur=V.get(p,0);g=float(E['signed'][a,b].sum());best=None
  for v in{cur-1,cur+1,0}-{cur}:
   Z=V.copy()
   if v:Z[p]=v
   else:Z.pop(p,None)
   Y=allowed_model(Weighted(X.W.model,Z),P.G);fee=len(Y.wire())-P.bytes();rank=g*(v-cur)-8*fee
   if rank>0 and(best is None or rank>best[0]):best=rank,v
  if best is not None:changes[p]=best[1]
 for p,v in changes.items():
  if v:V[p]=v
  else:V.pop(p,None)
 W=canonical_weight(Weighted(X.W.model,V));Q=[];seen_wire={X.wire()}
 for M,k in ((allowed_model(W,G),'joint viability + shared mask'),(allowed_model(W,P.G),'viability block'),(allowed_model(X.W,G),'shared mask block')):
  b=M.wire()
  if b not in seen_wire:Q.append((M,k));seen_wire.add(b)
 return Q,dict(adjoint=H,mask_flips=rows,considered=seen,viability_edits=len(changes),scope='finite signed joint proposal; witness union handles missing support and whole actual score only')
