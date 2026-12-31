"""Generic full-length compositional operation learning.
All-use inside/outside EM proposals on grouped raw graph path descriptors;
strict actual whole-checkpoint likelihood acceptance via exact integer chart.
No hidden proof labels, no benchmark data loaded by module.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import comb,log2,floor,ceil
from time import perf_counter
import numpy as np
from binary_composition_learning import Model,decode,uv,normalize,ratio_bag,canonical
from integer_composition_chart import IntegerRules
from big_factor_log_intervals import score_big,bounded
from gcd_product_compare import gcd_cancel

def catalan(n):return comb(2*n,n)//(n+1)
def words(D):return tuple(sorted({w for desc in D for w,n in desc}))
def exact_laws(M,D,deadline=float('inf')):
 if not D or len(M.symbols)<2 or any(not d or any(not w or n<=0 for w,n in d) or len({len(w)for w,n in d})!=1 or len(c)!=len(M.symbols) or min(c)<0 or sum(c)<=0 for d,c in D.items()):raise ValueError('canonical nonempty same-length descriptor/count contract')
 I=IntegerRules(M);P={};t=perf_counter()
 for w in words(D):
  if perf_counter()>=deadline:return None,dict(status='unresolved word replay',words=len(P))
  e=tuple((i,i+1,a)for i,a in enumerate(w));p,z=I.law(e,0,len(w));P[w]=p
 Q={};C=len(M.symbols)
 for d,c in D.items():
  out=[F(0)]*C;N=sum(n for w,n in d)
  for w,n in d:
   for j,p in enumerate(P[w]):out[j]+=p*F(n,N)
  assert sum(out)==1;Q[d]=tuple(out)
 return Q,dict(status='complete',words=len(P),descriptors=len(Q),seconds=perf_counter()-t)
def gain_bag(D,A,B,fee):
 C=Counter({2:-8*fee})
 for d,n in D.items():
  for j,k in enumerate(n):
   if not k:continue
   r=A[d][j]/B[d][j]
   if r<=0:raise ValueError('positive outcome law')
   C[r.numerator]+=k;C[r.denominator]-=k
 return canonical(C.items())
def certified_sign(R,deadline):
 if not R:return 0,(F(0),F(0))
 # Total directed width <=1 bit initially; refine only when it changes
 # strict paid accept/reject, exact gcd equality fallback. No FP decision.
 N=sum(abs(c)for n,c in R);p=max(1,(3*N).bit_length());a=b=0;l=u=F(0)
 while perf_counter()<deadline:
  a,b=score_big(R,p);l,u=F(a,1<<p),F(b,1<<p)
  if a>0:return 1,(l,u)
  if b<0:return -1,(l,u)
  if a==b==0:return 0,(l,u)
  if perf_counter()>=deadline:return None,(l,u)
  # exact cancellation usually removes equal rational products cheaply
  R,_=gcd_cancel(R)
  if not R:return 0,(F(0),F(0))
  p*=2
 return None,(l,u)
def inside_outside(M,D,deadline):
 C=len(M.symbols);R=np.array([[list(map(float,M.law(a,b)))for b in range(C)]for a in range(C)]);F0=R.reshape(C*C,C);B=np.array(M.base,dtype=float);I={};seed={};work=0
 for w in words(D):
  if perf_counter()>=deadline:return None,dict(status='unresolved inside')
  n=len(w);T={}
  for j,a in enumerate(w):T[j,j+1]=np.eye(C)[a]if 0<=a<C else B.copy()
  for k in range(2,n+1):
   for i in range(n-k+1):
    j=i+k;z=np.zeros(C)
    for m in range(i+1,j):
     q=catalan(m-i-1)*catalan(j-m-1)/catalan(k-1);z+=q*(np.outer(T[i,m],T[m,j]).ravel()@F0);work+=1
    T[i,j]=z
  I[w]=T;seed[w]=np.zeros(C)
 for d,c in D.items():
  N=sum(n for w,n in d);p=sum((n/N)*I[w][0,len(w)]for w,n in d);n=np.array(c,dtype=float)
  if np.any((n>0)&(p<=0)):raise ValueError('positive observed target law for proposal')
  v=np.divide(n,p,out=np.zeros_like(n),where=p>0)
  for w,k in d:seed[w]+=(k/N)*v
 G=np.zeros_like(R)
 for w,T in I.items():
  if perf_counter()>=deadline:return None,dict(status='unresolved outside',inside_splits=work)
  n=len(w);O=defaultdict(lambda:np.zeros(C));O[0,n]=seed[w]
  for k in range(n,1,-1):
   for i in range(n-k+1):
    j=i+k;z=O[i,j]
    if not np.any(z):continue
    P=np.tensordot(R,z,axes=(2,0))
    for m in range(i+1,j):
     q=catalan(m-i-1)*catalan(j-m-1)/catalan(k-1);a,b=T[i,m],T[m,j]
     G+=q*np.outer(a,b)[:,:,None]*z[None,None,:];O[i,m]+=q*(P@b);O[m,j]+=q*(P.T@a)
 E=G*R # posterior expected occurrences, proposals only
 # each binary tree on n leaves uses exactly n−1 internal operations
 total=sum(sum(c)*(len(d[0][0])-1)for d,c in D.items())
 err=abs(E.sum()-total)
 return E,dict(status='complete fp proposal only',inside_splits=work,expected_count=float(E.sum()),structural_count=total,fp_count_error=float(err))
def rec_len(pair,r,C):
 if r is None:return 0
 mode,k,t=r;return len(uv(pair[0]*C+pair[1]))+1+len(uv(k))+(len(uv(t[0]))+(k+7)//8 if mode==0 else ((C-1)*k+7)//8)
def local_fee(M,pair,r):
 C=len(M.symbols);old=M.rows.get(pair);n=len(M.rows);m=n+int(r is not None)-int(old is not None)
 return rec_len(pair,r,C)-rec_len(pair,old,C)+len(uv(m))-len(uv(n))
def propose_rows(M,E,max_k,deadline):
 C=len(M.symbols);B=np.array(M.base,dtype=float);P=[]
 for a in range(C):
  for b in range(C):
   if perf_counter()>=deadline:return P,False
   pair=(a,b);c=E[a,b];total=float(c.sum());old=M.rows.get(pair);q0=np.array(M.law(a,b),dtype=float);best=(0.,old)
   def offer(r,law):
    nonlocal best
    z=float(np.sum(c*np.log2(law/q0)))-8*local_fee(M,pair,r)
    if z>best[0]:best=z,r
   offer(None,B)
   if total>0:
    for y in range(C):
     g=(float(c[y])/total-B[y])/(1-B[y]);g=max(0.,min(1.,g))
     # Only positive stationary-point spike candidates of EM auxiliary;
     # omitted true likelihood improvements unresolved, no pruning claim.
     if g<=0:continue
     for k in range(1,max_k+1):
      D=1<<k
      for t in set((max(1,min(D-1,int(floor(g*D)))),max(1,min(D-1,int(ceil(g*D)))))):
       law=(1-t/D)*B.copy();law[y]+=t/D;offer((0,k,(y,t)),law)
    for k in range((C-1).bit_length(),max_k+1):
     D=1<<k;t=np.ones(C,dtype=int)
     # Fast FP discrete concave M-step proposals, exact full replay authority.
     for _ in range(D-C):
      j=int(np.argmax(c*np.log1p(1/t)));t[j]+=1
     offer((1,k,tuple(map(int,t))),t/D)
   if best[1]!=old:P.append((best[0],pair,best[1]))
 return sorted(P,key=lambda z:(-z[0],z[1])),True

def fit(M,D,seconds,max_k=8):
 start=perf_counter();deadline=start+seconds;P,base=exact_laws(M,D,deadline);log=[];complete=False;total_eval=0
 if P is None:return M,dict(status='unresolved initial score',base=base)
 while perf_counter()<deadline:
  E,st=inside_outside(M,D,deadline)
  if E is None:break
  cand,c=propose_rows(M,E,max_k,deadline)
  if not cand:complete=c;break
  # Try whole joint EM-shaped proposal (not a fixed-size birth).
  # If no gain, exact best-effort ordered singleton alternatives; no
  # guarantee of discovering all synergy beyond offered proposals.
  menu=[cand]+[([z])for z in cand] if len(cand)>1 else [cand]
  won=False
  for A in menu:
   if perf_counter()>=deadline:break
   r=dict(M.rows)
   for _,pair,z in A:
    if z is None:r.pop(pair,None)
    else:r[pair]=z
   X=decode(Model(M.symbols,M.base,r).wire());Q,h=exact_laws(X,D,deadline);total_eval+=1
   if Q is None:break
   Z=gain_bag(D,Q,P,len(X.wire())-len(M.wire()));sg,iv=certified_sign(Z,deadline)
   if sg==1:
    log.append(dict(updated_rows=len(A),bytes=len(X.wire()),strict_paid_gain_bits=[str(a)for a in iv],proposal=st,exact_replay=h));M=X;P=Q;won=True;break
  if not won:complete=c and perf_counter()<deadline;break
 return M,dict(status='complete offered EM proposal search'if complete else'unresolved budget',updates=log,exact_candidate_replays=total_eval,seconds=perf_counter()-start,model_bytes=len(M.wire()),rows=len(M.rows),base=base)

def control():
 S=(b'a',b'b',b'c');M=Model(S,normalize((1,1,1)),{});D={}
 for a in range(3):
  for b in range(3):
   v=[0]*3;v[(a+b)%3]=30;D[(((a,b),1),)]=tuple(v)
 for a,b in ((0,1),(1,2),(2,2)):
  v=[0]*3;v[(a+b+1)%3]=20;D[(((a,b,1),1),)]=tuple(v)
 P,_=exact_laws(M,D);E,s=inside_outside(M,D,float('inf'));assert s['fp_count_error']<1e-8
 X,z=fit(M,D,10,4);Q,_=exact_laws(X,D);R=gain_bag(D,Q,P,len(X.wire())-len(M.wire()));assert certified_sign(R,float('inf'))[0]>=0
 print(dict(status='PASS',fit=z,scope='constructed only; no heldout'))
if __name__=='__main__':control()
