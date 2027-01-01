"""Train discrete finite-literal raw response tickets from actual latent
source origin event, matched same-code direct stationary donor. Old
full-field raw donor remains reserve; output support raw words only.
Exact all-use coordinate replacement score and concavity certificate.
No semantic labels, heldout, or output-dependent input geometry.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from recovered_source_base import u
from phase402_raw_observer_panel import fields,blob
from directed_source_score import ticks
import numpy as np
import pickle,json,math,time,sys,resource

def main(sec):
 t=time.monotonic();I=fields();bits,Z=pickle.loads(Path('phase422_origin_exists.private.bin').read_bytes());R=pickle.loads(Path('phase412_raw_field_tape.private.bin').read_bytes());K=len(I[0]);assert len(I)==len(Z)and len(R)==K*len(I);S=1<<bits;Q=1<<24;outphase=K-1
 W=sorted({f[outphase]for f in I});V={x:i+1 for i,x in enumerate(W)};n=len(I);T=n+1;D=1+len(W);data=[]
 for i,(x,p)in enumerate(zip(I,Z)):
  j,a,b,lo,hi=R[K*i+outphase];assert j==outphase and 0<lo<=hi<=1
  w0,w1=p[j-1];data.append((V[x[j]],lo,hi,F(w0,S),F(w1,S)))
 def fit(m):
  # Each row carries N+1 integer tickets; at least one old reserved.
  # Candidate coordinate boundaries are actual feasible intervals and
  # ULEB price breakpoints. Floating root proposes, exact gain accepts.
  wirehead=b'OPH1'+u(outphase)+u(T)+u(len(W))+b''.join(blob(w)for w in W)+u(m)
  def enc(C):return wirehead+b''.join(u(v)for row in C for v in row)
  def probs(c,i,B,w):
   a=F(c[0][0],T)+F(c[0][i],T*B)
   if m==1:return a
   b=F(c[1][0],T)+F(c[1][i],T*B)
   return (1-w)*a+w*b
  cache={}
  def score(C):
   C=tuple(tuple(r)for r in C)
   if C in cache:return cache[C]
   a=b=0
   for i,lo,hi,l,h in data:
    L=min(probs(C,i,hi,l),probs(C,i,hi,h));U=max(probs(C,i,lo,l),probs(C,i,lo,h));assert 0<L<=U
    a+=ticks(L,24)[0];b+=ticks(U,24)[1]
   fee=8*len(enc(C));z=(a/Q-fee,b/Q-fee,a/Q,b/Q,fee);cache[C]=z;return z
  Y=np.array([i for i,_,_,_,_ in data]);inv=np.array([float(2/(lo+hi))for _,lo,hi,_,_ in data]);w=np.array([float((l+h)/2)for *_,l,h in data])
  F0=np.zeros((n,m,D));F0[:,:,0]=1;F0[np.arange(n),:,Y]=inv[:,None]
  if m==2:F0[:,0,:]*=(1-w[:,None]);F0[:,1,:]*=w[:,None]
  F0/=T
  C=np.zeros((m,D),dtype=np.int64);C[:,0]=T;initial=score(C.tolist());cur=initial;steps=0;complete=False
  while time.monotonic()-t<sec:
   p=np.einsum('nmk,mk->n',F0,C);best=None
   for z in range(m):
    for a in range(D):
     high=int(C[z,a]-(a==0))
     if high<=0:continue
     for b in range(D):
      if a==b:continue
      v=F0[:,z,b]-F0[:,z,a]
      def der(d):return float(np.sum(v/(p+d*v)))
      l=0;h=high
      while h-l>1:
       k=(h+l)//2
       if der(k)>0:l=k
       else:h=k
      P={1,high,l,h}
      # Physical variable-length price boundaries; only own rows change.
      k=128
      while k<=T:
       for d in (int(C[z,a])-k,int(C[z,a])-k+1,k-int(C[z,b]),k-int(C[z,b])-1):P.add(d)
       k*=128
      # Within each constant-price interval, a concave score can max only
      # at unconstrained root or nearest boundary, with numerical root
      # proposal always checked by exact directed all-use score.
      for d in sorted(x for x in P if 0<x<=high):
       A=C.copy();A[z,a]-=d;A[z,b]+=d;s=score(A.tolist())
       if s[0]>cur[1] and (best is None or s[0]>best[0][0]):best=(s,A)
       if time.monotonic()-t>=sec:break
      if time.monotonic()-t>=sec:break
     if time.monotonic()-t>=sec:break
    if time.monotonic()-t>=sec:break
   if best is None:complete=time.monotonic()-t<sec;break
   cur,C=best;steps+=1
   print('modes',m,'steps',steps,'raw',cur[2:4],'fee',cur[4],flush=True)
  # Global concavity tangent bound over ALL continuous row points,
  # independent of finite proposal and code size. Interval gradients
  # of raw ratio at accepted C; 1/ln2 <= 2. 24-bit directed rounding.
  low=[[0]*D for _ in range(m)];high=[[0]*D for _ in range(m)]
  for i,lo,hi,l,h in data:
   L=min(probs(C.tolist(),i,hi,l),probs(C.tolist(),i,hi,h));U=max(probs(C.tolist(),i,lo,l),probs(C.tolist(),i,lo,h))
   for z in range(m):
    a,b=(F(1),F(1))if m==1 else ((1-h,1-l)if z==0 else(l,h))
    for k in (0,i):
     aa=a/(hi if k else 1)/U;bb=b/(lo if k else 1)/L
     low[z][k]+=(aa*Q).numerator//(aa*Q).denominator;high[z][k]+=-((- (bb*Q).numerator)//(bb*Q).denominator)
  gap=sum(F(max(high[z]),Q)-sum(F(int(C[z,k])*low[z][k],T*Q)for k in range(D))for z in range(m));assert gap>=0
  U=cur[3]+2*float(gap)
  return dict(modes=m,source_frames=n,raw_word_support=len(W),tickets_per_row=T,steps=steps,complete_stationary_proposal=complete,actual_candidates=len(cache),cp_bytes=len(enc(C.tolist())),raw_gain=list(cur[2:4]),paid_gain=list(cur[:2]),all_continuous_row_raw_upper=U,paid_upper_min_extension=U-8*len(wirehead)-8*m*D),enc(C.tolist())
 A,wa=fit(1);B,wb=fit(2);accepted=B['paid_gain'][0]>max(0,A['paid_gain'][1]);R=dict(scope='source-only stationary raw literal ticket heads; exact same raw direct prior, 1-mode no latent matched, 2-mode actual existential cross-origin posterior; low-bit integer ticket coordinate replacement and directed all-continuous raw upper; no reasoning claim or independent quality',direct=A,latent=B,latent_incremental_paid_vs_direct=[B['paid_gain'][0]-A['paid_gain'][1],B['paid_gain'][1]-A['paid_gain'][0]],accepted=accepted,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase423_origin_response_head.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
 if accepted:Path('phase423_origin_response_head.cp.private.bin').write_bytes(wb)
if __name__=='__main__':main(float(sys.argv[1]))
