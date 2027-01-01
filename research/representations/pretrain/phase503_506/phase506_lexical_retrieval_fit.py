"""Proper full raw output lexical expert with all-distance learned geometric
kernel, physical exact decode and rate. t=1 is query-independent length
control on anchor-bearing frames, t=0 exact shared identity only. Floating
optimizer proposes rates, exact directed whole source verifies each.
No all-rate optimality or independent validation asserted.
"""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from directed_source_score import ticks
from recovered_source_base import u
from causal_native_package import Reader
import pickle,json,time,math,sys,resource
import numpy as np
from scipy.optimize import minimize_scalar

def main():
 st=time.monotonic();S,R=pickle.load(open('phase505_lexical_retrieval_moments.private.bin','rb'));n=len(R);L=1<<24;rr=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert rr.raw(4)==b'RSB1';delimiter=rr.uint()
 def code(t,g):return b'LXR1'+u(delimiter)+u(t.numerator)+u(t.denominator)+u(g.numerator)+u(g.denominator)
 Fdat=[]
 for A,Z,H,C,H0,D,P,V,w in R:
  a=np.array([float(x)for x in A]);z=np.array([(l+h)/(2*S)for l,h in Z]);h=np.array([(l+v)/(2*S)for l,v in H]);Fdat.append((a,z,h,float((D[0]+D[1])/2),float((P[0]+P[1])/2),float((V[0]+V[1])/2),float(w)))
 def approx_ratios(t):
  out=[]
  for a,z,h,d,p,v,w in Fdat:
   if not np.any(a):out.append(1.);continue
   left=np.empty(len(a));right=np.empty(len(a));x=0.
   for j,y in enumerate(a):x=y+t*x;left[j]=x
   x=0.
   for j in range(len(a)-1,-1,-1):right[j]=x;x=t*(x+a[j])
   b=left+right;D=float(z@b);H=float(h@b);y=H/D if D>0 else d
   out.append((v+w*y)/p)
  return np.array(out)
 def best_g(r):
  a=r-1
  if a.sum()<=0:return 0.,0.
  if (a/(1+a)).sum()>=0:g=1.
  else:
   lo=0.;hi=1.
   # Floating proposal only; tolerance follows representable double resolution.
   while math.nextafter(lo,math.inf)<hi:
    x=(lo+hi)/2
    if x==lo or x==hi:break
    if (a/(1+x*a)).sum()>0:lo=x
    else:hi=x
   g=(lo+hi)/2
  return g,float(np.log2(1+g*a).sum())
 e=0
 def objective(t):
  nonlocal e;e+=1;return -best_g(approx_ratios(t))[1]
 # Floating proposal: xatol is machine precision scale, never an acceptance threshold.
 opt=minimize_scalar(objective,bounds=(0.,1.),method='bounded',options={'xatol':math.sqrt(np.finfo(float).eps)})
 tval=float(opt.x);ts={F(0),F(1),F(tval).limit_denominator(127),F(tval).limit_denominator(n)};ts=sorted(ts);print('proposals',tval,len(ts),'calls',e,flush=True)
 def fl(x):return x.numerator//x.denominator
 def ce(x):return -fl(-x)
 def add(a,b):return a[0]+b[0],a[1]+b[1]
 def mul(a,b):return a[0]*b[0]//S,(a[1]*b[1]+S-1)//S
 def rate(a,t):p,q=t.numerator,t.denominator;return a[0]*p//q,(a[1]*p+q-1)//q
 zero=(0,0)
 def exact_ratios(t):
  out=[];fallback=0
  for A,Z,H,C,H0,D,P,V,w in R:
   if not any(A):out.append((F(1),F(1)));fallback+=1;continue
   A=tuple((fl(x*S),ce(x*S))for x in A);left=[];right=[zero]*len(A);x=zero
   for a in A:x=add(a,rate(x,t));left.append(x)
   x=zero
   for j in range(len(A)-1,-1,-1):right[j]=x;x=rate(add(x,A[j]),t)
   z=h=zero
   for j,(a,b) in enumerate(zip(left,right,strict=True)):
    v=add(a,b);z=add(z,mul(Z[j],v));h=add(h,mul(H[j],v))
   if z[1]==0:out.append((F(1),F(1)));fallback+=1;continue
   # If z lower zero but true nonzero unknown, use safe complete raw interval.
   Y=(min(F(1),F(h[0],z[1])),min(F(1),F(h[1],z[0])) if z[0] else F(1));out.append(((V[0]+w*Y[0])/P[1],(V[1]+w*Y[1])/P[0]))
  return out,fallback
 offers=[];best=None
 for t in ts:
  rat,fb=exact_ratios(t);g0,_=best_g(np.array([float((l+h)/2)for l,h in rat]));gs={F(0),F(1),F(g0).limit_denominator(127),F(g0).limit_denominator(n)}
  for g in sorted(gs):
   a=b=0
   for lo,hi in rat:
    x=1+g*(lo-1);y=1+g*(hi-1);assert x>0;a+=ticks(x,24)[0];b+=ticks(y,24)[1]
   fee=0 if not g else 8*len(code(t,g));row=dict(t=[t.numerator,t.denominator],g=[g.numerator,g.denominator],raw=[a/L,b/L],paid=[a/L-fee,b/L-fee],fee_bits=fee,fallback_frames=fb);offers.append(row)
   if best is None or row['paid'][0]>best['paid'][0]:best=row
  print('t',t,'source best',max((x for x in offers if x['t']==[t.numerator,t.denominator]),key=lambda x:x['paid'][0]),flush=True)
 t=F(*best['t']);g=F(*best['g']);
 if g:Path('phase506_lexical_retrieval.cp.private.bin').write_bytes(code(t,g))
 res=dict(scope='actual SQuAD TRAIN positive normalized direct lexical expert, all-distance geometric salience (no window), finite exact directed source points proposed by floating search; t=1 length on anchor-bearing frames; no continuous global optimality, no heldout/model deploy yet',frames=n,numerical_t_proposal=tval,numerical_calls=e,offers=offers,best=best,seconds=time.monotonic()-st,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase506_lexical_retrieval_fit.json').write_text(json.dumps(res,indent=2));print('best',best)
if __name__=='__main__':main()
