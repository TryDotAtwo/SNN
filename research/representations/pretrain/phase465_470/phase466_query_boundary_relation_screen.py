"""Actual learned query-literal selector of a joint raw span operation.
Compare all additional single rows with no new query relation against
all witnessed literal-query-conditioned rows including reset. Current
RBC1 joint direct law unchanged when inactive. Full proper mixtures,
source-only, exact Jensen/concave upper; all activated misses.
"""
from phase462_joint_boundary_fit import active,jensen_upper
from phase429_natural_raw_ppm import fields
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict,Counter
from directed_source_score import fit_rate,score,ticks
from recovered_source_base import u
from causal_native_package import blob,Reader
import pickle,json,time,sys,resource,math
def fl(x):return x.numerator//x.denominator
def ce(x):return -((-x.numerator)//x.denominator)
def wire(q,a,b,g):
 return b'RQC1'+bytes([q is not None])+(blob(q)if q is not None else b'')+u(a)+u(b)+u(g.numerator)+u(g.denominator)if g else b''
def bucket_upper(B,K,S):
 # Exact Jensen grouped by sign and dyadic scale of actual interval
 # upper endpoints. All no-hit/zero records remain represented.
 H=defaultdict(lambda:[0,0])
 for l,h in B:
  if h:
   z=H[(h>0,abs(h).bit_length())];z[0]+=1;z[1]+=h
 Q=[(n,F(s,n*K))for n,s in H.values()]
 if not Q:return F(0),F(0),0.
 if sum(n*a for n,a in Q)<=0:return F(0),F(0),0.
 def num(r):
  return sum(n*math.log1p(r*float(a)) for n,a in Q)
 def d(r):
  return sum(n*float(a)/(1+r*float(a)) for n,a in Q)
 cap=max(2,len(B));l=0.;h=1.
 # Candidate rate precision follows actual source observation count;
 # exact grouped tangent below supplies global bound regardless.
 for _ in range(cap.bit_length()+1):
  z=(l+h)/2
  if d(z)>0:l=z
  else:h=z
 r=min(F(cap-1,cap),max(F(1,cap),F((l+h)/2).limit_denominator(cap)))
 v=0;dl=dh=0
 for n,a in Q:
  q=1+r*a;assert q>0
  v+=n*ticks(q,24)[1];D=n*a/q*S;dl+=fl(D);dh+=ce(D)
 up=F(v,S)+2*max(F(0),(1-r)*F(dh,S),-r*F(dl,S))
 return up,r,num(float(r))
def main(sec):
 t=time.monotonic();I=fields();K,rows,P=pickle.loads(Path('phase461_joint_boundary_panel.private.bin').read_bytes());S=1<<24
 r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint()
 r=Reader(Path('phase462_joint.cp.private.bin').read_bytes());assert r.raw(4)==b'RBC1';aa,bb=r.uint(),r.uint();g=F(r.uint(),r.uint())
 R=defaultdict(set);A=defaultdict(list);base=[];C=Counter()
 def delta(i,a,b):
  if not a and not b:return (0,0)
  geom,old,D=P[i];w=D.get((a,b))
  if w is not None:return w
  return old if active(geom,a,b) else (0,0)
 for i,(f,(_,_,hit))in enumerate(zip(I,P)):
  l,h=delta(i,aa,bb);B=(K*g.denominator+g.numerator*l,K*g.denominator+g.numerator*h);assert 0<B[0]<=B[1];base.append(B)
  obs=set(f[1].split(bytes((d,))))
  # Literal membership is defined by actual observed raw query only.
  for q in (None,*obs):
   A[q].append(i);R[q].update(hit);R[q].add((0,0))
 print('actual selector roster',len(A),'candidate rows',sum(map(len,R.values())),flush=True)
 menu=[];best={k:dict(row=None,selector_bytes=None,rate=[0,1],raw=[0,0],paid=[0,0],fee_bits=0)for k in ('direct','relation')};upper={k:F(0)for k in best}
 for q,roster in R.items():
  ids=A[q];k='direct' if q is None else 'relation'
  for a,b in roster:
   C[k+'_rows']+=1
   # Relative directed new pure row vs current accepted RBC1 mixture.
   # Use exact rational cross-products, not floating denominator.
   B=[]
   for i in ids:
    l,h=delta(i,a,b);x,y=base[i]
    B.append((K*max(0,K+l)*g.denominator//y-K,-((-K*max(0,K+h)*g.denominator)//x)-K))
   fee=8*len(blob(wire(q,a,b,F(1))))
   tangent=F(2*max(0,sum(h for _,h in B)),K)
   if tangent<=fee:continue
   C[k+'_positive_tangent']+=1;ub=min(tangent,jensen_upper(B,K,S))
   if ub<=fee:continue
   C[k+'_positive_jensen']+=1
   u1,r0,proposal=bucket_upper(B,K,S);ub=min(ub,u1)
   if ub<=fee:continue
   C[k+'_positive_bucket']+=1;menu.append((ub-fee,ub,fee,k,q,a,b,tuple(B),proposal/ math.log(2)-fee))
 print('screens',dict(C),'active',len(menu),'seconds',time.monotonic()-t,flush=True)
 # Complete finite roster already screened. Exact fitting only when
 # source upper can beat current physically priced incumbent.
 menu.sort(key=lambda x:(x[-1],x[0],-x[2]),reverse=True)
 for bound,u0,fee,k,q,a,b,B,proposal in menu:
  if time.monotonic()-t>sec:
   upper[k]=max(upper[k],bound);C['deferred']+=1;continue
  if bound<=F(best[k]['paid'][0]):
   upper[k]=max(upper[k],bound);C['dominated']+=1;continue
  X=[(1+F(l,K),1+F(h,K))for l,h in B]
  if len(X)<2:Q=[(F(1,2),*score(X,F(1,2),24),0)]
  else:Q=fit_rate(X,24);u0=min(u0,min(F(o[3],S) for o in Q))
  if all(l>0 for l,h in X):Q.append((F(1),*score(X,F(1),24),0))
  upper[k]=max(upper[k],u0-fee);C['fitted']+=1
  for v,l,h,_ in Q:
   p=wire(q,a,b,v);cost=8*len(blob(p));paid=F(l,S)-cost
   if paid>F(best[k]['paid'][0]):
    best[k]=dict(row=[a,b],selector_bytes=None if q is None else len(q),rate=[v.numerator,v.denominator],raw=[l/S,h/S],paid=[float(paid),h/S-cost],fee_bits=cost,active_frames=len(X))
    Path('phase466_'+k+'.cp.private.bin').write_bytes(p)
 O=dict(scope='actual observed query literal selects additional joint start/end operation vs exact strongest declared additional single direct row; neutral/fallback proper, all literal-selector source witnessed rows and reset, no heldout; no claim arbitrary many-row direct simplex',counts=dict(C),models=best,all_single_paid_upper={k:float(v)for k,v in upper.items()},strict_relation_over_direct=F(best['relation']['paid'][0])>upper['direct'],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase466_query_boundary_relation_screen.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
