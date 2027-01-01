"""Actual TRAIN paired occurrence quantile relation with exact matched marginals.
Two distinct query events sampled weighted by actual QFC copied-origin mass.
Independent physical ranks, common U (monotone), reflected U (antitone).
All use identical causal learned response-start prior conditioned on coordinate
hull of the two selected context occurrences. Existing segment STOP renderer.
No pair -> previous full response, so no dropped mass. Exact directed boxes,
full serialized operation code cost; no heldout or quality claim.
"""
from phase455_shared_latent_span import fields, weight_boxes,segments,Hazard,Overlay,SegmentOverlay,Reader,blob,u,F,ticks
from pathlib import Path
import pickle,json,time,resource,sys,math
from itertools import combinations
from scipy.optimize import minimize_scalar
from collections import Counter
def fl(q,S):return (q*S).numerator//(q*S).denominator
def ce(q,S):return -((-(q*S).numerator)//(q*S).denominator)
def phase():
 t=time.monotonic();I=fields();Z=pickle.loads(Path('phase449_fragment_origin.private.bin').read_bytes())
 P0=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H=P0.pop(0);S=1<<H['bits'];alpha=F(*H['alpha'])
 r=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert r.raw(4)==b'QFC1';lam=F(r.uint(),r.uint())
 r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();hs=F(r.uint(),r.uint());th=F(r.uint(),r.uint())
 M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());M2=SegmentOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes())
 R0=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));R0.pop(0)
 hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)
 data=[[],[],[]];C=Counter();K=1<<44
 for i,(f,ev,raw,srow) in enumerate(zip(I,Z,P0,R0)):
  prior=f[:-1];w=f[-1];G=[segments(s,d)for s in prior];N=len(G[0]);assert N>0
  rp,Rlo,Rhi=weight_boxes(prior,raw['anchors'],M,S)
  sp,Slo,Shi=weight_boxes(tuple(bytes(len(g)-1)for g in G),srow['anchors'],M2,S)
  ri={p:j for j,p in enumerate(rp)};si={p:j for j,p in enumerate(sp)};rl=rh=sl=sh=F(0)
  for j,p in raw['hits']:
   v=1 if p+len(w)==len(prior[j])else hz.rate(w);rl+=F(Rlo[ri[j,p]],S)*v;rh+=F(Rhi[ri[j,p]],S)*v
  masses={}
  for j,p in srow['hits']:
   v=(1-hs)**srow['target_len']*(1 if p+srow['target_len']==srow['lengths'][j]else hs)
   sl+=F(Slo[si[j,p]],S)*v;sh+=F(Shi[si[j,p]],S)*v
   if j==0:masses[p]=v
  pl,ph,_,_,_=Y[-1][i];B0=(1-alpha)*pl+alpha*((1-th)*hz.survival(w)*rl+th*sl);B1=(1-alpha)*ph+alpha*((1-th)*hz.survival(w)*rh+th*sh)
  assert 0<B0<=B1
  events=[]
  for B,D,ids,N0,y in ev:
   assert N0==N and D==F(len(ids),N)
   if ids:
    q=lam*D/((1-lam)*B+lam*D)
    events.append((q,tuple(sorted(ids))))
  C['frames']+=1;C['active_events']+=len(events)
  if len(events)<2:
   for a in data:a.append((F(1),F(1)))
   C['fallback']+=1;continue
  if not masses:
   for a in data:a.append((F(0),F(0)))
   continue
  L=[0];U=[0];TL=[F(0)];TU=[F(0)]
  for j in range(N):
   l,h=Slo[si[0,j]],Shi[si[0,j]];v=masses.get(j,F(0));L.append(L[-1]+l);U.append(U[-1]+h);TL.append(TL[-1]+l*v);TU.append(TU[-1]+h*v)
  cache={}
  def hull(j,k):
   nonlocal C
   a,b=sorted((j,k));b+=1;key=(a,b)
   if key not in cache:
    dl,dh=L[b]-L[a],U[b]-U[a]
    assert dh>0
    if dl==0:raise ValueError('current prior lower cannot resolve nonempty hull')
    z0=(TL[b]-TL[a])/dh;z1=min(F(1),(TU[b]-TU[a])/dl)
    cache[key]=(z0,z1)
   return cache[key]
  den=sum((a*b for (a,A),(b,B) in combinations(events,2)),F(0));assert den>0
  lows=[0]*3;highs=[0]*3
  for (p,a),(q,b) in combinations(events,2):
   weight=p*q/den;na,nb=len(a),len(b)
   # common event-pair roster; independent and both quantile orientations.
   for j,k in ((j,k) for j in a for k in b):
    z0,z1=hull(j,k);wgt=weight/(na*nb)
    lows[0]+=fl(wgt*z0,K);highs[0]+=ce(wgt*z1,K);C['independent_pairs']+=1
   # exact intersection lengths of the ordered uniform physical-rank intervals.
   # reverse second list for the antitone coupling.
   for mode,Bseq in ((1,b),(2,b[::-1])):
    j=k=0;left=F(0)
    while j<na and k<nb:
     x,y=F(j+1,na),F(k+1,nb);right=min(x,y);wgt=weight*(right-left)
     z0,z1=hull(a[j],Bseq[k]);lows[mode]+=fl(wgt*z0,K);highs[mode]+=ce(wgt*z1,K);C['quantile_cells']+=1
     left=right;j+=x==right;k+=y==right
    assert left==1
  C['actual_hulls']+=len(cache)
  for mode in range(3): data[mode].append((F(lows[mode],K)/B1,min(F(1),F(highs[mode],K))/B0))
 print('actual source geometry',dict(C),'seconds',time.monotonic()-t,flush=True)
 def evaluate(box,r):
  L=U=0;S0=1<<24
  for l,h in box:
   a=1-r+r*l;b=1-r+r*h
   if a<=0:return None
   L+=ticks(a,24)[0];U+=ticks(b,24)[1]
  return L/S0,U/S0
 out=[]
 for mode,B in enumerate(data):
  # High endpoint law provides concave source upper. Rate chosen numerically
  # but every complete point and tangent verified at exact rational rate.
  def ff(x):return sum(math.log1p(x*(float(h)-1)) for l,h in B)
  cap=len(B);r0=min(F(cap-1,cap),max(F(0),F(minimize_scalar(lambda r:-ff(r),bounds=(0,1-1/cap),method='bounded').x).limit_denominator(cap)))
  rset={F(0),r0};best=None;Uall=None
  for r in rset:
   g=evaluate(B,r);cp=b'RPH1'+u(mode)+u(r.numerator)+u(r.denominator) if r else b''
   fee=8*len(blob(cp)) if cp else 0
   p=dict(rate=[r.numerator,r.denominator],raw=g,fee_bits=fee,paid=[g[0]-fee,g[1]-fee])
   if best is None or p['paid'][0]>best['paid'][0]:best=p
   # tangent of high log law, derivative in natural-log units; 1/ln2<2.
   Tlo=Thi=0
   for l,h in B:
    dt=(h-1)/(1+r*(h-1));Tlo+=fl(dt,K);Thi+=ce(dt,K)
   up_exact=F(g[1])+2*max(F(0),(1-r)*F(Thi,K),-r*F(Tlo,K));up=float(up_exact) if F(float(up_exact))>=up_exact else math.nextafter(float(up_exact),math.inf)
   Uall=up if Uall is None else min(Uall,up)
  R=dict(mode=('independent','monotone','antitone')[mode],best=best,all_rate_raw_upper=Uall);out.append(R);print(json.dumps(R),flush=True)
 R=dict(scope='actual matched distinct query event pair and proper learned start prior conditioned on physical hull; same-event physical marginals, same renderer, source likelihood only; exact directions and all-rate upper by concavity, no heldout',counts=dict(C),models=out,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase458_matched_pair_hull.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':phase()
