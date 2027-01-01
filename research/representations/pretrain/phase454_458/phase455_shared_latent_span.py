"""Source-born coherent retained answer-start latent operation.
Prior physical source fragment index j uniformly before query; each
actual query fragment emission reads SAME j through inverse of current
paid linked fragment transport tickets; invalid offset falls back to
same proper old QFC query-fragment law. Old conditional terminator
unchanged. Response uses same j with a proper segment STOP donor and
strict existing RNS5 fallback. Complete raw joint source likelihood
and separate conditional response likelihood. Source targets only
all actual matching spans (no gold offsets/test). Float proposals,
every accepted point directed arithmetic enclosure.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase444_pointer_map_certificate import weight_boxes
from phase445_natural_segment_birth import segments
from raw_prefix_hazard import Hazard
from raw_pointer_overlay import Overlay
from raw_segment_pointer_overlay import SegmentOverlay
from causal_native_package import Reader,blob
from recovered_source_base import u
from directed_source_score import ticks
from fractions import Fraction as F
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import numpy as np,pickle,json,time,resource,sys,math
def flo(x):return max(0.,float(np.nextafter(float(x),-np.inf)))
def cei(x):return float(np.nextafter(float(x),np.inf))
def total(A,direction):
 a=np.asarray(A,dtype=np.float64)
 while len(a)>1:
  n=len(a)//2;b=np.nextafter(a[:2*n:2]+a[1:2*n:2],direction)
  if len(a)%2:b=np.r_[b,a[-1]]
  a=b
 return float(a[0])
def main(sec):
 t=time.monotonic();I=fields();Z=pickle.loads(Path('phase449_fragment_origin.private.bin').read_bytes());P0=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H=P0.pop(0);S=1<<H['bits'];alpha=F(*H['alpha']);r=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert r.raw(4)==b'QFC1';lam=F(r.uint(),r.uint());r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();hs=F(r.uint(),r.uint());th=F(r.uint(),r.uint());M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());M2=SegmentOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes());R0=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));R0.pop(0);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)
 # Inverse of the actual existing learned linked transport operation,
 # conditioned on its linked tickets; not a handpicked distance grid.
 K=[(c.offset,w)for c,w in M2.row if c.kind==1];T=sum(w for d,w in K);K=[(d,F(w,T))for d,w in K];assert K
 frames=[];hits=events=priorcnt=0
 for i,(f,ev,raw,srow)in enumerate(zip(I,Z,P0,R0)):
  prior=f[:-1];w=f[-1];G=[segments(s,d)for s in prior];N=len(G[0]);assert N>0
  # Actual full strongest current RNS5 raw target enclosure.
  rp,Rlo,Rhi=weight_boxes(prior,raw['anchors'],M,S);sp,Slo,Shi=weight_boxes(tuple(bytes(len(g)-1)for g in G),srow['anchors'],M2,S);ri={p:j for j,p in enumerate(rp)};si={p:j for j,p in enumerate(sp)};rl=rh=sl=sh=F(0)
  for j,p in raw['hits']:
   v=1 if p+len(w)==len(prior[j])else hz.rate(w);rl+=F(Rlo[ri[j,p]],S)*v;rh+=F(Rhi[ri[j,p]],S)*v
  for j,p in srow['hits']:
   v=1 if p+srow['target_len']==srow['lengths'][j]else hs;sl+=F(Slo[si[j,p]],S)*v;sh+=F(Shi[si[j,p]],S)*v
  pl,ph,_,_,_=Y[-1][i];B0=(1-alpha)*pl+alpha*((1-th)*hz.survival(w)*rl+th*(1-hs)**srow['target_len']*sl);B1=(1-alpha)*ph+alpha*((1-th)*hz.survival(w)*rh+th*(1-hs)**srow['target_len']*sh);assert 0<B0<=B1
  Dr0=np.zeros(N);Dr1=np.zeros(N)
  for j,p in srow['hits']:
   if j:continue
   z=(1-hs)**srow['target_len']*(1 if p+srow['target_len']==srow['lengths'][0]else hs);Dr0[p]=flo(z/B1);Dr1[p]=cei(z/B0);hits+=1
  Q0=np.zeros((len(ev),N));Q1=np.zeros_like(Q0)
  for k,(B,D,ids,N0,y)in enumerate(ev):
   assert N0==N;Q=(1-lam)*B+lam*D;assert Q>0;ids=set(ids);events+=1
   for j in range(N):
    inv=F(0);m=F(0)
    for delta,a in K:
     p=j-delta
     if not 0<=p<N:inv+=a
     elif p in ids:m+=a
    z=inv+m/Q;Q0[k,j]=flo(z);Q1[k,j]=cei(z)
  frames.append((Q0,Q1,Dr0,Dr1));priorcnt+=N
 print('actual complete source frames',len(frames),'prior',priorcnt,'query events',events,'aligned context hits',hits,flush=True)
 Num=[((a+b)/2,(c+d)/2)for a,b,c,d in frames];S0=1<<24;cache={}
 def numeric(mu,ga):
  a=b=0.
  for R,D in Num:
   q=np.log((1-mu)+mu*R).sum(axis=0);j=q+np.log((1-ga)+ga*D);a+=(logsumexp(q)-math.log(len(D)))/math.log(2);b+=(logsumexp(j)-math.log(len(D)))/math.log(2)
  return b,a
 # Exact interval verification with separately rounded positive float64
 # multiply/add at each primitive; binary floats are exact dyadic.
 def verify(mu,ga):
  key=(mu,ga)
  if key in cache:return cache[key]
  if time.monotonic()-t>sec:raise TimeoutError
  a=b=c=e=0
  for Q0,Q1,D0,D1 in frames:
   N=len(D0);L=np.ones(N);U=np.ones(N)
   for rl,rh in zip(Q0,Q1):
    low=np.maximum(0.,np.nextafter(flo(1-mu)+np.nextafter(flo(mu)*rl,-np.inf),-np.inf));high=np.nextafter(cei(1-mu)+np.nextafter(cei(mu)*rh,np.inf),np.inf)
    L=np.maximum(0.,np.nextafter(L*low,-np.inf));U=np.nextafter(U*high,np.inf)
   ql=max(0.,float(np.nextafter(total(L,-np.inf)/N,-np.inf)));qh=float(np.nextafter(total(U,np.inf)/N,np.inf))
   low=np.maximum(0.,np.nextafter(flo(1-ga)+np.nextafter(flo(ga)*D0,-np.inf),-np.inf));high=np.nextafter(cei(1-ga)+np.nextafter(cei(ga)*D1,np.inf),np.inf);lo=max(0.,float(np.nextafter(total(np.maximum(0.,np.nextafter(L*low,-np.inf)),-np.inf)/N,-np.inf)));hi=float(np.nextafter(total(np.nextafter(U*high,np.inf),np.inf)/N,np.inf))
   assert 0<ql<=qh and math.isfinite(qh)and 0<lo<=hi and math.isfinite(hi)
   a+=ticks(F(lo),24)[0];b+=ticks(F(hi),24)[1];c+=ticks(F(ql),24)[0];e+=ticks(F(qh),24)[1]
  w=b'RLA1'+u(mu.numerator)+u(mu.denominator)+u(ga.numerator)+u(ga.denominator)if mu or ga else b'';fee=8*len(blob(w))if w else 0;R=dict(mu=[mu.numerator,mu.denominator],gamma=[ga.numerator,ga.denominator],joint_raw=[a/S0,b/S0],query_raw=[c/S0,e/S0],response_conditional_gain=[(a-e)/S0,(b-c)/S0],paid_joint=[a/S0-fee,b/S0-fee],fee_bits=fee);cache[key]=(R,w);print(json.dumps(R),flush=True);return cache[key]
 lim=1-1/(len(I)+events);cap=len(I)+events
 def rat(x):return min(F(float(x)).limit_denominator(cap),F(cap-1,cap))
 verify(F(0),F(0))
 a=minimize_scalar(lambda q:-numeric(0,q)[0],bounds=(0,lim),method='bounded',options={'xatol':1/cap});verify(F(0),rat(a.x))
 b=minimize_scalar(lambda q:-numeric(q,0)[0],bounds=(0,lim),method='bounded',options={'xatol':1/cap});verify(rat(b.x),F(0))
 mu=float(lam);ga=float(th);prior=-math.inf;reason=None
 try:
  while True:
   a=minimize_scalar(lambda q:-numeric(q,ga)[0],bounds=(0,lim),method='bounded',options={'xatol':1/cap});mu=float(a.x)
   b=minimize_scalar(lambda q:-numeric(mu,q)[0],bounds=(0,lim),method='bounded',options={'xatol':1/cap});ga=float(b.x);p=numeric(mu,ga)[0];verify(rat(mu),rat(ga))
   if p-prior<=8:reason='one physical code byte raw proposal gap';break
   prior=p
   if time.monotonic()-t>sec:reason='actual resource cap';break
 except TimeoutError:reason='actual resource cap'
 best=max(cache.values(),key=lambda x:x[0]['paid_joint'][0]);R=dict(scope='actual retained shared latent answer start, inverse existing learned fragment shift kernel, exact source joint query/response directed offered rates; old query and response reserve proper, no source answer offsets, no independent/MAP claim, numerical proposals not global optimum',frames=len(frames),prior_positions=priorcnt,query_fragments=events,actual_aligned_context_hit_positions=hits,transport_rows=len(K),offers=len(cache),all_points=[x[0]for x in cache.values()],best=best[0],accepted=best[0]['paid_joint'][0]>0,reason=reason,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase455_shared_latent_span.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
 if R['accepted']:Path('phase455_shared_latent_span.cp.private.bin').write_bytes(best[1])
if __name__=='__main__':main(float(sys.argv[1]))
