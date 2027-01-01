"""Full positive type compatibility, including suppressive all-miss rows.
Same original strongest RBC2 RAW path, noncontext complement unmarked.
One shared physical factor at START or END, actual query type presence or
wildcard. At compact u in [0,1], selected class weight u, others 1-u;
u=1/2 EXACT old law; u=0 suppression; u=1 conditioning. Complete
all observed type-factor exposures, not only target witnesses.
Exact per-frame monotonic endpoint bounds over every rate, physical
all-string projected type code; numeric finite candidate proposals.
"""
from phase490_content_type_source_fit import charts,regrid
from raw_context_type_tree import read
from raw_context_type_projection import Codec,read_overrides
from phase461_joint_boundary_panel import fl,ce
from causal_native_package import blob
from recovered_source_base import u as enc
from directed_source_score import ticks
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from scipy.optimize import minimize_scalar
import numpy as np,pickle,json,time,sys,resource,math
def boxratio(r,z,h,w):
 # actual common other-branch A from complete raw target/old P0.
 # positive current baseline, directed complement not independent
 # cancellation. At endpoint support zero exact old fallback.
 d0,d1=r['raw'];p0,p1=r['direct'];f0,f1=r['fixed'];a=r['raw_weight']
 Z=(w*z[0]+(1-w)*max(F(0),1-z[1]),w*z[1]+(1-w)*max(F(0),1-z[0]))
 H=(w*h[0]+(1-w)*max(F(0),d0-h[1]),w*h[1]+(1-w)*max(F(0),d1-h[0]))
 if not Z[1]:return F(1),F(1)
 lo=H[0]/Z[1];hi=min(F(1),H[1]/Z[0])if Z[0]else F(1)
 # Direct old upper/lower from same full actual path, exact
 # neutral externally bypassed.
 return max(f0/p1,(f0+a*lo)/p1),(f1+a*hi)/p0
def main(mode,sec):
 t=time.monotonic();D=pickle.loads(Path('phase484_content_type_source.private.bin').read_bytes());S,P=pickle.loads(Path('phase486_content_class_packet.private.bin').read_bytes());T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());L=pickle.loads(Path('phase485_contextual_types.private.bin').read_bytes());K=max(L)+1;O=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes());L1=pickle.loads(Path('phase488_distributional_types.private.bin').read_bytes());codec=Codec(D['vocabulary'],T,K,O);M=None if mode=='identity'else tuple(L if mode=='tree'else L1)+(K,K+1)
 def wire(q,side,v,w):
  cp,m=codec.projection(mode,tuple(x for x in(q,v)if x is not None))
  return b'TPW1'+blob(cp)+bytes([q is not None,side])+(enc(m[q])if q is not None else b'')+enc(m[v])+enc(w.numerator)+enc(w.denominator)
 Q=defaultdict(set);Z=defaultdict(dict);menu=set();C=Counter();scale=1<<24
 for i,a,b,z,h in charts():
  a,b,z,h=regrid(a,b,z,h,M);qs=set(P[i]['query_ids']if M is None else (M[v]for v in P[i]['query_ids']))
  for v in qs:Q[v].add(i)
  for side,(ids,zz,hh)in enumerate(((a,z.sum(axis=1),h.sum(axis=1)),(b,z.sum(axis=0),h.sum(axis=0)))):
   for j,v in enumerate(ids):
    l,k=map(int,zz[j]);x,y=map(int,hh[j])
    if not k:continue
    z0=(F(l,S),min(F(1),F(k,S)));h0=(F(x,S),min(F(1),F(y,S)))
    r=P[i];low=boxratio(r,z0,h0,F(0));high=boxratio(r,z0,h0,F(1));assert low[1]>=low[0]>0 and high[1]>=high[0]>0
    u0=max(0,ticks(max(F(1),low[1]),24)[1]);u1=max(0,ticks(max(F(1),high[1]),24)[1])
    Z[side,v][i]=(z0,h0,u0,u1)
    for q in (None,*qs):menu.add((q,side,v))
  C['frames']+=1
 print(mode,'all physical factor rows',len(menu),'seconds',time.monotonic()-t,flush=True)
 offers=[];best={k:dict(rule=None,weight=[1,2],raw=[0.,0.],paid=[0.,0.],fee_bits=0)for k in ('direct','relation')};U={k:0. for k in best};C['menu']=len(menu)
 for q,side,v in menu:
  k='direct'if q is None else'relation';D0=Z[side,v];ids=tuple(D0)if q is None else tuple(Q[q]&D0.keys())
  ms=sum(D0[i][2]for i in ids);mb=sum(D0[i][3]for i in ids)
  # Full smallest physical rate code: integer numerator and denominator
  # one-byte at 0/1 or1/1, same projection and operation.
  fee=8*len(blob(wire(q,side,v,F(0))))
  ub=max(ms,mb)/scale
  if ub<=fee:continue
  C[k+'_positive_oracle']+=1;offers.append((ub-fee,ub,fee,k,(q,side,v),ids,ms,mb))
 print(mode,'positive endpoint oracles',len(offers),'seconds',time.monotonic()-t,flush=True)
 offers.sort(key=lambda x:x[0],reverse=True)
 for ub,rawU,fee,k,key,ids,ms,mb in offers:
  if time.monotonic()-t>sec:
   U[k]=max(U[k],ub);C['deferred']+=1;continue
  if ub<=best[k]['paid'][0]:
   U[k]=max(U[k],ub);C['dominated']+=1;continue
  q,side,v=key;D0=Z[side,v]
  # Numeric point proposal from actual upper midpoint source rows.
  # Complete directional bounds retained independently.
  out=[];W=[]
  for i in ids:
   z,h,_,_=D0[i];r=P[i]
   W.append((float(sum(z)/2),float(sum(h)/2),float(sum(r['raw'])/2),float(sum(r['fixed'])/2),float(sum(r['direct'])/2),float(r['raw_weight'])))
  W=np.array(W).T;z,h,d,f,p,a=W
  def numeric(w):
   den=w*z+(1-w)*(1-z);num=w*h+(1-w)*(d-h);D=np.divide(num,den,out=d.copy(),where=den>0);return float(np.log2(np.maximum(1e-300,(f+a*D)/p)).sum())
  R={F(0),F(1),F(1,2)}
  for l,r,u0 in ((0,.5,ms),(.5,1,mb)):
   if u0/scale<=fee:continue
   m=minimize_scalar(lambda x:-numeric(x),bounds=(l,r),method='bounded',options={'xatol':1/len(P)});R.add(F(float(m.x)).limit_denominator(len(P)))
  for g in R:
   if g==F(1,2):continue
   l=h0=0
   for i in ids:
    z,h,_,_=D0[i];x,y=boxratio(P[i],z,h,g);l+=ticks(x,24)[0];h0+=ticks(y,24)[1]
   cp=wire(*key,g);f0=8*len(blob(cp));paid=l/scale-f0
   if paid>best[k]['paid'][0]:
    best[k]=dict(rule=list(key),weight=[g.numerator,g.denominator],raw=[l/scale,h0/scale],paid=[paid,h0/scale-f0],fee_bits=f0,active_frames=len(ids));Path('phase492_'+mode+'_'+k+'.cp.private.bin').write_bytes(cp)
  U[k]=max(U[k],ub);C['fitted']+=1
 R=dict(scope='actual complete suppressive/boost single type-factor positive normalized raw law, old noncontext complement, actual all-rate monotone half-domain relaxed source oracle and finite physical proposals. Both endpoint roles, query membership vs wildcard. Not arbitrary multirow or global optimum.',mode=mode,counts=dict(C),models=best,all_single_paid_upper=U,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase492_'+mode+'_type_factor_suppression.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(sys.argv[1],float(sys.argv[2]))
