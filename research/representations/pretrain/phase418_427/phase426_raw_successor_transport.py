"""Actual source-born causal retained-origin successor operation.
Neutral per-event JLG1 posterior over physical matched prior occurrence;
one strictly prior successor read predicts current byte. Old/fresh branch
falls back to same accepted JLG1. Matched detached control redistributes
the identical posterior copy mass over all earlier same-symbol positions
rather than selected address. All-use proper static old-posterior expert,
not yet a true latent persistent HMM. TRAIN only.
"""
from pathlib import Path
from phase416_raw_gate_reader import Online
from recovered_source_base import u,dy
from directed_source_score import fit_rate,ticks,score
from fractions import Fraction as F
from collections import defaultdict
import struct,time,json,sys,resource

def main():
 t=time.monotonic();M=Online.read(Path('phase416_raw_gate_portable.private.bin').read_bytes());z=Path('phase411_raw_event_tape.private.bin').read_bytes();K,T=struct.unpack_from('<QQ',z,4);assert z[:4]==b'RQT1'and len(z)==20+37*T
 D=M.gate.d;haz=M.P.M.h;R=[];Q=[];meta=[0]*K;support=hit=detached_hit=parent_count=0
 bank={};hist=[];past=[];orig=defaultdict(list);prev=None
 def boxprod(a,b,c,d):return min(a*c,a*d,b*c,b*d),max(a*c,a*d,b*c,b*d)
 for e in range(T):
  y,j,flags=struct.unpack_from('<HHB',z,20+37*e)
  if flags&1:bank={};hist=[];past=[];orig=defaultdict(list);prev=None
  keys=tuple(tuple(hist[len(hist)-k:])for k in range(0,min(D,len(hist))+1));k=next((x for x in reversed(keys)if x in bank),None);row=bank.get(k);rr=M.gate.rate(j,b''.join(q.to_bytes(2,'little')for q in k))if row else F(0)
  if y==256:invL=invU=1/haz[j]
  else:
   a,b,c,d=struct.unpack_from('<QQqq',z,20+37*e+5);invL=dy(a,c)/(1-haz[j]);invU=dy(b,d)/(1-haz[j])
  if row:
   N,C=row;ids=C.get(y,[]);H=len(ids)
  else:N=H=0;ids=[]
  a=rr.numerator;b=rr.denominator;Z=b*(N+1)-a*N;assert Z>0
  # Accepted JLG1 inverse target mass monotone in old inverse.
  qL=b*(N+1)*invL/(Z+a*H*invL);qU=b*(N+1)*invU/(Z+a*H*invU)
  assert 0<qL<=qU
  if prev is not None and not M.A[j]:
   pL,pU,donors,all_donors=prev;m=len(donors);d0=len(all_donors);assert 0<m<=d0
   assert all(i+1<len(past)for i in donors)and all(i+1<len(past)for i in all_donors)
   h=sum(past[i+1]==y for i in donors);hd=sum(past[i+1]==y for i in all_donors)
   l,h0=boxprod(pL,pU,h*qL-m,h*qU-m);lo,hi=1+l,1+h0;assert 0<lo<=hi
   l,h0=boxprod(pL*m/d0,pU*m/d0,hd*qL-d0,hd*qU-d0);dl,du=1+l,1+h0;assert 0<dl<=du
   R.append((lo,hi));Q.append((dl,du));support+=1;meta[j]+=1;hit+=h>0;detached_hit+=hd>0;parent_count+=m
  prev=None
  if a and ids:
   pL=a*invL/(Z+a*H*invL);pU=a*invU/(Z+a*H*invU);assert 0<pL<=pU and pU*H<1
   # snapshot true prior selected posting and detached same-symbol pool
   prev=(pL,pU,tuple(ids),tuple(orig[y]))
  i=len(past);past.append(y);orig[y].append(i)
  for k in keys:
   n,C=bank.get(k,(0,{}));C.setdefault(y,[]).append(i);bank[k]=(n+1,C)
  if D:hist.append(y);hist=hist[-D:]
 assert len(R)==len(Q)>1;S=1<<24;res=[]
 for mode,X in enumerate((R,Q)):
  O=fit_rate(X,24);O.extend([(F(0),0,0,0),(F(1),*score(X,F(1),24),0)]);U=min(x[3]for x in O if 0<x[0]<1)
  best=None
  for r,l,h,_ in O:
   # Unit successor is a normalized local law but no uniform whole-field
   # STOP bound proved; permit it only as the concavity relaxation.
   if r==1:continue
   w=b'JST1'+bytes((mode,))+u(r.numerator)+u(r.denominator);fee=8*len(w);v=(l/S-fee,h/S-fee,r,l/S,h/S,w)
   if best is None or v[0]>best[0]:best=v
  x=dict(mode='coupled'if mode==0 else'detached',rate=[best[2].numerator,best[2].denominator],raw_gain=[best[3],best[4]],paid_gain=list(best[:2]),cp_bytes=len(best[-1]),all_rate_raw_upper=U/S)
  res.append(x)
  if best[0]>0:Path('phase426_'+str(mode)+'.cp.private.bin').write_bytes(best[-1])
 A,B=res
 o=dict(scope='actual causal neutral old-posterior successor transport all-use proper raw law; only inactive-direct-donor phases, matching selected origin refs vs same-mass detached all-prior raw-symbol refs. Exact all-source held-in fit, not latent persistence/response reasoning/independent quality',events=T,active_successor_events=support,phase_events=meta,matching_successor_events=hit,detached_matching_events=detached_hit,physical_parent_count=parent_count,variants=res,coupled_paid_vs_detached=[A['paid_gain'][0]-B['paid_gain'][1],A['paid_gain'][1]-B['paid_gain'][0]],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase426_raw_successor_transport.json').write_text(json.dumps(o,indent=2));print(json.dumps(o))
if __name__=='__main__':main()
