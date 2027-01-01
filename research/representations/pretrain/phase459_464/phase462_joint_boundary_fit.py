"""Exact source single joint boundary gate selection.
Every positive target-witnessed row, all input-defined active misses,
directed all-rate tangent and full physical code. No semantic labels;
separate strongest single-endpoint versus two-endpoint controls.
"""
from pathlib import Path
from fractions import Fraction as F
from directed_source_score import fit_rate,score,ticks
from recovered_source_base import u
from causal_native_package import blob
import pickle,json,time,sys,resource
from collections import Counter
def active(geom,a,b):
 return any(a in first and b in last and (first[a]<last[b] or a in terminal and b in terminal) for first,last,terminal in geom)
def wire(a,b,r):return b'RBC1'+u(a)+u(b)+u(r.numerator)+u(r.denominator) if r else b''
def jensen_upper(box,K,S):
 # Concave log on positive/negative pools gives a rigorous all-rate
 # upper. The maximizing rational rate of the two-mean auxiliary
 # law is closed form; no fine grid or empirical safety tolerance.
 p=[h for l,h in box if h>0];n=[h for l,h in box if h<0]
 if not p:return F(0)
 a=F(sum(p),K*len(p))
 if not n:return F(len(p)*ticks(1+a,24)[1],S)
 b=F(sum(n),K*len(n));assert b>=-1
 g=min(F(1),max(F(0),-(len(p)*a+len(n)*b)/((len(p)+len(n))*a*b)))
 if not g:return F(0)
 assert 1+g*b>0
 return F(len(p)*ticks(1+g*a,24)[1]+len(n)*ticks(1+g*b,24)[1],S)
def main(sec):
 t=time.monotonic();K,rows,P=pickle.loads(Path('phase461_joint_boundary_panel.private.bin').read_bytes());S=1<<24;C=Counter();menu=[]
 # Full all-row neutral tangent, including active physical misses.
 for a,b in rows:
  if not a and not b:continue
  box=[];upper=0
  for geom,old,D in P:
   q=D.get((a,b))
   if q is None and not active(geom,a,b):continue
   if q is None:q=old
   box.append(q);upper+=q[1]
  fee=8*len(blob(wire(a,b,F(1))))
  ubits=F(2*max(0,upper),K)
  k='joint' if a and b else 'unary';C[k+'_rows']+=1
  if ubits>fee:
   C[k+'_positive_paid_tangent']+=1
   ubits=min(ubits,jensen_upper(box,K,S))
   if ubits>fee:
    C[k+'_positive_paid_jensen']+=1;menu.append((ubits-fee,ubits,fee,a,b,tuple(box)))
 print('actual complete row screens',dict(C),'active',len(menu),'seconds',time.monotonic()-t,flush=True)
 best={k:dict(row=None,rate=[0,1],raw=[0,0],paid=[0,0],fee_bits=0)for k in ('unary','joint')};upper={k:F(0)for k in best};fitted=0
 for bound,rawU,fee,a,b,B in sorted(menu,reverse=True):
  k='joint' if a and b else 'unary'
  if time.monotonic()-t>sec:
   upper[k]=max(upper[k],bound);C['deferred']+=1;continue
  if bound<=F(best[k]['paid'][0]):
   upper[k]=max(upper[k],bound);C['dominated']+=1;continue
  R=[(1+F(l,K),1+F(h,K))for l,h in B]
  # Only actual active frames contribute. Numerical proposal no proof.
  if len(R)<2:
   Q=[(F(1,2),*score(R,F(1,2),24),0)]
   # exact neutral tangent remains the all-rate upper.
   u0=rawU
  else:
   Q=fit_rate(R,24);u0=min(rawU,min(F(v[3],S) for v in Q))
  if all(l>0 for l,h in R):Q.append((F(1),*score(R,F(1),24),0))
  upper[k]=max(upper[k],u0-fee)
  fitted+=1
  for r,l,h,_ in Q:
   cp=wire(a,b,r);f=8*len(blob(cp));p=F(l,S)-f
   if p>F(best[k]['paid'][0]):
    best[k]=dict(row=[a,b],rate=[r.numerator,r.denominator],raw=[l/S,h/S],paid=[float(p),h/S-f],fee_bits=f,active_frames=len(R))
    Path('phase462_'+k+'.cp.private.bin').write_bytes(cp)
 print('best',best,'upper', {k:float(x)for k,x in upper.items()},flush=True)
 O=dict(scope='actual raw start/end cut conditioned donor, complete positively witnessed single shared gates and all active miss frames; strongest declared single unary vs joint row only, exact source paid lower and all-rate U; no heldout',rows=dict(C),fitted=fitted,models=best,all_single_paid_upper={k:float(v)for k,v in upper.items()},strict_joint_over_unary=F(best['joint']['paid'][0])>upper['unary'],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase462_joint_boundary_fit.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
