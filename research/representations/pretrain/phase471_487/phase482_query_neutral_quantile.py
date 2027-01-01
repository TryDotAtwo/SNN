"""Exact query-neutral latent interval posterior via quantile coupling.
Each fragment event couples CURRENT endpoint cut-rank marginal with
the old uniform QFC copy origin, preserving BOTH marginals. Old
noncopy raw body and common conditional terminator unchanged.
Observed query event maps EVERY endpoint CDF boundary by monotone
positive piecewise affine map. Query likelihood exactly old at all
histories, so source joint gain == conditional response gain.
Actual source all raw target hits; no heldout or target offset.
"""
from pathlib import Path
from fractions import Fraction as F
from bisect import bisect_left
from causal_native_package import Reader,blob
from recovered_source_base import u
from directed_source_score import fit_rate,score
from scipy.optimize import minimize_scalar
import pickle,json,time,sys,resource,numpy as np,math
def main(sec):
 t=time.monotonic();P=pickle.loads(Path('phase476_prequery_marginals.private.bin').read_bytes());z=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert z.raw(4)==b'QFC1';lam=F(z.uint(),z.uint());S=1<<44;D=1<<24;res=[];best=None
 for side in (0,1):
  R=[]
  for r in P:
   pos=r['positions'];N=len(pos);M=r['start_marginal']if side==0 else r['end_marginal'];lo=[0]*(N+1);hi=lo.copy()
   for i,(l,h)in enumerate(M):
    k=bisect_left(pos,i);lo[k]+=l;hi[k]+=h
   # Complete total1 permits intersection with suffix bounds.
   l=[0];h=[0];a=b=0;L=sum(lo);H=sum(hi)
   for x,y in zip(lo,hi):
    a+=x;b+=y;l.append(max(0,a,S-(H-b)));h.append(min(S,b,S-(L-a)))
   assert l[0]==h[0]==0 and l[-1]==h[-1]==S and all(x<=y for x,y in zip(l,h))
   hit0=[F(0)]*(N+1);hit1=hit0.copy()
   for s,e,x,y in r['hits']:
    n=bisect_left(pos,s if side==0 else e);hit0[n]+=x;hit1[n]+=y
   H=[];numeric=[]
   for k,(a,b)in enumerate(zip(lo,hi)):
    if not b:
     assert not hit1[k];H.append((F(0),F(0)));numeric.append(0.);continue
    L0=hit0[k]*S/b;U0=min(F(1),hit1[k]*S/a)if a else F(1)if hit1[k] else F(0)
    assert 0<=L0<=U0<=1
    H.append((L0,U0));numeric.append(float((L0+U0)/2))
   E=[]
   for key,Q,ids in r['events']:
    if not ids or len(ids)==N:continue # exact identity
    a=lam/Q;assert 0<a*F(len(ids),N)<1
    E.append((a,tuple(ids)))
   R.append((N,tuple(l),tuple(h),tuple(H),np.asarray(numeric),tuple(E),r['direct']))
  for reverse in (False,True):
   rows=[]
   for N,l,h,H,Fnum,E,B in R:
    marks=[]
    for a,ids in E:
     ids=tuple(sorted(N-1-j for j in ids))if reverse else ids
     mark=np.zeros(N+1,dtype=np.int64);mark[list(ids)]=1;pre=np.r_[0,np.cumsum(mark[:-1])]
     marks.append((a,tuple(map(int,mark)),tuple(map(int,pre)),mark,pre))
    f=(np.asarray(l,dtype=float)+np.asarray(h,dtype=float))/(2*S);f[0]=0.;f[-1]=1.
    rows.append((N,l,h,H,Fnum,f,marks,B))
   def num(th):
    a=[]
    for N,l,h,H,Fnum,f,marks,B in rows:
     x=f.copy()
     for q,mark,pre,m,pref in marks:
      u=th*float(q);v=x*N;k=np.minimum(N,np.floor(v).astype(int));v= v-k
      x=(1-u*(p:=pref[-1])/N)*x+u*(pref[k]+m[k]*v)/N
      x=np.clip(x,0.,1.);x[0]=0.;x[-1]=1.
     a.append(float(Fnum@np.maximum(0.,np.diff(x)))/float((B[0]+B[1])/2))
    Rn=np.asarray(a);v=Rn-1
    if v.sum()<=0:return 0.,0.
    lo,hi=0.,1.
    for _ in range(len(rows).bit_length()+1):
     zz=(lo+hi)/2
     if (v/(1+zz*v)).sum()>0:lo=zz
     else:hi=zz
    g=(lo+hi)/2
    if (Rn>0).all()and (v/Rn).sum()>=0:g=1.
    return float(np.log2(1+g*v).sum()),g
   # Numerical source proposal only; exact finite rate points.
   m=minimize_scalar(lambda q:-num(q)[0],bounds=(0,1),method='bounded',options={'xatol':1/len(rows)})
   ths={F(0),F(1),F(float(m.x)).limit_denominator(len(rows))}
   offers=[]
   for th in sorted(ths):
    X=[]
    for N,L,U,H,Fnum,f,marks,B in rows:
     l=list(L);h=list(U)
     for q,mark,pre,m,pref in marks:
      a=th*q;A=a.numerator;B0=a.denominator;K=pre[-1];c=B0*N-A*K;den=B0*N;assert c>0
      def step(x,upper):
       k,r=divmod(N*x,S);cn=pre[k]*S+mark[k]*r;v=c*x+A*cn
       return (v+den-1)//den if upper else v//den
      l=[step(x,False)for x in l];h=[step(x,True)for x in h]
      assert l[0]==h[0]==0 and l[-1]==h[-1]==S
     a=b=F(0)
     for k,(x,y)in enumerate(H):
      pl=max(0,l[k+1]-h[k]);ph=min(S,h[k+1]-l[k]);assert pl<=ph
      a+=x*pl/S;b+=y*ph/S
     X.append((a/B[1],min(F(1),b)/B[0]))
    # Prior raw inverse hits positive; old strict fresh query reserve.
    assert all(0<=x<=y for x,y in X)
    Q=fit_rate(X,24);U=min(x[3]for x in Q);best0=dict(theta=[th.numerator,th.denominator],gamma=[0,1],raw=[0.,0.],paid=[0.,0.],fee_bits=0)
    if all(a>0 for a,b in X):Q.append((F(1),*score(X,F(1),24),0))
    for g,a,b,_ in Q:
     cp=b'RQN1'+u(side)+u(int(reverse))+u(th.numerator)+u(th.denominator)+u(g.numerator)+u(g.denominator);fee=8*len(blob(cp))
     if a/D-fee>best0['paid'][0]:
      best0=dict(theta=[th.numerator,th.denominator],gamma=[g.numerator,g.denominator],raw=[a/D,b/D],paid=[a/D-fee,b/D-fee],fee_bits=fee)
      Path('phase482_'+str(side)+'_'+str(int(reverse))+'.cp.private.bin').write_bytes(cp)
    cpmin=b'RQN1'+u(side)+u(int(reverse))+u(th.numerator)+u(th.denominator)+u(1)+u(1)
    offers.append(dict(best=best0,all_outer_raw_upper=U/D,all_outer_paid_upper=max(0.,U/D-8*len(blob(cpmin)))))
    if best is None or best0['paid'][0]>best[0]:best=(best0['paid'][0],side,reverse,th,F(*best0['gamma']))
   R0=dict(side='start'if side==0 else'end',reverse=reverse,offers=offers);res.append(R0);print(json.dumps(R0),flush=True)
   if time.monotonic()-t>sec:raise TimeoutError('actual resource cap')
 if best and best[0]>0:Path('phase482_best.private.bin').write_bytes(pickle.dumps(best[1:]))
 O=dict(scope='actual query-marginal exactly neutral latent posterior via current endpoint rank quantile coupling with same old uniform copy donor. Four native axis/orientation modes, finite theta proposals and exact all outer rates, no heldout/no MAP. Joint gain equals conditional answer gain.',frames=len(P),models=res,best_paid=best[0],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase482_query_neutral_quantile.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
