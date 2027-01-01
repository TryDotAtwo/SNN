"""Strong query-only same generative marginal and exact conditional-link
control for actual fixed causal role/read-operation. Full joint and
conditional answer likelihood must not be confused.
"""
from pathlib import Path
from fractions import Fraction as F
from directed_source_score import fit_rate,score,ticks
from phase478_joint_query_target_fit import wire
from causal_native_package import blob
from recovered_source_base import u
from relative_pointer_matrix import Matrix,Solver,NativeGradient,primitive
from relative_pointer_packet import Budget
import pickle,json,time,sys,resource,numpy as np
def main(sec):
 t=time.monotonic();R,D,Q=pickle.loads(Path('phase479_joint_query_ratios.private.bin').read_bytes());name,default,routes,theta,gamma=pickle.loads(Path('phase478_best_route.private.bin').read_bytes());S=1<<24
 # Query-only new expert Q(q) times unchanged strong RNS6 answer law.
 # Exact no answer change at each q, not merely average.
 def qwire(g):return b'RPQ2'+wire(default,routes,theta,g)[4:]+b'\0'
 V=fit_rate(Q,24);u0=min(x[3]for x in V)/S;V.append((F(1),*score(Q,F(1),24),0))
 best=dict(rate=[0,1],raw=[0.,0.],paid=[0.,0.],fee_bits=0)
 for g,l,h,_ in V:
  cp=qwire(g);fee=8*len(blob(cp))
  if l/S-fee>best['paid'][0]:
   best=dict(rate=[g.numerator,g.denominator],raw=[l/S,h/S],paid=[l/S-fee,h/S-fee],fee_bits=fee);Path('phase480_query_only.cp.private.bin').write_bytes(cp)
 # For fixed query gate, linked response interpolation is affine after
 # conditioning ON EXACT SAME query marginal. Fit all response gates.
 cond=[]
 for g in sorted({gamma,F(*best['rate']),F(1)}-{F(0)}):
  for mode,X in (('linked',R),('detached',D)):
   W=[((1-g+g*a)/(1-g+g*d),(1-g+g*b)/(1-g+g*c))for (a,b),(c,d)in zip(X,Q)]
   P=fit_rate(W,24);U=min(x[3]for x in P)/S;P.append((F(1),*score(W,F(1),24),0));top=max([(0.,F(0),0.,0.)]+[(l/S,F(v),l/S,h/S)for v,l,h,_ in P],key=lambda x:x[0])
   cond.append(dict(mode=mode,fixed_query_gate=[g.numerator,g.denominator],best_conditional_answer_raw=[top[2],top[3]],response_gate=[top[1].numerator,top[1].denominator],all_response_rate_raw_upper=U))
 # Actual complete 4-component source convex joint simplex:
 # old, same query-only, linked span, detached redraw. All positive.
 M=[[(F(1),F(1))for _ in Q],Q,R,D];N=len(Q);gr=1<<40;mx=max(ce(gr*x[1])for A in M for x in A);shift=max(0,(mx+gr).bit_length()-62);G=gr>>shift
 B=Budget(sys.maxsize,int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024//8,1<<20,sec)
 X=Matrix.__new__(Matrix);X.B=B;X.columns=tuple(range(4));X.bits=G.bit_length()-1;X.S=G;X.n=N;X.k=4;X.floors=[F(0)]*N;X.valid=True;X.cells=9*N;B.take(X.cells);X.lo=np.zeros((N,4),dtype='<i8');X.hi=np.zeros_like(X.lo)
 for j,A in enumerate(M):
  for i,(l,h)in enumerate(A):
   X.lo[i,j]=max(-G,fl(G*(l-1)));X.hi[i,j]=ce(G*(h-1))
 def price(row):
  a=[(k,w)for k,w in row if k]
  if not a:return b'',0
  if len(a)==1 and a[0][0]==1:
   p=qwire(F(a[0][1],sum(w for k,w in row)));return p,8*len(blob(p))
  p=b'RPQ3'+wire(default,routes,theta,F(1))[4:]+u(len(row))+b''.join(u(k)+u(w)for k,w in row);return p,8*len(blob(p))
 def floor(c):return 0 # safe lower physical fee for all proposed mixtures
 a,b=best['rate'];ini=primitive(((0,b-a),(1,a)))
 with Solver(X,NativeGradient('./librelative_pointer_matrix.so'),tuple(range(4)),24,price,floor,0,owner_certified=True)as solver:
  p=solver.active(tuple(range(4)),ini);q=max(solver.points.values(),key=lambda x:x.raw[0]);solver.tangent(q);Z=solver.run(initial=p.row if p is not None else ini);r=Z['best'];joint=dict(tickets=list(r.row),raw=[v/S for v in r.raw],paid=[v/S for v in r.paid],fee_bits=r.fee,all_rate_raw_upper=None if Z['raw_upper']is None else Z['raw_upper']/S,reason=Z['reason'],points=Z['points'])
  if r.paid[0]>0:Path('phase480_joint_simplex.cp.private.bin').write_bytes(r.cp)
 O=dict(scope='fixed actual causal prequery role and theta, exact all outer query-only rates, separate fixed-query-marginal conditional answer all-response-rate controls, complete 4 component positive joint simplex, current RNS6 baseline. No independent or free quality.',query_only=best,all_query_only_raw_upper=u0,conditional_answer=cond,joint_simplex=joint,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase480_query_only_and_joint_control.json').write_text(json.dumps(O,indent=2));print(json.dumps(O));X.close()
def fl(q):return q.numerator//q.denominator
def ce(q):return -((-q.numerator)//q.denominator)
if __name__=='__main__':main(float(sys.argv[1]))
